#!/usr/bin/env python3
"""시맨틱 의존 제거 실험 (2026-12-19, Lee 결정).

기하 DA3+soft r2(SSIM 0.501)는 두 곳에서 CARLA 시맨틱 정답을 쓴다.
1. 지면 앵커: DA3 깊이 스케일 정렬에 쓸 지면 픽셀 선택.
2. 동적 제외: 시간 누적에서 과거 프레임의 차량 등 동적 점 제거.

여기서는 둘 다 기하 규칙으로 교체하고 같은 7쌍으로 하락폭을 잰다.
- 지면 앵커(기하): 아래로 향한 광선의 지면 교차 거리 ground_t가
  2~25m인 픽셀 중, 비율 ground_t*cos/pred의 로그가 가장 밀집한
  구간(지면 클러스터)에 속한 픽셀만 앵커로 쓴다. 지면보다 위에
  있는 물체는 pred가 짧아 비율이 커지므로 클러스터에서 빠진다.
- 동적 제외(기하): 과거 점 중 높이 z>=0.35m인 점은 현재 프레임
  점구름 근처(0.4m 복셀 이웃)에 있을 때만 유지한다. 움직인
  물체의 과거 위치는 현재 점구름과 어긋나 제거되고, 정지 구조물은
  현재 관측과 일치해 남는다. 지면 높이 점은 그대로 유지한다.

변형: sem(기준선) / geo_anchor / geo_dynamic / geo_both(완전
무시맨틱) / geo_anchor_nodyn(동적 제외 없음 대조).
렌더는 soft r2 기본, soft r3·median5 병행.
무시맨틱 변형은 시맨틱 파일을 열지 않는다(수집에는 기준선 비교를
위해 시맨틱 센서가 포함되지만 알고리즘 입력에서는 제외).
"""

import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image

from da3_depth import (CAMERAS, FOV_DEG, GROUND_TAGS, RIG, camera_axes,
                       ground_range, rig_key)
from da3_joint import PRIMARY_LAMBDA, aligned_depth, joint_align
import da3_multiview
from da3_multiview import (TARGET_H, TARGET_W, VIEWS, align_depth_z,
                           decode_carla_depth, eval_depth,
                           fuse_depths, unfold_view)
from geo_da3 import (DEFAULT_PROCESS_RES, LSS_VIEWS, Da3Depth,
                     image_metrics, median_filter)
from geo_ego import draw_ego_default
from geo_inpaint import DEFAULT_HOLE_FILL, fill_holes
from geo_night_tone import DEFAULT_NIGHT_TONE, apply_tone, tone_lut
from geo_reproject import (DYNAMIC_TAGS, EGO_HALF, GT_FOV, GT_PITCH,
                           GT_POS, GT_YAW, ego_matrix, load_meta,
                           splat, transform_points)
from geo_splat import edge_f1, splat_soft

W, H = 768, 432
GROUND_Z_MAX = 0.35
VOXEL = 0.4

# 시간 누적 기본값 (2026-12-20 Lee 결정: short 0.4초 확정,
# 2026-12-21 Lee 결정: 누적 간격4 기본 확정).
# 현재 + 과거 2장, 간격 4프레임(0.2초), 총 0.4초 구간.
# 1프레임 = 시뮬레이션 0.05초. 구간 길이는 short 그대로 두고
# 간격만 2->4프레임으로 넓혔다. 근거: 실시간 속도 병목
# 실험(표시 50프레임) 주간 키프레임 688.8ms -> 354.7ms,
# SSIM 0.5781 -> 0.5745(-0.0036), 커버리지 0.9115 ->
# 0.9109. 키프레임마다 새로 계산하는 프레임이 2장->1장이
# 된다. 옛 간격2 (0,-2,-4,-6,-8)은
# collect_variant(temporal_offsets=...)로 명시하면 비교용으로
# 쓸 수 있다.
DEFAULT_ACCUMULATION = "short"
DEFAULT_TEMPORAL_OFFSETS = (0, -4, -8)

# 야간 시간 누적 기본값 (2026-12-21 Lee 결정: long08 확정,
# 같은 날 누적 간격4 기본 확정).
# 현재 + 과거 4장, 간격 4프레임(0.2초), 총 0.8초 구간이다.
# 야간 톤 감마0.25+밝기0.40배와 한 조합으로 확정됐고,
# 구간 길이는 그대로 두고 간격만 2->4프레임으로 넓혔다.
# 근거: 같은 야간 표시 50프레임 키프레임 681.4~697.2ms ->
# 346.6ms, SSIM 0.4757 -> 0.4741(-0.0016), 커버리지
# 0.8920 -> 0.8927, 엣지 F1은 오히려 상승(0.1060).
# temporal_offsets/offsets를 명시하면 옛 간격2 등 비교용
# 구간을 쓸 수 있다. 진짜 고속·급회전 잔상은 미검증이다.
DEFAULT_NIGHT_ACCUMULATION = "long08"
DEFAULT_NIGHT_TEMPORAL_OFFSETS = tuple(range(0, -20, -4))


def temporal_offsets_for(night=False):
    """주간/야간 기본 시간 누적 오프셋을 반환한다."""
    return (DEFAULT_NIGHT_TEMPORAL_OFFSETS if night
            else DEFAULT_TEMPORAL_OFFSETS)


def accumulation_for(night=False):
    """주간/야간 기본 시간 누적 이름을 반환한다."""
    return DEFAULT_NIGHT_ACCUMULATION if night else DEFAULT_ACCUMULATION

# DA3 수집 기본값 (2026-12-20 Lee 결정: batch_base336 확정).
# DA3-BASE + process_res 336 + 어안 4대 x 가상 핀홀 3뷰=12뷰를
# B 차원(서로 영향 없는 독립 샘플 묶음)으로 한 번에 추론한다.
# 근거: 같은 7쌍 SSIM 0.5040 동일, 고유 프레임당 수집
# 1.337초 -> 1.044초, 추론 42.2ms/뷰 -> 10.3ms/뷰.
# inference() 리스트 입력(N 차원, 같은 장면 다중 뷰)은 깊이가
# 섞이므로 쓰지 않는다. batch=False 명시 시 기존 뷰별 추론을
# 비교용으로 쓸 수 있다. DA3-SMALL 배치는 품질 -0.0064라
# 기본값이 아니다.
DEFAULT_DA3_COLLECTION = "batch_base336"
DEFAULT_DA3_BATCH = True

# DA3 전처리 기본값 (2026-12-20 Lee 결정: gpu_area 확정).
# 가상 핀홀 뷰 640x480을 336x252로 축소하고 ImageNet 평균·
# 표준편차로 정규화하는 전처리를, 12뷰 한 텐서로 GPU에서
# area 축소+정규화로 한 번에 한다. 근거: 같은 7쌍 전처리
# 76.6ms/프레임 -> 3.9ms, 고유 프레임당 0.920초 -> 0.843초,
# SSIM 0.5040 -> 0.5034(-0.0006), 커버리지 0.9843 -> 0.9859.
# CPU 전처리와 깊이가 완전 동일하진 않다(평균 상대 차이
# 1.70%, cv2 INTER_AREA와 torch area 축소 경계 가중 차이).
# preprocess="cpu_batch" 명시 시 기존 뷰별 CPU 전처리를
# 비교용으로 쓸 수 있고, "gpu_bilinear"도 비교용이다.
DEFAULT_DA3_PREPROCESS = "gpu_area"
DA3_PREPROCESS_CHOICES = ("gpu_area", "cpu_batch", "gpu_bilinear")

# DA3 깊이 합성 기본값 (2026-12-20 Lee 결정: gpu 합성 확정).
# 어안 4대를 가상 핀홀 3뷰씩 펼친 12뷰의 DA3 깊이를 카메라마다
# 한 장의 어안 깊이 지도로 합치는 단계(지면 앵커, 뷰별 독립
# 정렬, 뷰 간 공동 정렬, log 가중 합성, 색상 축소본)를 깊이
# 텐서를 GPU에 둔 채 수행한다. 근거: 같은 7쌍 cpu SSIM 0.5034·
# 커버리지 0.9859·0.841초/고유 프레임·합성 417.3ms,
# gpu SSIM 0.5035·0.9859·0.470초·합성 93.8ms, 같은 프레임
# 합성 깊이 상대 차이 평균 0.092%(p99 0.221%). cpu_sub2는
# SSIM -0.0013·깊이 p99 3.56%로 기각돼 기본값이 아니다.
# fused="cpu" 명시 시 기존 CPU 합성을 비교용으로 쓸 수 있다.
# GPU 합성은 기하 지면 앵커(anchor_mode="geo") 전용이다.
# 시맨틱 앵커 비교는 fused="cpu"를 명시해야 한다.
DEFAULT_DA3_FUSED = "gpu"
DA3_FUSED_CHOICES = ("gpu", "cpu")

# DA3 추론·합성 최적화 기본값 (2026-12-20 Lee 결정: combo 확정).
# combo = torch.compile(모델 그래프를 미리 컴파일해 GPU 커널
# 실행을 합치는 방식) 추론 + fused_fast 깊이 합성이다.
# fused_fast는 합성 float32(공동 정렬 설계행렬·누적), 표본 축소
# (앵커 ::4, 독립 정렬 상한 4000, 공동 지면 상한 1500/뷰,
# 겹침 상한 4000/쌍), IRLS(반복 재가중 최소제곱) 4회->2회다.
# 근거: 같은 7쌍 base SSIM 0.5091·커버리지 0.9858·추론
# 122.9ms·합성 97.8ms/고유 프레임·7쌍 14.2초,
# combo SSIM 0.5095·커버리지 0.9855·추론 92.5ms·합성 81.0ms·
# 7쌍 12.3초, 영상 SSIM 0.5532(기존 0.5527 동급).
# compile 첫 실행 컴파일 시간(캐시 없으면 약 40초, 있으면 수 초)
# 은 warmup_compile()로 흡수한다(geo_video 기본 경로가 DA3
# 로딩 직후 호출). compile이 실패하면 원본 모델로 폴백하고
# da3_opt_status()에 사유를 기록한다.
# compile_model=False/fused_fast=False 명시 시 기존 경로를
# 비교용으로 쓸 수 있다. DA3-SMALL+compile은 SSIM -0.0042
# 품질 교환이라 기본값이 아니다.
DEFAULT_DA3_OPT = "combo"
DEFAULT_DA3_COMPILE = True
DEFAULT_DA3_FUSED_FAST = True

# DA3 가상 핀홀 뷰 기본값 (2026-12-20 Lee 결정: views4_down 확정).
# 어안 카메라당 center/left/right에 아래쪽 근거리 지면을 보는
# down 뷰를 추가해 4뷰, 어안 4대 합계 16뷰를 한 묶음으로
# 추론한다. 근거: 같은 7쌍 SSIM 0.5095 -> 0.5119,
# 커버리지 0.9855 -> 0.9899, 영상 SSIM 0.5532 -> 0.5586.
# 대가는 추론 92.4 -> 121.9ms, 합성 79.5 -> 110.0ms로
# 고유 프레임당 약 60ms 증가다. process_res 상향은 역효과라
# 336을 유지한다. views=["center", "left", "right"] 명시 시
# 기존 3뷰를 비교용으로 쓸 수 있다.
DEFAULT_DA3_VIEW_MODE = "views4_down"
DEFAULT_DA3_VIEWS = ("center", "left", "right", "down")

# 겹침 영역 교차 깊이 보정 기본값 (2026-12-21 Lee 결정:
# cross_mean 확정). 어안 4대는 190도라 인접 카메라끼리 겹치는
# 영역이 넓다. 각 카메라 깊이에 인접 2대 깊이 점을 이 카메라로
# 옮겨(워핑) 같은 픽셀에서 log 평균을 내면 독립 추정치 3개가
# 합쳐져 노이즈가 준다. 근거(2026-12-20 겹침 영역 스테레오
# 실험, 같은 7쌍): base SSIM 0.5403·영상 0.5790·커버리지
# 0.9908, cross_mean SSIM 0.5454·영상 0.5871·엣지 F1 0.1501·
# 커버리지 0.9903, 보정 약 40~50ms/프레임(카메라 4대 합계).
# cross_median은 SSIM 0.5485로 더 높지만 커버리지 0.9823으로
# 떨어져 Lee가 균형 쪽인 cross_mean을 골랐다. 색상 일치
# 스테레오 탐색은 전부 기준선 아래라 기본값이 아니다.
# depth_correction="none" 명시 시 보정 없는 기존 경로,
# "cross_median" 명시 시 중앙값 변형을 비교용으로 쓸 수 있다.
# 보정은 GPU 연산이라 CUDA가 없으면 원본 깊이로 폴백하고
# depth_correction_status()에 사유를 기록한다.
# 고속·급회전·야간·비 구간 전이는 미검증이다.
DEFAULT_DEPTH_CORRECTION = "cross_mean"
DEPTH_CORRECTION_CHOICES = ("cross_mean", "cross_median", "none")
# 교차 보정·점구름 구성 GPU 잔류 기본값 (2026-12-21 Lee 결정).
# 정렬·합성 배치화 뒤에도 합성 깊이·색상 축소본을 CPU로 내렸다가
# 교차 보정에서 다시 올리고, 점구름을 CPU에서 만든 뒤 캐시로 다시
# 올리는 왕복이 남아 있었다. 기본 경로는 합성 텐서를 GPU에 둔 채
# 인접 카메라 워핑 8개를 한 배치로 보정하고 점구름까지 GPU에서
# 만들어 PointCacheGpu에 바로 넣는다. cross_gpu=False 명시 시
# 기존 CPU 왕복 경로를 비교용으로 쓸 수 있다.
DEFAULT_CROSS_GPU = True
CROSS_NEIGHBORS = {
    "front": ("left", "right"),
    "rear": ("left", "right"),
    "left": ("front", "rear"),
    "right": ("front", "rear"),
}

# 렌더·구성 기본값 (2026-12-20 Lee 결정: both+구성 GPU 확정).
# both는 스플랫(점구름을 화면 픽셀에 가우시안 가중으로 번지게
# 찍는 단계) GPU 투영+오프셋 순회 누적과, 추출 ego(자기 차량)
# 고정 래스터 GPU float32 합성을 함께 쓰는 렌더다. 구성 GPU는
# 프레임별 점구름을 GPU 텐서 캐시에 두고 자세 변환·ego 상자
# 제외·동적 제외까지 GPU에서 수행해 렌더에 바로 넘긴다.
# 근거: 같은 7쌍 both SSIM 0.5035·커버리지 0.9859로 base와
# 동일하고 렌더 385.6ms -> 139.4ms/키프레임, 구성은 영상
# 25키프레임에서 현행 재구성 406.1ms -> GPU cold 28.3ms/
# warm 5.8ms/키프레임, 영상 SSIM 0.5480 동일이었다.
# 점구름 캐시는 현재 누적 구간 밖 프레임을 폐기해 수명을
# 제한한다(PointCache.prune_to_window). 구간은 short 기본
# 오프셋 0/-2/-4/-6/-8이라 캐시는 최대 5프레임이다.
# render_mode="base"/"ego_gpu"/"splat_gpu"와
# construction_mode="cpu"는 비교용으로 명시할 수 있다.
# 추출 ego 에셋이 없으면 ego 합성만 절차적 폴백으로 내려가고
# 스플랫 GPU는 유지한다. CUDA가 없으면 기존 CPU 렌더로 간다.
DEFAULT_RENDER_MODE = "both"
RENDER_MODE_CHOICES = ("both", "base", "ego_gpu", "splat_gpu")
DEFAULT_CONSTRUCTION_MODE = "gpu_cache"
CONSTRUCTION_MODE_CHOICES = ("gpu_cache", "cpu")

# 스플랫·렌더 표현 기본값 (2026-12-20 Lee 결정:
# scale30_tol15 확정, triton_fused 커널 유지).
# scale30_tol15는 반경 배율 3.0 + 깊이 허용오차 1.5m로
# 점을 더 부드럽게 번지게 찍는 균형 후보이다. 근거:
# views4_down 같은 7쌍 SSIM 0.5119 -> 0.5403, 영상
# 0.5586 -> 0.5790, 엣지 F1 0.2075 -> 0.1468, 렌더
# 16.1 -> 16.3ms로 사실상 동일. SSIM 최대 후보
# scale40_tol30(0.5526)은 건물·먼 차량 윤곽 뭉개짐이
# 더 커서 Lee가 균형 후보를 골랐다. 야간·고속·급회전
# 전이는 미검증이다. splat_mode="triton_fused" 명시 시
# 기존 반경 배율 2.0·허용오차 0.75m를 비교용으로 쓴다.
# preagg는 점 사전 집계다: 같은 중심 픽셀·같은 반경의 점들을
# 스플랫 전에 하나로 합치며, mean은 색 평균+최근접 깊이를 쓴다.
# cap4는 가까운 점이 번지는 최대 반경을 4픽셀로 제한해 오프셋
# 순회를 13x13=169회에서 9x9=81회로 줄인다. triton_fused는
# Triton(GPU 커널 작성 도구) 커널 1개가 점마다 오프셋 81회를
# 커널 안에서 순회해 동기화 없는 원자적 덧셈으로 누적한다.
# 근거: 같은 7쌍 preagg_mean_cap4(base_loop) SSIM 0.5091·
# 커버리지 0.9858·스플랫 70.1ms, triton_fused SSIM·커버리지
# 동일·스플랫 7.2ms(약 10배)·렌더 합 81.7->18.6ms, 영상
# SSIM 0.5527 동일·키프레임 중앙값 0.394->0.330초.
# Triton이 없거나 커널 실행이 실패하면 expand_group(반경
# 그룹별 점x오프셋 펼침, 같은 7쌍 스플랫 12.8ms·품질 동일)
# 으로 폴백한다. 첫 실행 커널 컴파일은 warmup_splat_kernel()
# 로 흡수한다(geo_video 기본 경로가 시작 시 호출).
# 주의: 깊이와 무관하게 같은 픽셀 색을 평균하므로 전경·배경
# 경계에서 색이 섞일 수 있고, 야간·비·고속 전이는 미검증이다.
# splat_mode="preagg_mean_cap4"(기존 오프셋 루프) 또는
# "both_cap6"(cap6·사전 집계 없음) 명시 시 비교용으로 쓸 수
# 있다. soft_r3 비교 모드는 기존 cap6·사전 집계 없음·기존
# 오프셋 루프로 유지한다(실험은 soft_r2 기준).
DEFAULT_RENDER_EXPR = "scale30_tol15"
DEFAULT_SPLAT_RADIUS_SCALE = 3.0
DEFAULT_SPLAT_DEPTH_TOL = 1.5
DEFAULT_SPLAT_MODE = "scale30_tol15"
SPLAT_MODE_CHOICES = ("scale30_tol15", "triton_fused",
                      "preagg_mean_cap4", "both_cap6")
DEFAULT_SPLAT_CAP = 4
DEFAULT_SPLAT_PREAGG = "mean"
DEFAULT_SPLAT_KERNEL = "triton_fused"
SPLAT_KERNEL_CHOICES = ("triton_fused", "expand_group",
                        "base_loop")
DEFAULT_SPLAT_FALLBACK = "expand_group"
# (cap, preagg, kernel, radius_scale, depth_tol)
_SPLAT_MODE_PARAMS = {
    "scale30_tol15": (DEFAULT_SPLAT_CAP, DEFAULT_SPLAT_PREAGG,
                      DEFAULT_SPLAT_KERNEL,
                      DEFAULT_SPLAT_RADIUS_SCALE,
                      DEFAULT_SPLAT_DEPTH_TOL),
    "triton_fused": (DEFAULT_SPLAT_CAP, DEFAULT_SPLAT_PREAGG,
                     DEFAULT_SPLAT_KERNEL, 2.0, 0.75),
    "preagg_mean_cap4": (DEFAULT_SPLAT_CAP, DEFAULT_SPLAT_PREAGG,
                         "base_loop", 2.0, 0.75),
    "both_cap6": (6, None, "base_loop", 2.0, 0.75),
}
# 마지막 스플랫 커널 실제 사용 상태 (폴백 여부 기록용).
_splat_kernel_status = {"requested": None, "used": None,
                        "fallback_reason": None}
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def da3_target_size(w, h, process_res, patch=14):
    """InputProcessor upper_bound_resize + patch 배수 반올림 재현."""
    longest = max(w, h)
    if longest != process_res:
        scale = process_res / float(longest)
        w = max(1, int(round(w * scale)))
        h = max(1, int(round(h * scale)))

    def nearest(x):
        down = (x // patch) * patch
        up = down + patch
        return up if abs(up - x) <= abs(x - down) else down
    return max(patch, nearest(w)), max(patch, nearest(h))


def gpu_preprocess_tensor(torch, x, process_res, mode="gpu_area"):
    """GPU uint8 뷰 텐서 (B,H,W,3) -> (B,1,3,H,W) 정규화 텐서."""
    import torch.nn.functional as F
    if mode not in ("gpu_area", "gpu_bilinear"):
        raise ValueError(mode)
    h, w = x.shape[1], x.shape[2]
    tw, th = da3_target_size(w, h, process_res)
    x = x.permute(0, 3, 1, 2).float() / 255.0
    if (tw, th) != (w, h):
        if mode == "gpu_area":
            x = F.interpolate(x, size=(th, tw), mode="area")
        else:
            x = F.interpolate(x, size=(th, tw), mode="bilinear",
                              align_corners=False, antialias=True)
    mean = torch.tensor(_IMAGENET_MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, device="cuda").view(1, 3, 1, 1)
    x = (x - mean) / std
    return x[:, None].contiguous()


def gpu_preprocess(torch, arrs, process_res, mode="gpu_area"):
    """뷰 uint8 배열 목록 -> (B,1,3,H,W) 정규화 GPU 텐서.

    gpu_area가 기본값이다. gpu_bilinear는 비교용이다.
    """
    x = torch.from_numpy(np.stack(arrs)).cuda()
    return gpu_preprocess_tensor(torch, x, process_res, mode)


def stride_step(n, max_n):
    """n개를 max_n 이하로 줄이는 결정적 간격."""
    if n <= max_n:
        return 1
    return int(math.ceil(n / max_n))


def overlap_pairs(src_list):
    """뷰별 src_index(2D)에서 겹침 대응 쌍을 미리 계산한다.

    da3_joint.build_equations의 겹침 부분과 같은 규칙이다:
    4픽셀 간격 부분표본, 뷰마다 src 첫 관측만, 쌍마다 공통
    src의 부분표본 평탄 인덱스 (idx_i, idx_j)를 돌려준다.
    기하 고정이라 프레임과 무관하게 재사용할 수 있다.
    """
    per_view = []
    for src in src_list:
        sub = src[::4, ::4].ravel()
        uniq, first = np.unique(sub, return_index=True)
        per_view.append((uniq, first))
    pairs = []
    for i in range(len(src_list)):
        for j in range(i + 1, len(src_list)):
            src_i, first_i = per_view[i]
            src_j, first_j = per_view[j]
            _common, a, b = np.intersect1d(
                src_i, src_j, assume_unique=True,
                return_indices=True)
            pairs.append((i, j, first_i[a], first_j[b]))
    return pairs


def geometric_anchor_mask(pred, cos_axis, ground_t):
    """시맨틱 없이 지면 앵커 픽셀을 고른다.

    ground_t: 광선이 z=0 평면과 만나는 거리(아래 방향 광선만 유한).
    지면 픽셀은 pred*cos_axis ~= ground_t라 로그 비율이 0 근처에
    몰리고, 물체 픽셀은 pred가 짧아 비율이 양으로 흩어진다.
    가장 밀집한 0.1 폭 구간을 찾아 그 중심 +-0.35 안을 앵커로 한다.
    """
    valid = (np.isfinite(pred) & np.isfinite(ground_t)
             & (pred > 0) & (cos_axis > 0.2)
             & (ground_t > 2) & (ground_t < 25))
    mask = np.zeros(pred.shape, dtype=bool)
    if valid.sum() < 50:
        return mask
    # 클러스터 중심 추정은 결정적 부분표본(4픽셀 간격)으로 충분하다
    # (2026-12-19 속도 최적화; 최종 keep 판정은 전체 픽셀 기준).
    sub = np.zeros_like(valid)
    sub[::2, ::2] = valid[::2, ::2]
    log_sub = np.log(ground_t[sub] * cos_axis[sub] / pred[sub])
    # 전체 픽셀 log는 비율 경계 비교로 대체한다 (결과 동일,
    # 2026-12-20 속도 최적화).
    ratio = ground_t[valid] * cos_axis[valid] / pred[valid]
    # 지면 클러스터는 비율이 가장 작은 쪽에 있다(물체는 지면 교차보다
    # 가까워 비율이 큼). 가장 밀집한 구간이 물체일 수 있으므로,
    # 낮은 쪽에서 처음 나타나는 밀집 구간을 지면으로 본다.
    lo, hi = np.percentile(log_sub, [1, 99])
    bins = np.arange(lo, hi + 0.05, 0.05)
    if len(bins) < 2:
        return mask
    hist, edges = np.histogram(log_sub, bins=bins)
    threshold = max(0.3 * hist.max(), 5)
    first = int(np.argmax(hist >= threshold))
    in_peak = (log_sub >= edges[first]) & (log_sub < edges[first] + 0.2)
    center = float(np.median(log_sub[in_peak]))
    keep = (ratio > np.exp(center - 0.35)) & (ratio < np.exp(center + 0.35))
    idx = np.flatnonzero(valid)
    mask.flat[idx[keep]] = True
    return mask


def _voxel_keys(points, voxel=VOXEL):
    cell = np.floor(points / voxel).astype(np.int64) + 256
    cell = np.clip(cell, 0, 511)
    return (cell[:, 0] * 512 + cell[:, 1]) * 512 + cell[:, 2]


def _voxel_cells(points, voxel=VOXEL):
    cell = np.floor(points / voxel).astype(np.int64) + 256
    return np.clip(cell, 0, 511)


def prepare_dynamic_reference(current_points):
    """현재 점구름 복셀 격자를 27 이웃으로 팽창해 한 번만 준비한다.

    과거 프레임마다 이웃 키를 확장·정렬하던 기존 방식은 출력
    1장(과거 4장)당 약 0.53초가 들었다. 격자 팽창을 한 번
    준비해 재사용하면 약 0.09초로 줄고 유지 마스크는 동일하다
    (2026-12-20 점구름 구성 최적화). scipy가 없으면 None을
    반환해 기존 키 확장 방식으로 폴백한다."""
    if len(current_points) == 0:
        return None
    try:
        from scipy import ndimage
    except ImportError:
        return None
    cell = _voxel_cells(current_points)
    lo = np.clip(cell.min(axis=0) - 1, 0, 511)
    hi = np.clip(cell.max(axis=0) + 1, 0, 511)
    grid = np.zeros(tuple((hi - lo + 1).tolist()), dtype=bool)
    q = cell - lo
    grid[q[:, 0], q[:, 1], q[:, 2]] = True
    dilated = ndimage.binary_dilation(
        grid, structure=np.ones((3, 3, 3), dtype=bool))
    return dilated, lo, hi


def geometric_dynamic_keep(past_points, current_points=None,
                           reference=None, indices=None):
    """과거 점 유지 마스크. 지면 높이 점은 유지, 높은 점은 현재
    점구름 복셀 이웃(27칸)에 있을 때만 유지한다.

    reference는 prepare_dynamic_reference 결과다. 과거 프레임이
    여럿이면 한 번 준비해 재사용하는 쪽이 빠르다. indices를
    주면 그 부분집합에 대한 마스크를 돌려주며, 부분집합 점
    배열을 복사하지 않는다."""
    if indices is not None:
        keep = past_points[indices, 2] < GROUND_Z_MAX
        high_local = np.flatnonzero(~keep)
        high = indices[high_local]
    else:
        keep = past_points[:, 2] < GROUND_Z_MAX
        high_local = high = np.flatnonzero(~keep)
    if reference is None and current_points is not None:
        reference = prepare_dynamic_reference(current_points)
    if reference is None:
        if current_points is None or len(current_points) == 0:
            return keep
        # scipy 없는 환경 폴백: 이웃 키 확장 방식 (결과 동일).
        cur_keys = np.unique(_voxel_keys(current_points))
        cell = np.stack([cur_keys // (512 * 512),
                         (cur_keys // 512) % 512,
                         cur_keys % 512], axis=1)
        neigh = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    c = cell + np.array([dx, dy, dz])
                    ok = np.all((c >= 0) & (c < 512), axis=1)
                    c = c[ok]
                    neigh.append((c[:, 0] * 512 + c[:, 1]) * 512 + c[:, 2])
        near_keys = np.unique(np.concatenate(neigh))
        subset = (past_points[indices] if indices is not None
                  else past_points)
        past_keys = _voxel_keys(subset)
        pos = np.searchsorted(near_keys, past_keys)
        pos_clip = np.minimum(pos, len(near_keys) - 1)
        near = near_keys[pos_clip] == past_keys
        return keep | near
    dilated, lo, hi = reference
    if len(high) == 0:
        return keep
    cell = _voxel_cells(past_points[high])
    inside = np.all((cell >= lo) & (cell <= hi), axis=1)
    idx = high_local[inside]
    q = cell[inside] - lo
    hit = dilated[q[:, 0], q[:, 1], q[:, 2]]
    keep[idx[hit]] = True
    return keep


class Da3DepthMode(Da3Depth):
    """anchor_mode: 'sem' | 'geo'."""

    def __init__(self, model_path, anchor_mode, eval_gt=False,
                 unfold_w=640, unfold_h=480,
                 process_res=DEFAULT_PROCESS_RES, views=None,
                 night=False, night_tone=None,
                 batch=DEFAULT_DA3_BATCH,
                 preprocess=DEFAULT_DA3_PREPROCESS,
                 fused=DEFAULT_DA3_FUSED,
                 compile_model=DEFAULT_DA3_COMPILE,
                 fused_fast=DEFAULT_DA3_FUSED_FAST,
                 depth_correction=DEFAULT_DEPTH_CORRECTION,
                 fused_batched=True, cross_gpu=DEFAULT_CROSS_GPU,
                 rig=None, fisheye_fov_deg=FOV_DEG):
        super().__init__(model_path, process_res=process_res)
        # 품질 교환 변형 옵션. process_res 기본값 336은
        # 2026-12-20 Lee 결정, 기존 504는 명시하면 비교용.
        self.unfold_w, self.unfold_h = unfold_w, unfold_h
        # 어안 세팅(카메라 높이·기울기 rig와 화각). 기본값은
        # surface rig + 190도이며, 실험에서만 바꾼다.
        self.rig = RIG if rig is None else rig
        self.fisheye_fov_deg = float(fisheye_fov_deg)
        self.process_res = process_res
        self.views = list(views) if views else list(DEFAULT_DA3_VIEWS)
        self.anchor_mode = anchor_mode
        # 야간 기본 톤 매핑 (2026-12-21 Lee 결정: 감마0.25+0.40배
        # 확정). night=True면 깊이 입력과 점구름 색상에
        # DEFAULT_NIGHT_TONE을 건다. 주간 적용·자동 전환은
        # 미검증이라 기본(주간)은 무보정이고, night_tone을
        # 명시하면 그 값으로 덮어쓴다("identity"면 야간에서도 끔).
        self.night = night
        self.night_tone = (night_tone if night_tone is not None
                           else DEFAULT_NIGHT_TONE if night
                           else "identity")
        # 정답 깊이 대조 통계는 실험용이다. 실차 경로에는 정답이
        # 없으므로 기본 끔 (2026-12-19 속도 최적화).
        self.eval_gt = eval_gt
        self.batch = batch
        if preprocess not in DA3_PREPROCESS_CHOICES:
            raise ValueError(preprocess)
        self.preprocess = preprocess
        if fused not in DA3_FUSED_CHOICES:
            raise ValueError(fused)
        if fused == "gpu" and anchor_mode != "geo":
            raise ValueError(
                "GPU 깊이 합성은 anchor_mode='geo' 전용이다. "
                "시맨틱 앵커 비교는 fused='cpu'를 명시할 것")
        self.fused = fused
        # combo 기본값 (2026-12-20 Lee 결정). compile은 forward
        # 직접 호출 경로(_batch_predict)에만 걸리고, 뷰별
        # inference() 경로(_run)와 cpu_batch 전처리 헬퍼는
        # 원본 모델을 쓴다. 첫 컴파일은 warmup_compile() 흡수,
        # 실패 시 원본 폴백+사유 기록.
        self.compile_model = bool(compile_model)
        self.fused_fast = bool(fused_fast)
        if depth_correction not in DEPTH_CORRECTION_CHOICES:
            raise ValueError(depth_correction)
        self.depth_correction = depth_correction
        self._depth_correction_ms = []
        self._depth_correction_events = []
        self._depth_correction_frac = []
        self._depth_correction_fallback = None
        self._raw_model = self.model
        self._compile_used = False
        self._compile_succeeded = False
        self._compile_fallback_reason = None
        self._compile_warmup = None
        if self.compile_model:
            try:
                self.model = self.torch.compile(self.model)
                self._compile_used = True
            except Exception as exc:  # 컴파일 래핑 실패 폴백
                self.model = self._raw_model
                self._compile_fallback_reason = (
                    f"{type(exc).__name__}: {exc}")
        self._batch_preds = {}
        self._gpu_preds = {}
        self._geom_gpu = {}
        self._geom_batched = {}
        self.fused_batched = bool(fused_batched)
        self.cross_gpu = bool(cross_gpu)
        self._unfold_idx_gpu = {}
        self._tone_lut_gpu = {}
        self._img_gpu_cache = {}
        self._cache = {}
        self._rgb_small_cache = {}
        self._img_cache = {}

    def _forward(self, batch):
        """배치 forward. compile 첫 실행 실패 시 원본으로 폴백한다."""
        try:
            with self.torch.no_grad():
                out = self.model(batch, None, None, [], False,
                                 False, "saddle_balanced")
        except Exception as exc:
            if not self._compile_used or self._compile_succeeded:
                raise
            self.model = self._raw_model
            self._compile_used = False
            self._compile_fallback_reason = (
                f"{type(exc).__name__}: {exc}")
            with self.torch.no_grad():
                out = self.model(batch, None, None, [], False,
                                 False, "saddle_balanced")
        self._compile_succeeded = True
        return out

    def warmup_compile(self):
        """compile 첫 컴파일을 더미 12뷰 배치로 흡수한다.

        geo_video 기본 경로가 DA3 로딩 직후 호출한다. 첫 실행
        (컴파일 포함)과 두 번째 실행(정상 추론) 시간을 기록해
        상태 dict를 반환한다. compile을 안 쓰면 즉시 반환한다.
        """
        if self._compile_warmup is not None:
            return dict(self._compile_warmup)
        status = {"requested": self.compile_model,
                  "used": self._compile_used,
                  "fallback_reason":
                      self._compile_fallback_reason,
                  "warmup_ms": None, "steady_ms": None}
        if self.compile_model:
            tw, th = da3_target_size(self.unfold_w, self.unfold_h,
                                     self.process_res)
            n = len(CAMERAS) * len(self.views)
            dummy = self.torch.zeros(
                (n, 1, 3, th, tw), dtype=self.torch.float32,
                device="cuda")
            # 1회차는 컴파일, 2회차도 autotune 잔여가 있어
            # 3회차 시간을 steady로 기록한다 (실측 375->91ms).
            for i in range(3):
                self.torch.cuda.synchronize()
                t0 = time.perf_counter()
                self._forward(dummy)
                self.torch.cuda.synchronize()
                ms = round((time.perf_counter() - t0) * 1000, 1)
                if i == 0:
                    status["warmup_ms"] = ms
                status["steady_ms"] = ms
            status["used"] = self._compile_used
            status["fallback_reason"] = \
                self._compile_fallback_reason
            del dummy
        self._compile_warmup = status
        return dict(status)

    def da3_opt_status(self):
        """combo 적용 상태 (compile 사용/폴백·fused_fast)."""
        return {"opt": DEFAULT_DA3_OPT,
                "compile_requested": self.compile_model,
                "compile_used": self._compile_used,
                "compile_fallback_reason":
                    self._compile_fallback_reason,
                "compile_warmup": (dict(self._compile_warmup)
                                   if self._compile_warmup
                                   else None),
                "fused_fast": self.fused_fast}

    def depth_correction_status(self):
        """교차 깊이 보정 적용 상태 (방식·폴백·시간·비율)."""
        ms = list(self._depth_correction_ms)
        # GPU 잔류 경로는 동기화를 피하려고 CUDA 이벤트 쌍으로
        # 기록한다. 상태 조회 시점에야 경과 시간을 읽는다.
        for start, end in self._depth_correction_events:
            end.synchronize()
            ms.append(start.elapsed_time(end))
        frac = [float(f) for f in self._depth_correction_frac]
        return {"mode": self.depth_correction,
                "default": DEFAULT_DEPTH_CORRECTION,
                "cross_gpu": self.cross_gpu,
                "fallback_reason": self._depth_correction_fallback,
                "frames": len(ms),
                "ms_per_frame_median": (
                    round(float(np.median(ms)), 1) if ms else None),
                "corrected_frac_mean": (
                    round(float(np.mean(frac)), 4) if frac else None)}

    def _run(self, arr):
        # 뷰별 inference() 경로는 compile 대상이 아니다(예전
        # compile 무효가 이 경로였다). 원본 모델로 실행한다.
        model, self.model = self.model, self._raw_model
        try:
            return super()._run(arr)
        finally:
            self.model = model

    def preload_frame(self, frame_dir):
        """카메라 4대 PNG를 스레드로 병렬 디코딩한다.

        직렬 약 0.17초 -> 병렬 약 0.06초/프레임 (2026-12-20).
        실차에서는 PNG 디코딩 자체가 없다. 결과 배열은 동일하다.
        기본 batch_base336 경로에서는 이어서 12뷰를 B 차원
        배치로 한 번에 추론해 둔다.
        """
        if not all((frame_dir, n) in self._img_cache for n in CAMERAS):
            from concurrent.futures import ThreadPoolExecutor

            def load(name):
                img = np.asarray(Image.open(
                    os.path.join(frame_dir, f"{name}.png")).convert("RGB"))
                return name, img
            with ThreadPoolExecutor(max_workers=len(CAMERAS)) as ex:
                for name, img in ex.map(load, CAMERAS):
                    self._img_cache[(frame_dir, name)] = img
        if self.batch:
            todo = [n for n in CAMERAS
                    if (self.anchor_mode, self.night_tone, frame_dir, n)
                    not in self._cache
                    and (self.night_tone, frame_dir, n)
                    not in self._batch_preds
                    and (self.night_tone, frame_dir, n)
                    not in self._gpu_preds]
            if todo:
                self._batch_predict(frame_dir, todo)

    def _unfold_indices(self, name, img_shape):
        """뷰별 어안 평탄 인덱스 GPU 텐서 (리그 고정, 캐시)."""
        h, w = img_shape[:2]
        key = (name, h, w, self.unfold_w, self.unfold_h,
               rig_key(self.rig), self.fisheye_fov_deg,
               tuple(self.views))
        if key in self._unfold_idx_gpu:
            return self._unfold_idx_gpu[key]
        idxs = []
        for view_name in self.views:
            yaw, pitch = VIEWS[view_name]
            gkey = (name, yaw, pitch, self.unfold_w,
                    self.unfold_h, 90.0, h, w, rig_key(self.rig),
                    self.fisheye_fov_deg)
            cached = da3_multiview._unfold_geom_cache.get(gkey)
            if cached is None:
                dummy = np.zeros((h, w, 3), dtype=np.uint8)
                unfold_view(dummy, None, name, yaw, pitch,
                            out_w=self.unfold_w,
                            out_h=self.unfold_h, rig=self.rig,
                            fisheye_fov_deg=self.fisheye_fov_deg)
                cached = da3_multiview._unfold_geom_cache[gkey]
            idxs.append(self.torch.from_numpy(
                np.ascontiguousarray(cached[2]["_flat_idx"])).cuda())
        self._unfold_idx_gpu[key] = idxs
        return idxs

    def _toned_gpu_img(self, frame_dir, name, img):
        """톤 적용된 어안 이미지를 GPU에 올린다 (LUT 비트 동일).

        점별 톤이 아니면 None을 반환해 CPU 경로로 폴백한다.
        결과는 _fused_gpu의 색상 축소본이 재사용한다.
        """
        torch = self.torch
        x = torch.from_numpy(np.ascontiguousarray(img)).cuda()
        if self.night_tone != "identity":
            lut = self._tone_lut_gpu.get(self.night_tone)
            if lut is None:
                lut_np = tone_lut(self.night_tone)
                if lut_np is None:
                    return None
                lut = torch.from_numpy(lut_np).cuda()
                self._tone_lut_gpu[self.night_tone] = lut
            x = lut[x.long()]
        self._img_gpu_cache[(self.night_tone, frame_dir, name)] = x
        return x

    def _batch_predict(self, frame_dir, names):
        """names 카메라들의 가상 핀홀 뷰를 B 차원 배치로 추론한다.

        각 뷰를 독립 샘플로 전처리한 뒤 B 차원으로 쌓아 모델을
        한 번만 호출한다. 결과는 (night_tone, frame_dir, 카메라)
        키로 뷰 순서대로 보관한다.
        """
        arrs, owners = [], []
        view_tensors = []
        # GPU 전개 (2026-12-21): 어안 이미지를 한 번만 올려
        # 캐시된 평탄 인덱스로 뷰를 모은다. CPU np.take와
        # 같은 최근접 샘플링이라 입력이 비트 동일하고, 뷰
        # 배열의 호스트 복사·스택이 사라진다.
        use_gpu_unfold = (self.preprocess != "cpu_batch"
                          and _cuda_available()
                          and (self.night_tone == "identity"
                               or tone_lut(self.night_tone)
                               is not None))
        for name in names:
            img = self._img_cache.get((frame_dir, name))
            if img is None:
                img = np.asarray(Image.open(
                    os.path.join(frame_dir, f"{name}.png")).convert("RGB"))
                self._img_cache[(frame_dir, name)] = img
            if use_gpu_unfold:
                x = self._toned_gpu_img(frame_dir, name, img)
                flat = x.reshape(-1, 3)
                for idx in self._unfold_indices(name, img.shape):
                    view_tensors.append(
                        flat.index_select(0, idx).reshape(
                            self.unfold_h, self.unfold_w, 3))
                    owners.append(name)
                continue
            if self.night_tone != "identity":
                img = apply_tone(img, self.night_tone)
            for view_name in self.views:
                view = unfold_view(img, None, name, *VIEWS[view_name],
                                   out_w=self.unfold_w,
                                   out_h=self.unfold_h, rig=self.rig,
                                   fisheye_fov_deg=self.fisheye_fov_deg)
                arrs.append(view["image"])
                owners.append(name)
        n_views_total = len(owners)
        if use_gpu_unfold and view_tensors:
            batch = gpu_preprocess_tensor(
                self.torch, self.torch.stack(view_tensors),
                self.process_res, self.preprocess)
        elif self.preprocess == "cpu_batch":
            # 비교용: 뷰별 CPU 전처리 (gpu_area 확정 전 기본).
            tensors = []
            for arr in arrs:
                imgs_cpu, ex, ix = self._raw_model._preprocess_inputs(
                    [arr], None, None, self.process_res,
                    "upper_bound_resize")
                imgs, _ex, _ix = self._raw_model._prepare_model_inputs(
                    imgs_cpu, ex, ix)
                tensors.append(imgs)
            batch = self.torch.cat(tensors, dim=0)
        else:
            batch = gpu_preprocess(self.torch, arrs,
                                   self.process_res, self.preprocess)
        self.torch.cuda.synchronize()
        t0 = time.time()
        out = self._forward(batch)
        self.torch.cuda.synchronize()
        per_view_ms = (time.time() - t0) * 1000 / n_views_total
        self.infer_ms.extend([per_view_ms] * n_views_total)
        depth_t = out["depth"][:, 0].float()
        if self.fused == "gpu":
            # 깊이를 GPU에 둔 채 전개 해상도로 확대한다
            # (CPU PIL 리사이즈 + 호스트 복사 제거).
            import torch.nn.functional as F
            if depth_t.shape[1:] != (self.unfold_h, self.unfold_w):
                depth_t = F.interpolate(
                    depth_t[:, None],
                    size=(self.unfold_h, self.unfold_w),
                    mode="bilinear", align_corners=False)[:, 0]
            depth_t = depth_t.contiguous()
            pos = 0
            for name in names:
                n = len(self.views)
                self._gpu_preds[(self.night_tone, frame_dir, name)] = \
                    depth_t[pos:pos + n]
                pos += n
            return
        depth = depth_t.cpu().numpy()
        grouped = {name: [] for name in names}
        for name, d in zip(owners, depth):
            if d.shape != (self.unfold_h, self.unfold_w):
                d = np.asarray(Image.fromarray(d).resize(
                    (self.unfold_w, self.unfold_h), Image.BILINEAR))
            grouped[name].append(d.astype(np.float32))
        for name, preds in grouped.items():
            self._batch_preds[(self.night_tone, frame_dir, name)] = preds

    def _predict_view(self, frame_dir, name, view_index, arr):
        if not self.batch:
            return self._run(arr)
        key = (self.night_tone, frame_dir, name)
        if key not in self._batch_preds:
            # preload 없이 직접 호출된 경우 이 카메라 3뷰만이라도
            # B 차원 배치로 추론한다. frame_points_mode 경로는
            # preload_frame에서 4대 12뷰를 한 번에 처리한다.
            self._batch_predict(frame_dir, [name])
        return self._batch_preds[key][view_index]

    def fused_depth(self, frame_dir, name):
        key = (self.anchor_mode, self.night_tone, frame_dir, name)
        if key in self._cache:
            return self._cache[key]
        if self.fused == "gpu":
            if self.anchor_mode != "geo":
                raise ValueError(
                    "GPU 깊이 합성은 anchor_mode='geo' 전용이다. "
                    "시맨틱 앵커 비교는 fused='cpu'를 명시할 것")
            result = self._fused_gpu(frame_dir, name)
            self._gpu_preds.pop(
                (self.night_tone, frame_dir, name), None)
        else:
            result = self._fused_depth_uncached(frame_dir, name)
            self._batch_preds.pop(
                (self.night_tone, frame_dir, name), None)
        self._cache[key] = result
        return result


    def evict_frame(self, frame_dir):
        """한 프레임의 깊이·RGB 캐시를 폐기한다.

        점구름 캐시가 누적 구간 밖 프레임을 버릴 때 함께
        호출해, 깊이 합성 캐시가 영상 길이에 비례해 자라지
        않게 한다. 다시 필요해지면 preload부터 재계산한다.
        폐기한 항목 수를 반환한다.
        """
        removed = 0
        for cache in (self._cache, self._rgb_small_cache,
                      self._img_cache, self._batch_preds,
                      self._gpu_preds, self._img_gpu_cache):
            for key in list(cache):
                if frame_dir in key:
                    del cache[key]
                    removed += 1
        return removed

    def _geometry(self, name, img_shape):
        """카메라별 기하 텐서와 겹침 쌍 (rig·화각별로 한 번만 준비)."""
        geom_key = (name, rig_key(self.rig), self.fisheye_fov_deg)
        if geom_key in self._geom_gpu:
            return self._geom_gpu[geom_key]
        torch = self.torch
        h, w = img_shape[:2]
        geoms = []
        for view_name in self.views:
            yaw, pitch = VIEWS[view_name]
            key = (name, yaw, pitch, self.unfold_w, self.unfold_h,
                   90.0, h, w, rig_key(self.rig),
                   self.fisheye_fov_deg)
            cached = da3_multiview._unfold_geom_cache.get(key)
            if cached is None:
                dummy = np.zeros((h, w, 3), dtype=np.uint8)
                unfold_view(dummy, None, name, yaw, pitch,
                            out_w=self.unfold_w, out_h=self.unfold_h,
                            rig=self.rig,
                            fisheye_fov_deg=self.fisheye_fov_deg)
                cached = da3_multiview._unfold_geom_cache[key]
            rest = cached[2]
            geoms.append({
                "cos": torch.from_numpy(
                    np.ascontiguousarray(rest["cos_axis"])).cuda(),
                "ground_t": torch.from_numpy(
                    np.ascontiguousarray(rest["ground_t"])).cuda(),
                "fuse_weight": torch.from_numpy(
                    np.ascontiguousarray(
                        rest["fuse_weight"])).cuda().ravel(),
                "fuse_lin": torch.from_numpy(
                    np.ascontiguousarray(
                        rest["fuse_lin"])).cuda(),
                "src_index": rest["src_v"] * 640 + rest["src_u"],
            })
        pairs = []
        for i, j, idx_i, idx_j in overlap_pairs(
                [g["src_index"] for g in geoms]):
            cos_i = geoms[i]["cos"][::4, ::4].ravel()
            cos_j = geoms[j]["cos"][::4, ::4].ravel()
            t_i = torch.from_numpy(idx_i.astype(np.int64)).cuda()
            t_j = torch.from_numpy(idx_j.astype(np.int64)).cuda()
            pairs.append({
                "i": i, "j": j, "idx_i": t_i, "idx_j": t_j,
                "cos_i": cos_i[t_i], "cos_j": cos_j[t_j],
            })
        out = (geoms, pairs)
        self._geom_gpu[geom_key] = out
        return out

    def _anchor_mask_gpu(self, pred, cos_axis, ground_t):
        torch = self.torch
        valid = (torch.isfinite(pred) & torch.isfinite(ground_t)
                 & (pred > 0) & (cos_axis > 0.2)
                 & (ground_t > 2) & (ground_t < 25))
        mask = torch.zeros_like(valid)
        # fused_fast는 앵커 표본을 ::4로 줄인다 (combo 기본값).
        step = 4 if self.fused_fast else 2
        sub = torch.zeros_like(valid)
        sub[::step, ::step] = valid[::step, ::step]
        log_sub = torch.log(ground_t[sub] * cos_axis[sub] / pred[sub])
        if len(log_sub) < 4:
            return mask
        # 고정 구간 히스토그램 (2026-12-21): 분위수 2회와
        # 유효 개수 동기화를 없앤다. 구간 폭 0.05는 기존과
        # 같고, 지면 클러스터(log 비율 약 0 근처)는 구간
        # 안에 충분히 들어간다.
        hist = torch.histc(log_sub, bins=120, min=-3.0, max=3.0)
        threshold = torch.clamp(0.3 * hist.max(), min=5)
        first = int(torch.argmax((hist >= threshold).int()))
        peak_lo = -3.0 + 0.05 * first
        in_peak = (log_sub >= peak_lo) & (log_sub < peak_lo + 0.2)
        center = float(torch.median(log_sub[in_peak]))
        ratio = ground_t * cos_axis / pred
        keep = valid & (ratio > math.exp(center - 0.35)) \
            & (ratio < math.exp(center + 0.35))
        return keep

    def _align_gpu(self, pred, cos_axis, ground_t, mask):
        torch = self.torch
        # fused_fast는 독립 정렬 표본 상한 4000·float32다.
        cap = 4000 if self.fused_fast else 20000
        idx = torch.nonzero(mask.ravel()).ravel()
        if len(idx) > cap:
            idx = idx[::stride_step(len(idx), cap)]
        p = pred.ravel()[idx]
        c = cos_axis.ravel()[idx]
        g = ground_t.ravel()[idx]
        ok = torch.isfinite(p) & torch.isfinite(g) & (p > 0) \
            & (c > 0.2)
        p, c, g = p[ok], c[ok], g[ok]
        if len(p) < 10:
            return 1.0, 0.0
        a0 = torch.median(g * c) / torch.clamp(torch.median(p),
                                               min=1e-9)
        resid = torch.abs(a0 * p / c - g)
        keep = resid < torch.clamp(3.0 * torch.median(resid),
                                   min=0.5)
        A = torch.stack([p[keep] / c[keep], 1.0 / c[keep]], dim=1)
        if self.fused_fast:
            sol = torch.linalg.lstsq(
                A, g[keep][:, None]).solution
        else:
            sol = torch.linalg.lstsq(
                A.double(), g[keep].double()[:, None]).solution
        return float(sol[0]), float(sol[1])

    def _joint_gpu(self, preds, geoms, masks, indep_params, pairs):
        torch = self.torch
        n_view = len(preds)
        ground = []
        for v in range(n_view):
            gt = geoms[v]["ground_t"]
            mask = (masks[v] & torch.isfinite(gt) & (gt > 2)
                    & (gt < 25) & (preds[v] > 0)
                    & (geoms[v]["cos"] > 0.2))
            # fused_fast는 공동 지면 표본 상한 1500/뷰다.
            cap = 1500 if self.fused_fast else 6000
            idx = torch.nonzero(mask.ravel()).ravel()
            if len(idx) > cap:
                idx = idx[::stride_step(len(idx), cap)]
            ground.append((preds[v].ravel()[idx],
                           geoms[v]["cos"].ravel()[idx],
                           gt.ravel()[idx]))
        n_ground = sum(len(g[0]) for g in ground)

        # 겹침 항: 미리 계산한 대응 쌍에서 현재 깊이로 거른다.
        pred_sub = [preds[v][::4, ::4].ravel() for v in range(n_view)]
        depth_sub = []
        for v in range(n_view):
            a, b = indep_params[v]
            depth_sub.append(
                ((a * preds[v][::4, ::4] + b)
                 / torch.clamp(geoms[v]["cos"][::4, ::4],
                               min=0.05)).ravel())
        ov_blocks = []
        for pair in pairs:
            i, j = pair["i"], pair["j"]
            di = depth_sub[i][pair["idx_i"]]
            dj = depth_sub[j][pair["idx_j"]]
            ok = (pred_sub[i][pair["idx_i"]] > 0) \
                & (pred_sub[j][pair["idx_j"]] > 0) \
                & (pair["cos_i"] > 0.5) & (pair["cos_j"] > 0.5) \
                & torch.isfinite(di) & torch.isfinite(dj) \
                & (di > 0.5) & (di < 40) & (dj > 0.5) & (dj < 40)
            ratio = di / dj
            ok = ok & (ratio >= 0.5) & (ratio <= 2.0)
            if self.fused_fast:
                # fused_fast는 겹침 표본 상한 4000/쌍이다.
                idx = torch.nonzero(ok).ravel()
                if len(idx) == 0:
                    continue
                if len(idx) > 4000:
                    idx = idx[::stride_step(len(idx), 4000)]
                ii, jj = pair["idx_i"][idx], pair["idx_j"][idx]
                ov_blocks.append({
                    "i": i, "j": j,
                    "p_i": pred_sub[i][ii],
                    "c_i": pair["cos_i"][idx],
                    "p_j": pred_sub[j][jj],
                    "c_j": pair["cos_j"][idx],
                    "d_ref": torch.sqrt(di[idx] * dj[idx]),
                    "w": (pair["cos_i"][idx]
                          * pair["cos_j"][idx]) ** 2,
                })
                continue
            if not bool(ok.any()):
                continue
            ov_blocks.append({
                "i": i, "j": j,
                "p_i": pred_sub[i][pair["idx_i"]][ok],
                "c_i": pair["cos_i"][ok],
                "p_j": pred_sub[j][pair["idx_j"]][ok],
                "c_j": pair["cos_j"][ok],
                "d_ref": torch.sqrt(di[ok] * dj[ok]),
                "w": (pair["cos_i"][ok] * pair["cos_j"][ok]) ** 2,
            })
        n_ov = sum(len(b["w"]) for b in ov_blocks)
        if n_ov and PRIMARY_LAMBDA > 0:
            w_sum = float(sum(float(b["w"].sum())
                              for b in ov_blocks))
            overlap_scale = math.sqrt(PRIMARY_LAMBDA * n_ground
                                      / w_sum)
        else:
            overlap_scale = 0.0

        rows = n_ground + (n_ov if overlap_scale > 0 else 0)
        # fused_fast는 공동 정렬 설계행렬·누적을 float32로 푼다.
        dtype = torch.float32 if self.fused_fast else torch.float64
        design = torch.zeros((rows, 2 * n_view), dtype=dtype,
                             device="cuda")
        rhs = torch.zeros(rows, dtype=dtype, device="cuda")
        base_w = torch.zeros(rows, dtype=dtype, device="cuda")
        pos = 0
        for v, (p, c, t) in enumerate(ground):
            n = len(p)
            if n == 0:
                continue
            design[pos:pos + n, 2 * v] = (p / (c * t)).to(dtype)
            design[pos:pos + n, 2 * v + 1] = (1.0 / (c * t)).to(dtype)
            rhs[pos:pos + n] = 1.0
            base_w[pos:pos + n] = 1.0
            pos += n
        if overlap_scale > 0:
            for b in ov_blocks:
                n = len(b["w"])
                sl = slice(pos, pos + n)
                design[sl, 2 * b["i"]] = (
                    b["p_i"] / (b["c_i"] * b["d_ref"])).to(dtype)
                design[sl, 2 * b["i"] + 1] = (
                    1.0 / (b["c_i"] * b["d_ref"])).to(dtype)
                design[sl, 2 * b["j"]] = (
                    -b["p_j"] / (b["c_j"] * b["d_ref"])).to(dtype)
                design[sl, 2 * b["j"] + 1] = (
                    -1.0 / (b["c_j"] * b["d_ref"])).to(dtype)
                base_w[sl] = (overlap_scale ** 2) * b["w"].to(dtype)
                pos += n

        theta0 = torch.tensor(
            [v for pair in indep_params for v in pair],
            dtype=dtype, device="cuda")
        theta = theta0.clone()
        # tolist 동기화 없이 텐서로 계산 (2026-12-21).
        scale = torch.ones_like(theta0)
        scale[0::2] = torch.clamp(theta0[0::2].abs(), min=0.1)
        prior_weight = 50.0
        prior_diag = prior_weight / scale ** 2
        # fused_fast는 IRLS 2회, 기존 경로는 4회다.
        for _ in range(2 if self.fused_fast else 4):
            resid = design @ theta - rhs
            huber = torch.where(
                resid.abs() <= 0.2, torch.ones_like(resid),
                0.2 / torch.clamp(resid.abs(), min=1e-9))
            w = base_w * huber
            ata = design.T @ (design * w[:, None])
            aty = design.T @ (w * rhs)
            ata[range(len(theta)), range(len(theta))] += prior_diag
            aty = aty + prior_weight * theta0 / scale ** 2
            # 수렴 조기 종료 동기화를 없앤다. 반복 횟수는
            # 고정이라 결과는 조기 종료 시와 같다 (수렴 뒤
            # 추가 반복은 theta를 바꾸지 않는다).
            theta = torch.linalg.solve(ata, aty)
        vals = theta.tolist()
        return [(float(vals[2 * v]), float(vals[2 * v + 1]))
                for v in range(n_view)]

    def _fused_gpu(self, frame_dir, name):
        torch = self.torch
        import torch.nn.functional as F
        img = self._img_cache.pop((frame_dir, name), None)
        # GPU 전개가 올려 둔 톤 적용 이미지가 있으면 재사용한다
        # (CPU 톤 LUT 재적용 + 재업로드 제거, 2026-12-21).
        x = self._img_gpu_cache.pop(
            (self.night_tone, frame_dir, name), None)
        if x is not None:
            img_shape = tuple(x.shape)
        else:
            if img is None:
                img = np.asarray(Image.open(
                    os.path.join(frame_dir, f"{name}.png"))
                    .convert("RGB"))
            if self.night_tone != "identity":
                img = apply_tone(img, self.night_tone)
            img_shape = img.shape
            x = torch.from_numpy(np.ascontiguousarray(img)).cuda()
        # 색상 축소본도 GPU에서 만든다 (PIL 리사이즈 제거).
        x = x.permute(2, 0, 1)[None].float()
        small = F.interpolate(x, size=(TARGET_H, TARGET_W),
                              mode="bilinear", align_corners=False,
                              antialias=True)[0]
        self._rgb_small_cache[(frame_dir, name)] = (
            small.permute(1, 2, 0).round().clamp(0, 255)
            .to(torch.uint8).cpu().numpy())

        key = (self.night_tone, frame_dir, name)
        if key not in self._gpu_preds:
            self._batch_predict(frame_dir, [name])
        preds_t = self._gpu_preds[key]
        geoms, pairs = self._geometry(name, img_shape)
        preds = [preds_t[v] for v in range(len(self.views))]
        masks, indep_params = [], []
        for v in range(len(self.views)):
            mask = self._anchor_mask_gpu(
                preds[v], geoms[v]["cos"], geoms[v]["ground_t"])
            masks.append(mask)
            indep_params.append(self._align_gpu(
                preds[v], geoms[v]["cos"], geoms[v]["ground_t"],
                mask))
        # 뷰별 동기화 4회 -> 카메라당 1회 (2026-12-21).
        anchor_frac = torch.stack(masks).float().mean(
            dim=(1, 2)).tolist()
        params = self._joint_gpu(preds, geoms, masks, indep_params,
                                 pairs)
        # fused_fast는 log 가중 누적도 float32다.
        acc_dtype = (torch.float32 if self.fused_fast
                     else torch.float64)
        acc = torch.zeros(TARGET_H * TARGET_W, dtype=acc_dtype,
                          device="cuda")
        wsum = torch.zeros_like(acc)
        for v in range(len(self.views)):
            a, b = params[v]
            depth = ((a * preds[v] + b)
                     / torch.clamp(geoms[v]["cos"], min=0.05))
            valid = ((depth > 0.1) & (depth < 60)).ravel()
            lin = geoms[v]["fuse_lin"][valid]
            weight = geoms[v]["fuse_weight"][valid].to(acc_dtype)
            acc.index_add_(0, lin,
                           weight * torch.log(
                               depth.ravel()[valid].to(acc_dtype)))
            wsum.index_add_(0, lin, weight)
        fused_t = torch.full_like(acc, float("nan"))
        ok = wsum > 0
        fused_t[ok] = torch.exp(acc[ok] / wsum[ok])
        fused = fused_t.reshape(TARGET_H, TARGET_W).cpu().numpy()
        stats = {"anchor_frac_mean": float(np.mean(anchor_frac)),
                 "coverage": float(np.mean(np.isfinite(fused)))}
        depth_path = os.path.join(frame_dir, f"{name}_depth.png")
        if self.eval_gt and os.path.exists(depth_path):
            gt = decode_carla_depth(np.asarray(
                Image.open(depth_path).convert("RGB")))
            valid = np.isfinite(gt) & (gt > 0.5) & (gt < 25)
            stats["gt_all"] = eval_depth(fused, gt, valid)
        return fused, stats

    # ---- 정렬·합성 배치화 (2026-12-21, Lee 결정) ----
    # 카메라 4대 x 가상 핀홀 4뷰 = 16뷰를 한 배치로 처리한다.
    # 기존 경로는 카메라마다 앵커 마스크·독립 정렬을 뷰별로
    # 돌리고(뷰당 GPU 동기화 여러 회), 공동 정렬 설계행렬을
    # 카메라마다 따로 만들어 풀었다. 배치 경로는 같은 수식을
    # 16뷰 텐서 연산 + 카메라 4대 공동 정렬 정규방정식 배치
    # 풀이로 수행해 작은 GPU 연산과 동기화를 묶는다.
    # fused_batched=False 명시 시 기존 카메라별 경로를 쓴다.

    def _batched_geometry(self, img_shape):
        """16뷰 기하 텐서와 겹침 쌍 패딩 인덱스 (리그 고정 캐시)."""
        key = (img_shape, rig_key(self.rig),
               self.fisheye_fov_deg, tuple(self.views))
        if key in self._geom_batched:
            return self._geom_batched[key]
        torch = self.torch
        cos, ground_t, fuse_w, fuse_lin = [], [], [], []
        pair_idx_i, pair_idx_j, pair_cos_i, pair_cos_j = [], [], [], []
        pair_ij = []
        for name in CAMERAS:
            geoms, pairs = self._geometry(name, img_shape)
            for g in geoms:
                cos.append(g["cos"])
                ground_t.append(g["ground_t"])
                fuse_w.append(g["fuse_weight"])
                fuse_lin.append(g["fuse_lin"])
            for pair in pairs:
                pair_idx_i.append(pair["idx_i"])
                pair_idx_j.append(pair["idx_j"])
                pair_cos_i.append(pair["cos_i"])
                pair_cos_j.append(pair["cos_j"])
                pair_ij.append((pair["i"], pair["j"]))
        n_pair = len(pair_ij)
        lmax = max(len(t) for t in pair_idx_i)

        def pad(tensors, fill, dtype):
            out = torch.full((n_pair, lmax), fill, dtype=dtype,
                             device="cuda")
            valid = torch.zeros((n_pair, lmax), dtype=torch.bool,
                                device="cuda")
            for r, t in enumerate(tensors):
                out[r, :len(t)] = t.to(dtype)
                valid[r, :len(t)] = True
            return out, valid

        idx_i, pair_valid = pad(pair_idx_i, 0, torch.int64)
        idx_j, _ = pad(pair_idx_j, 0, torch.int64)
        cos_i, _ = pad(pair_cos_i, 0.0, torch.float32)
        cos_j, _ = pad(pair_cos_j, 0.0, torch.float32)
        out = {
            "cos": torch.stack(cos),
            "ground_t": torch.stack(ground_t),
            "fuse_weight": torch.stack(fuse_w),
            "fuse_lin": torch.stack(fuse_lin),
            "pair_idx_i": idx_i, "pair_idx_j": idx_j,
            "pair_cos_i": cos_i, "pair_cos_j": cos_j,
            "pair_valid": pair_valid,
            "pair_ij": pair_ij,
        }
        self._geom_batched[key] = out
        return out

    @staticmethod
    def _masked_median(torch, values, mask):
        """행별 마스크 중앙값 (기존 torch.median과 같은 하위 중앙값)."""
        flat_v = values.reshape(values.shape[0], -1)
        flat_m = mask.reshape(mask.shape[0], -1)
        counts = flat_m.sum(dim=1)
        filled = torch.where(flat_m, flat_v,
                             torch.full_like(flat_v, float("inf")))
        ordered, _ = torch.sort(filled, dim=1)
        pos = ((counts - 1) // 2).clamp(min=0)
        med = ordered.gather(1, pos[:, None])[:, 0]
        return med, counts

    @staticmethod
    def _stride_select(torch, mask, cap):
        """행별 결정적 간격 표본 선택 (기존 idx[::stride] 재현)."""
        flat = mask.reshape(mask.shape[0], -1)
        counts = flat.sum(dim=1)
        stride = torch.clamp(
            (counts + cap - 1) // cap, min=1)
        rank = torch.cumsum(flat.int(), dim=1) - 1
        sel = flat & (rank % stride[:, None] == 0)
        return sel.reshape(mask.shape), counts

    def _anchor_align_batched(self, preds, geom):
        """16뷰 앵커 마스크 + 독립 정렬을 한 배치로 계산한다."""
        torch = self.torch
        cos, ground_t = geom["cos"], geom["ground_t"]
        valid = (torch.isfinite(preds) & torch.isfinite(ground_t)
                 & (preds > 0) & (cos > 0.2)
                 & (ground_t > 2) & (ground_t < 25))
        ratio = ground_t * cos / preds
        step = 4 if self.fused_fast else 2
        sub_valid = valid[:, ::step, ::step]
        log_sub = torch.log(ratio[:, ::step, ::step])
        n_view = preds.shape[0]
        bins = torch.clamp(
            ((log_sub + 3.0) / 0.05).floor().long(), 0, 119)
        hist = torch.zeros((n_view, 120), device="cuda")
        hist.scatter_add_(
            1, bins.reshape(n_view, -1),
            sub_valid.reshape(n_view, -1).float())
        threshold = torch.clamp(0.3 * hist.max(dim=1).values,
                                min=5)
        first = torch.argmax(
            (hist >= threshold[:, None]).int(), dim=1)
        peak_lo = -3.0 + 0.05 * first.float()
        in_peak = (sub_valid & (log_sub >= peak_lo[:, None, None])
                   & (log_sub < (peak_lo + 0.2)[:, None, None]))
        center, _ = self._masked_median(torch, log_sub, in_peak)
        enough = sub_valid.reshape(n_view, -1).sum(dim=1) >= 4
        masks = (valid
                 & (ratio > torch.exp(center - 0.35)[:, None, None])
                 & (ratio < torch.exp(center + 0.35)[:, None, None])
                 & enough[:, None, None])
        # 독립 정렬: 표본 상한 간격 선택 후 정규방정식 배치 풀이.
        cap = 4000 if self.fused_fast else 20000
        sel, counts = self._stride_select(torch, masks, cap)
        ok = (sel & torch.isfinite(preds)
              & torch.isfinite(ground_t) & (preds > 0)
              & (cos > 0.2))
        med_gc, _ = self._masked_median(torch, ground_t * cos, ok)
        med_p, _ = self._masked_median(torch, preds, ok)
        a0 = med_gc / torch.clamp(med_p, min=1e-9)
        resid = torch.abs(a0[:, None, None] * preds / cos
                          - ground_t)
        med_r, _ = self._masked_median(torch, resid, ok)
        keep = ok & (resid < torch.clamp(
            3.0 * med_r, min=0.5)[:, None, None])
        x = torch.where(keep, preds / cos, torch.zeros_like(preds))
        y = torch.where(keep, 1.0 / cos, torch.zeros_like(preds))
        g = torch.where(keep, ground_t, torch.zeros_like(preds))
        sxx = (x * x).sum(dim=(1, 2))
        sxy = (x * y).sum(dim=(1, 2))
        syy = (y * y).sum(dim=(1, 2))
        sxg = (x * g).sum(dim=(1, 2))
        syg = (y * g).sum(dim=(1, 2))
        det = sxx * syy - sxy * sxy
        safe = (counts >= 10) & (det.abs() > 1e-12)
        det_safe = torch.where(safe, det, torch.ones_like(det))
        a = torch.where(safe, (sxg * syy - syg * sxy) / det_safe,
                        torch.ones_like(det))
        b = torch.where(safe, (sxx * syg - sxy * sxg) / det_safe,
                        torch.zeros_like(det))
        return masks, a, b

    def _joint_batched(self, preds, geom, masks, indep_a, indep_b):
        """카메라 4대 공동 정렬을 정규방정식 배치로 푼다.

        기존 설계행렬(지면 행 + 겹침 행) 최소제곱과 같은 식을
        행렬을 만들지 않고 ata/aty 누적만으로 계산한다. IRLS
        (반복 재가중 최소제곱) huber 가중도 표본별 잔차로
        같은 규칙을 적용한다.
        """
        torch = self.torch
        n_cam = len(CAMERAS)
        n_view = len(self.views)
        cos, ground_t = geom["cos"], geom["ground_t"]
        # 지면 항 표본 (뷰별 상한 간격 선택).
        gmask = (masks & torch.isfinite(ground_t)
                 & (ground_t > 2) & (ground_t < 25)
                 & (preds > 0) & (cos > 0.2))
        cap = 1500 if self.fused_fast else 6000
        gsel, _ = self._stride_select(torch, gmask, cap)
        u = torch.where(gsel, preds / (cos * ground_t),
                        torch.zeros_like(preds))
        v = torch.where(gsel, 1.0 / (cos * ground_t),
                        torch.zeros_like(preds))
        n_ground = gsel.reshape(n_cam, -1).sum(dim=1).float()
        # 겹침 항 표본 (카메라당 6쌍, 패딩 배치).
        pred_sub = preds[:, ::4, ::4].reshape(
            n_cam, n_view, -1)
        cos_sub = cos[:, ::4, ::4].reshape(n_cam, n_view, -1)
        depth_sub = ((indep_a[:, None, None] * preds[:, ::4, ::4]
                      + indep_b[:, None, None])
                     / torch.clamp(cos[:, ::4, ::4], min=0.05)
                     ).reshape(n_cam, n_view, -1)
        pairs_per_cam = len(geom["pair_ij"]) // n_cam
        idx_i = geom["pair_idx_i"].reshape(
            n_cam, pairs_per_cam, -1)
        idx_j = geom["pair_idx_j"].reshape(
            n_cam, pairs_per_cam, -1)
        pair_cos_i = geom["pair_cos_i"].reshape(
            n_cam, pairs_per_cam, -1)
        pair_cos_j = geom["pair_cos_j"].reshape(
            n_cam, pairs_per_cam, -1)
        pair_valid = geom["pair_valid"].reshape(
            n_cam, pairs_per_cam, -1)
        # 쌍별 뷰 인덱스 텐서 (카메라마다 같은 순서).
        ij = geom["pair_ij"][:pairs_per_cam]
        vi = torch.tensor([p[0] for p in ij], device="cuda")
        vj = torch.tensor([p[1] for p in ij], device="cuda")
        cam_idx = torch.arange(n_cam, device="cuda")[:, None, None]
        di = depth_sub[cam_idx, vi[None, :, None], idx_i]
        dj = depth_sub[cam_idx, vj[None, :, None], idx_j]
        pi = pred_sub[cam_idx, vi[None, :, None], idx_i]
        pj = pred_sub[cam_idx, vj[None, :, None], idx_j]
        ok = (pair_valid & (pi > 0) & (pj > 0)
              & (pair_cos_i > 0.5) & (pair_cos_j > 0.5)
              & torch.isfinite(di) & torch.isfinite(dj)
              & (di > 0.5) & (di < 40) & (dj > 0.5) & (dj < 40))
        ratio = di / dj
        ok = ok & (ratio >= 0.5) & (ratio <= 2.0)
        if self.fused_fast:
            flat_ok = ok.reshape(n_cam * pairs_per_cam, -1)
            sel, _ = self._stride_select(torch, flat_ok, 4000)
            ok = sel.reshape(ok.shape)
        d_ref = torch.sqrt(torch.clamp(di * dj, min=1e-9))
        w_pair = (pair_cos_i * pair_cos_j) ** 2
        n_ov = ok.reshape(n_cam, -1).sum(dim=1).float()
        w_sum = (torch.where(ok, w_pair,
                             torch.zeros_like(w_pair))
                 .sum(dim=(1, 2)))
        if PRIMARY_LAMBDA > 0:
            overlap_scale = torch.where(
                (n_ov > 0) & (w_sum > 0),
                torch.sqrt(PRIMARY_LAMBDA * n_ground
                           / torch.clamp(w_sum, min=1e-9)),
                torch.zeros_like(w_sum))
        else:
            overlap_scale = torch.zeros_like(w_sum)
        base_w_ov = (overlap_scale ** 2)[:, None, None] * w_pair
        # 겹침 행 계수 4개 (i뷰 a,b / j뷰 a,b).
        coeff = torch.stack([
            pi / (pair_cos_i * d_ref),
            1.0 / (pair_cos_i * d_ref),
            -pj / (pair_cos_j * d_ref),
            -1.0 / (pair_cos_j * d_ref),
        ], dim=-1)
        coeff = torch.where(ok[..., None], coeff,
                            torch.zeros_like(coeff))
        theta0 = torch.stack(
            [indep_a.reshape(n_cam, n_view),
             indep_b.reshape(n_cam, n_view)], dim=2
            ).reshape(n_cam, 2 * n_view)
        theta = theta0.clone()
        scale = torch.ones_like(theta0)
        scale[:, 0::2] = torch.clamp(theta0[:, 0::2].abs(),
                                     min=0.1)
        prior_weight = 50.0
        prior_diag = prior_weight / scale ** 2
        # 겹침 ata 산포 인덱스 (쌍마다 4x4 블록 위치).
        cols = torch.stack([2 * vi, 2 * vi + 1,
                            2 * vj, 2 * vj + 1], dim=1)
        block_flat = (cols[:, :, None] * (2 * n_view)
                      + cols[:, None, :]).reshape(-1)
        for _ in range(2 if self.fused_fast else 4):
            a_cur = theta[:, 0::2].reshape(-1)
            b_cur = theta[:, 1::2].reshape(-1)
            resid_g = (a_cur[:, None, None] * u
                       + b_cur[:, None, None] * v - 1.0)
            huber_g = torch.where(
                resid_g.abs() <= 0.2, torch.ones_like(resid_g),
                0.2 / torch.clamp(resid_g.abs(), min=1e-9))
            w_g = torch.where(gsel, huber_g,
                              torch.zeros_like(huber_g))
            ata = torch.zeros(
                (n_cam, 2 * n_view, 2 * n_view), device="cuda")
            aty = torch.zeros((n_cam, 2 * n_view), device="cuda")
            # 지면 블록 대각 (뷰별 2x2).
            guu = (w_g * u * u).sum(dim=(1, 2)).reshape(
                n_cam, n_view)
            guv = (w_g * u * v).sum(dim=(1, 2)).reshape(
                n_cam, n_view)
            gvv = (w_g * v * v).sum(dim=(1, 2)).reshape(
                n_cam, n_view)
            for view in range(n_view):
                ata[:, 2 * view, 2 * view] = guu[:, view]
                ata[:, 2 * view, 2 * view + 1] = guv[:, view]
                ata[:, 2 * view + 1, 2 * view] = guv[:, view]
                ata[:, 2 * view + 1, 2 * view + 1] = gvv[:, view]
            aty[:, 0::2] = (w_g * u).sum(dim=(1, 2)).reshape(
                n_cam, n_view)
            aty[:, 1::2] = (w_g * v).sum(dim=(1, 2)).reshape(
                n_cam, n_view)
            # 겹침 블록 (쌍별 4x4 외적 합).
            theta_pair = torch.stack([
                theta[:, 2 * vi], theta[:, 2 * vi + 1],
                theta[:, 2 * vj], theta[:, 2 * vj + 1],
            ], dim=-1)
            resid_ov = (coeff * theta_pair[:, :, None, :]
                        ).sum(dim=-1)
            huber_ov = torch.where(
                resid_ov.abs() <= 0.2, torch.ones_like(resid_ov),
                0.2 / torch.clamp(resid_ov.abs(), min=1e-9))
            w_ov = torch.where(ok, base_w_ov * huber_ov,
                               torch.zeros_like(huber_ov))
            outer = torch.einsum(
                "cpl,cp la,cp lb->cpab".replace(" ", ""),
                w_ov, coeff, coeff)
            ata_flat = ata.reshape(n_cam, -1)
            ata_flat.index_add_(
                1, block_flat,
                outer.reshape(n_cam, -1))
            ata = ata_flat.reshape(
                n_cam, 2 * n_view, 2 * n_view)
            diag = torch.arange(2 * n_view, device="cuda")
            ata[:, diag, diag] += prior_diag
            aty = aty + prior_weight * theta0 / scale ** 2
            theta = torch.linalg.solve(
                ata, aty[:, :, None])[:, :, 0]
        return theta

    def fused_depths_batched_tensors(self, frame_dir):
        """카메라 4대 깊이 합성을 한 배치로 수행해 GPU에 남긴다.

        반환: (합성 깊이 (4,H,W) float32, 색상 축소본
        (4,H,W,3) uint8, 카메라별 통계 list). 교차 보정·점구름
        구성 GPU 잔류 경로가 CPU 왕복 없이 이어받는다.
        """
        torch = self.torch
        import torch.nn.functional as F
        names = list(CAMERAS)
        # 색상 축소본 4장 배치.
        imgs, img_shape = [], None
        for name in names:
            x = self._img_gpu_cache.pop(
                (self.night_tone, frame_dir, name), None)
            if x is None:
                img = self._img_cache.pop((frame_dir, name), None)
                if img is None:
                    img = np.asarray(Image.open(os.path.join(
                        frame_dir, f"{name}.png")).convert("RGB"))
                if self.night_tone != "identity":
                    img = apply_tone(img, self.night_tone)
                x = torch.from_numpy(
                    np.ascontiguousarray(img)).cuda()
            img_shape = tuple(x.shape)
            imgs.append(x)
        batch_img = torch.stack(imgs).permute(0, 3, 1, 2).float()
        small = F.interpolate(
            batch_img, size=(TARGET_H, TARGET_W), mode="bilinear",
            align_corners=False, antialias=True)
        small_t = (small.permute(0, 2, 3, 1).round()
                   .clamp(0, 255).to(torch.uint8).contiguous())
        # 깊이 예측 16뷰 (preload에서 이미 추론됨).
        todo = [n for n in names
                if (self.night_tone, frame_dir, n)
                not in self._gpu_preds]
        if todo:
            self._batch_predict(frame_dir, todo)
        preds = torch.cat([
            self._gpu_preds.pop((self.night_tone, frame_dir, n))
            for n in names], dim=0)
        geom = self._batched_geometry(img_shape)
        masks, indep_a, indep_b = self._anchor_align_batched(
            preds, geom)
        theta = self._joint_batched(
            preds, geom, masks, indep_a, indep_b)
        # log 가중 합성: 16뷰를 카메라별 누적 버퍼에 한 번에.
        n_cam, n_view = len(names), len(self.views)
        a_all = theta[:, 0::2].reshape(-1)
        b_all = theta[:, 1::2].reshape(-1)
        depth = ((a_all[:, None, None] * preds
                  + b_all[:, None, None])
                 / torch.clamp(geom["cos"], min=0.05))
        valid = (depth > 0.1) & (depth < 60)
        acc_dtype = (torch.float32 if self.fused_fast
                     else torch.float64)
        weight = torch.where(
            valid.reshape(n_cam * n_view, -1),
            geom["fuse_weight"].to(acc_dtype),
            torch.zeros_like(geom["fuse_weight"],
                             dtype=acc_dtype))
        log_d = torch.where(
            valid, torch.log(torch.clamp(depth, min=1e-9)),
            torch.zeros_like(depth)).reshape(
                n_cam * n_view, -1).to(acc_dtype)
        cam_offset = (torch.arange(n_cam, device="cuda")
                      .repeat_interleave(n_view)
                      * (TARGET_H * TARGET_W))
        lin = (geom["fuse_lin"] + cam_offset[:, None]).reshape(-1)
        acc = torch.zeros(n_cam * TARGET_H * TARGET_W,
                          dtype=acc_dtype, device="cuda")
        wsum = torch.zeros_like(acc)
        acc.index_add_(0, lin, (weight * log_d).reshape(-1))
        wsum.index_add_(0, lin, weight.reshape(-1))
        fused_t = torch.full_like(acc, float("nan"))
        ok = wsum > 0
        fused_t[ok] = torch.exp(acc[ok] / wsum[ok])
        fused_t = fused_t.reshape(n_cam, TARGET_H, TARGET_W)
        anchor_frac = masks.float().mean(dim=(1, 2)).reshape(
            n_cam, n_view).mean(dim=1).tolist()
        coverage = torch.isfinite(fused_t).float().mean(
            dim=(1, 2)).tolist()
        stats = [{"anchor_frac_mean": float(anchor_frac[i]),
                  "coverage": float(coverage[i])}
                 for i in range(n_cam)]
        return fused_t, small_t, stats

    def fused_depths_batched(self, frame_dir):
        """카메라 4대 깊이 합성 배치 (기존 CPU 반환 형식).

        반환: {카메라: (깊이 지도, 통계)} — 기존 fused_depth와
        같은 형식이며 캐시에도 같은 키로 넣는다. GPU 잔류 경로는
        fused_depths_batched_tensors를 직접 쓴다.
        """
        names = list(CAMERAS)
        fused_t, small_t, stats_list = \
            self.fused_depths_batched_tensors(frame_dir)
        fused_np = fused_t.cpu().numpy()
        small_np = small_t.cpu().numpy()
        out = {}
        for i, name in enumerate(names):
            self._rgb_small_cache[(frame_dir, name)] = small_np[i]
            fused = fused_np[i]
            stats = dict(stats_list[i])
            depth_path = os.path.join(
                frame_dir, f"{name}_depth.png")
            if self.eval_gt and os.path.exists(depth_path):
                gt = decode_carla_depth(np.asarray(
                    Image.open(depth_path).convert("RGB")))
                valid_gt = (np.isfinite(gt) & (gt > 0.5)
                            & (gt < 25))
                stats["gt_all"] = eval_depth(fused, gt, valid_gt)
            key = (self.anchor_mode, self.night_tone,
                   frame_dir, name)
            self._cache[key] = (fused, stats)
            out[name] = (fused, stats)
        return out

    def _fused_depth_uncached(self, frame_dir, name):
        img = self._img_cache.pop((frame_dir, name), None)
        if img is None:
            img = np.asarray(Image.open(
                os.path.join(frame_dir, f"{name}.png")).convert("RGB"))
        if self.night_tone != "identity":
            img = apply_tone(img, self.night_tone)
        # 점구름 색상용 축소본을 캐시해 frame_points_mode의 재열람·
        # 재축소를 없앤다 (640x360, 깊이 합성 해상도와 동일).
        # reduce(2)는 약 4.6배 빠르지만 같은 7쌍 SSIM이
        # 0.5020->0.4982로 떨어져 미채택 (2026-12-20 실측).
        self._rgb_small_cache[(frame_dir, name)] = np.asarray(
            Image.fromarray(img).resize((640, 360), Image.BILINEAR))
        if self.anchor_mode == "sem":
            sem = np.asarray(Image.open(
                os.path.join(frame_dir, f"{name}_semantic.png")))
            sem = sem[:, :, 0] if sem.ndim == 3 else sem
            sem_full = np.asarray(Image.fromarray(sem).resize(
                (img.shape[1], img.shape[0]), Image.NEAREST))
        else:
            sem = None
            sem_full = None
        view_data, indep_params, views = [], [], []
        anchor_frac = []
        for view_index, view_name in enumerate(self.views):
            view = unfold_view(img, sem_full, name, *VIEWS[view_name],
                               out_w=self.unfold_w, out_h=self.unfold_h,
                               rig=self.rig,
                               fisheye_fov_deg=self.fisheye_fov_deg)
            pred = self._predict_view(frame_dir, name, view_index,
                                      view["image"])
            cos_axis = view.get("cos_axis")
            if cos_axis is None:
                cos_axis = np.cos(view["axis_angle"])
            if self.anchor_mode == "sem":
                mask = (np.isin(view["sem"], GROUND_TAGS)
                        & np.isfinite(view["ground_t"])
                        & (view["ground_t"] > 2)
                        & (view["ground_t"] < 25))
            else:
                mask = geometric_anchor_mask(
                    pred, cos_axis, view["ground_t"])
            anchor_frac.append(float(mask.mean()))
            m, aligned = align_depth_z(pred, cos_axis,
                                       view["ground_t"], mask,
                                       eval_metrics=False, aligned_step=4)
            indep_params.append((m["scale"], m["shift"]))
            view_data.append({
                "pred": pred, "cos_axis": cos_axis,
                "ground_t": view["ground_t"], "ground_mask": mask,
                "src_index": view["src_v"] * 640 + view["src_u"],
                "indep_depth_sub": aligned})
            views.append(view)
        params, diag = joint_align(view_data, indep_params,
                                   PRIMARY_LAMBDA)
        entries = [(view, aligned_depth(vd["pred"], vd["cos_axis"], p))
                   for view, vd, p in zip(views, view_data, params)]
        fused, _count = fuse_depths(entries, need_count=False)
        stats = {"anchor_frac_mean": float(np.mean(anchor_frac)),
                 "coverage": float(np.mean(np.isfinite(fused)))}
        depth_path = os.path.join(frame_dir, f"{name}_depth.png")
        if self.eval_gt and os.path.exists(depth_path):
            gt = decode_carla_depth(np.asarray(
                Image.open(depth_path).convert("RGB")))
            valid = np.isfinite(gt) & (gt > 0.5) & (gt < 25)
            stats["gt_all"] = eval_depth(fused, gt, valid)
        return fused, stats


_dirs32_cache = {}


def _dirs32(name, w, h, rig=None, fisheye_fov_deg=FOV_DEG):
    """광선 방향 float32 평탄본 캐시. 프레임마다 float64 방향
    배열을 astype 복사하던 비용을 없앤다."""
    rig = RIG if rig is None else rig
    key = (name, w, h, rig_key(rig), float(fisheye_fov_deg))
    if key not in _dirs32_cache:
        _t, _theta, dirs = ground_range(
            name, w, h, rig=rig, fov_deg=fisheye_fov_deg)
        _dirs32_cache[key] = dirs.astype(np.float32).reshape(-1, 3)
    return _dirs32_cache[key]


def preaggregate_points(torch, base_u, base_v, depth, col, radius,
                        cap, mode):
    """중심 픽셀·반경(±깊이 구간) 단위 점 사전 집계.

    반환 (base_u, base_v, depth, col, radius, 집계 후 점 수).
    mean/bin은 색 평균·깊이 최근접, near는 최근접 점의 색·깊이.
    기본 경로는 mean만 쓰며 near/bin은 실험 비교용이다.
    """
    if mode not in ("mean", "near", "bin"):
        raise ValueError(mode)
    lin = base_v * W + base_u
    key = lin * (cap + 1) + radius
    if mode == "bin":
        depth_bin = torch.clamp((depth / 0.75).long(), 0, 127)
        key = key * 128 + depth_bin
    uniq, inverse = torch.unique(key, return_inverse=True)
    n_out = len(uniq)
    if mode == "near":
        order_depth = torch.argsort(depth, stable=True)
        order_key = torch.argsort(key[order_depth], stable=True)
        order = order_depth[order_key]
        sorted_key = key[order]
        first = torch.ones(len(order), dtype=torch.bool,
                           device=key.device)
        first[1:] = sorted_key[1:] != sorted_key[:-1]
        sel = order[first]
        return (base_u[sel], base_v[sel], depth[sel], col[sel],
                radius[sel], n_out)
    counts = torch.zeros(n_out, device=key.device)
    counts.index_add_(0, inverse,
                      torch.ones(len(key), device=key.device))
    col_sum = torch.zeros((n_out, 3), device=key.device)
    col_sum.index_add_(0, inverse, col)
    depth_min = torch.full((n_out,), float("inf"), device=key.device)
    depth_min.scatter_reduce_(0, inverse, depth, reduce="amin",
                              include_self=True)
    # 대표 중심·반경은 그룹 첫 점에서 가져온다 (같은 그룹은 동일).
    first_idx = torch.full((n_out,), len(key), dtype=torch.long,
                           device=key.device)
    first_idx.scatter_reduce_(
        0, inverse,
        torch.arange(len(key), device=key.device),
        reduce="amin", include_self=True)
    return (base_u[first_idx], base_v[first_idx], depth_min,
            col_sum / counts[:, None], radius[first_idx], n_out)


def _splat_wtab(torch, cap, sigma_div, device):
    offs = torch.arange(-cap, cap + 1, dtype=torch.float32,
                        device=device)
    dist2 = offs[None, :] ** 2 + offs[:, None] ** 2
    rads = torch.arange(cap + 1, dtype=torch.float32, device=device)
    sigma = torch.clamp(rads / sigma_div, min=0.6)
    return torch.exp(-dist2[None]
                     / (2.0 * sigma[:, None, None] ** 2))


def _splat_base_loop(torch, base_u, base_v, depth, col, radius,
                     znear, cap, depth_tol, sigma_div, device):
    """기존 오프셋 순회 루프 (비교용 preagg_mean_cap4/both_cap6)."""
    wtab = _splat_wtab(torch, cap, sigma_div, device)
    prefix = {k: int((radius >= k).sum())
              for k in range(1, cap + 1)}
    acc = torch.zeros((H * W, 4), device=device)
    zbuf = torch.full((H * W,), float("inf"), device=device)
    for dv in range(-cap, cap + 1):
        for du in range(-cap, cap + 1):
            n = prefix[max(abs(du), abs(dv), 1)]
            if n == 0:
                continue
            uu, vv = base_u[:n] + du, base_v[:n] + dv
            ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            idx = torch.nonzero(ok).flatten()
            if len(idx) == 0:
                continue
            lin = vv[idx] * W + uu[idx]
            dep = depth[idx]
            keep = dep <= znear[lin] + depth_tol
            idx, lin, dep = idx[keep], lin[keep], dep[keep]
            if len(idx) == 0:
                continue
            w = wtab[radius[idx], dv + cap, du + cap]
            vals = torch.cat([col[idx] * w[:, None], w[:, None]],
                             dim=1)
            acc.index_add_(0, lin, vals)
            zbuf.scatter_reduce_(0, lin, dep, reduce="amin",
                                 include_self=True)
    return acc, zbuf


def _splat_expand_group(torch, base_u, base_v, depth, col, radius,
                        znear, cap, depth_tol, sigma_div, device):
    """반경 그룹별 점x오프셋 펼침. Triton 폴백 기본값이다.

    radius 내림차순 정렬을 전제한다(호출부에서 정렬한다).
    같은 7쌍 스플랫 12.8ms·SSIM/커버리지 base_loop와 동일.
    """
    wtab = _splat_wtab(torch, cap, sigma_div, device)
    counts = torch.bincount(radius, minlength=cap + 1).tolist()
    acc = torch.zeros((H * W, 4), device=device)
    zbuf = torch.full((H * W,), float("inf"), device=device)
    inf = float("inf")
    start = 0
    for rad in range(cap, 0, -1):
        n = int(counts[rad])
        if n == 0:
            continue
        s, e = start, start + n
        start = e
        offs = torch.arange(-rad, rad + 1, device=device)
        dv_g, du_g = torch.meshgrid(offs, offs, indexing="ij")
        du_f, dv_f = du_g.reshape(-1), dv_g.reshape(-1)
        k = len(du_f)
        uu = (base_u[s:e, None] + du_f[None, :]).reshape(-1)
        vv = (base_v[s:e, None] + dv_f[None, :]).reshape(-1)
        ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        lin = vv.clamp(0, H - 1) * W + uu.clamp(0, W - 1)
        dep = depth[s:e, None].expand(n, k).reshape(-1)
        keep = ok & (dep <= znear[lin] + depth_tol)
        w_off = wtab[rad, dv_f + cap, du_f + cap]
        w = w_off[None, :].expand(n, k).reshape(-1) * keep
        vals = torch.empty((n, k, 4), device=device)
        vals[:, :, :3] = col[s:e, None, :] * w.reshape(n, k, 1)
        vals[:, :, 3] = w.reshape(n, k)
        acc.index_add_(0, lin, vals.reshape(-1, 4))
        zbuf.scatter_reduce_(
            0, lin,
            torch.where(keep, dep, torch.full_like(dep, inf)),
            reduce="amin", include_self=True)
    return acc, zbuf


_triton_splat_kernel = None


def _get_triton_splat_kernel():
    """Triton 커널을 처음 쓸 때 한 번만 정의한다.

    Triton이 없으면 ImportError를 올려 호출부가 폴백한다.
    """
    global _triton_splat_kernel
    if _triton_splat_kernel is not None:
        return _triton_splat_kernel
    import triton
    import triton.language as tl

    @triton.jit
    def _kernel(bu_ptr, bv_ptr, dep_ptr, cr_ptr, cg_ptr, cb_ptr,
                rad_ptr, znear_ptr, acc_ptr, zbuf_ptr, n,
                depth_tol, sigma_div,
                CAP: tl.constexpr, W_: tl.constexpr,
                H_: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        bu = tl.load(bu_ptr + offs, mask=mask)
        bv = tl.load(bv_ptr + offs, mask=mask)
        dep = tl.load(dep_ptr + offs, mask=mask, other=1e9)
        rad = tl.load(rad_ptr + offs, mask=mask)
        cr = tl.load(cr_ptr + offs, mask=mask)
        cg = tl.load(cg_ptr + offs, mask=mask)
        cb = tl.load(cb_ptr + offs, mask=mask)
        sigma = tl.maximum(rad.to(tl.float32) / sigma_div, 0.6)
        inv = 1.0 / (2.0 * sigma * sigma)
        dep_bits = dep.to(tl.int32, bitcast=True)
        for dv in tl.static_range(-CAP, CAP + 1):
            for du in tl.static_range(-CAP, CAP + 1):
                rr = du if du >= 0 else -du
                rv = dv if dv >= 0 else -dv
                rr = rr if rr >= rv else rv
                rr = rr if rr >= 1 else 1
                uu = bu + du
                vv = bv + dv
                bounds = mask & (rad >= rr) & (uu >= 0) & (uu < W_) \
                    & (vv >= 0) & (vv < H_)
                lin = vv * W_ + uu
                lin_c = tl.maximum(tl.minimum(lin, W_ * H_ - 1), 0)
                zn = tl.load(znear_ptr + lin_c, mask=bounds,
                             other=float("inf"))
                keep = bounds & (dep <= zn + depth_tol)
                w = tl.exp(-(du * du + dv * dv) * inv)
                tl.atomic_add(acc_ptr + lin_c * 4 + 0, cr * w,
                              mask=keep)
                tl.atomic_add(acc_ptr + lin_c * 4 + 1, cg * w,
                              mask=keep)
                tl.atomic_add(acc_ptr + lin_c * 4 + 2, cb * w,
                              mask=keep)
                tl.atomic_add(acc_ptr + lin_c * 4 + 3, w, mask=keep)
                # 깊이는 양수라 float 비트 패턴 순서가 값 순서와
                # 같아 int32 atomic_min으로 최소 깊이를 구한다.
                tl.atomic_min(zbuf_ptr + lin_c, dep_bits, mask=keep)

    _triton_splat_kernel = _kernel
    return _kernel


def _splat_triton_fused(torch, base_u, base_v, depth, col, radius,
                        znear, cap, depth_tol, sigma_div, device,
                        block=128):
    kernel = _get_triton_splat_kernel()
    acc = torch.zeros((H * W, 4), device=device)
    zbuf_i = torch.full((H * W,), 0x7F800000, dtype=torch.int32,
                        device=device)
    n = int(len(depth))
    if n == 0:
        return acc, zbuf_i.view(torch.float32)
    grid = ((n + block - 1) // block,)
    kernel[grid](
        base_u.to(torch.int32).contiguous(),
        base_v.to(torch.int32).contiguous(),
        depth.contiguous(),
        col[:, 0].contiguous(), col[:, 1].contiguous(),
        col[:, 2].contiguous(),
        radius.to(torch.int32).contiguous(),
        znear.contiguous(), acc, zbuf_i, n,
        float(depth_tol), float(sigma_div),
        CAP=cap, W_=W, H_=H, BLOCK=block)
    return acc, zbuf_i.view(torch.float32)


def splat_kernel_status():
    """마지막 스플랫에서 요청/실제 사용 커널과 폴백 이유."""
    return dict(_splat_kernel_status)


def warmup_splat_kernel(device="cuda", cap=DEFAULT_SPLAT_CAP):
    """첫 실행 Triton 컴파일을 미리 흡수한다.

    작은 더미 점으로 기본 커널을 한 번 돌리고 동기화한다.
    Triton이 없으면 폴백 상태로 기록하고 예외 없이 반환한다.
    반환 dict는 geo_video summary 기록용이다.
    """
    import torch
    t0 = time.perf_counter()
    status = {"requested": DEFAULT_SPLAT_KERNEL, "used": None,
              "fallback_reason": None, "warmup_ms": None}
    if not torch.cuda.is_available():
        status["fallback_reason"] = "cuda 없음"
        status["warmup_ms"] = round(
            (time.perf_counter() - t0) * 1000, 1)
        return status
    n = 256
    base_u = torch.arange(n, device=device) % W
    base_v = (torch.arange(n, device=device) // W) % H
    depth = torch.full((n,), 5.0, device=device)
    col = torch.full((n, 3), 128.0, device=device)
    radius = torch.full((n,), cap, dtype=torch.long, device=device)
    znear = torch.full((H * W,), float("inf"), device=device)
    znear.scatter_reduce_(0, base_v * W + base_u, depth,
                          reduce="amin", include_self=True)
    try:
        _splat_triton_fused(torch, base_u, base_v, depth, col,
                            radius, znear, cap, 0.75, 1.5, device)
        torch.cuda.synchronize()
        status["used"] = "triton_fused"
    except Exception as exc:  # Triton 없음·컴파일 실패 등
        status["used"] = DEFAULT_SPLAT_FALLBACK
        status["fallback_reason"] = f"{type(exc).__name__}: {exc}"
    status["warmup_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    _splat_kernel_status.update(
        requested=status["requested"], used=status["used"],
        fallback_reason=status["fallback_reason"])
    return status


def splat_gpu_offset(points, colors,
                     radius_scale=DEFAULT_SPLAT_RADIUS_SCALE,
                     cap=DEFAULT_SPLAT_CAP,
                     preagg=DEFAULT_SPLAT_PREAGG,
                     kernel=DEFAULT_SPLAT_KERNEL,
                     depth_tol=DEFAULT_SPLAT_DEPTH_TOL, sigma_div=1.5,
                     device="cuda"):
    """GPU 투영 + 오프셋 순회 소프트 스플랫.

    기본은 scale30_tol15(2026-12-20 Lee 결정)다: 반경
    배율 3.0·깊이 허용오차 1.5m로 부드럽게 번지게 찍고,
    같은 중심
    픽셀·같은 반경 점의 색 평균+최근접 깊이로 사전 집계하고
    번짐 반경 상한을 4픽셀로 둔 뒤, Triton 커널 1개가
    오프셋 81회를 커널 안에서 순회한다. Triton이 없거나
    실행이 실패하면 expand_group으로 폴백한다(상태는
    splat_kernel_status()). kernel="base_loop" 명시 시 기존
    오프셋 루프, cap=6, preagg=None 명시 시 기존 both_cap6
    경로를 비교용으로 쓸 수 있다.
    가중치(가우시안, sigma=max(radius/1.5, 0.6))는 기존과
    같고, 깊이 허용오차는 중심 최근접 깊이 +1.5m가 기본이다.
    반환 (img uint8, hole bool, zbuf float32).
    """
    import torch
    if isinstance(points, torch.Tensor):
        pts = points.to(device=device, dtype=torch.float32)
        col_all = colors.to(device=device, dtype=torch.float32)
    else:
        pts = torch.as_tensor(
            np.ascontiguousarray(points, dtype=np.float32),
            device=device)
        col_all = torch.as_tensor(np.ascontiguousarray(colors),
                                  device=device).float()
    p, y = math.radians(GT_PITCH), math.radians(GT_YAW)
    f = torch.tensor([math.cos(p) * math.cos(y),
                      math.cos(p) * math.sin(y), math.sin(p)],
                     dtype=torch.float32, device=device)
    r = torch.tensor([-math.sin(y), math.cos(y), 0.0],
                     dtype=torch.float32, device=device)
    u = torch.cross(f, r, dim=0)
    d = pts - torch.tensor(GT_POS, dtype=torch.float32, device=device)
    depth = d @ f
    fx = (W / 2.0) / math.tan(math.radians(GT_FOV) / 2.0)
    u_px = W / 2.0 + fx * (d @ r) / depth
    v_px = H / 2.0 - fx * (d @ u) / depth
    valid = ((depth > 0.5) & (u_px >= -2) & (u_px <= W + 1)
             & (v_px >= -2) & (v_px <= H + 1))
    depth, col = depth[valid], col_all[valid]
    base_u = torch.round(u_px[valid]).long()
    base_v = torch.round(v_px[valid]).long()
    inb = (base_u >= 0) & (base_u < W) & (base_v >= 0) & (base_v < H)
    depth, col = depth[inb], col[inb]
    base_u, base_v = base_u[inb], base_v[inb]
    radius = torch.clamp(
        torch.round(14.0 / torch.clamp(depth, min=1.0) * radius_scale),
        1, cap).long()
    if preagg:
        base_u, base_v, depth, col, radius, _n_out = \
            preaggregate_points(torch, base_u, base_v, depth, col,
                                radius, cap, preagg)
    order = torch.argsort(-radius, stable=True)
    base_u, base_v = base_u[order], base_v[order]
    depth, col, radius = depth[order], col[order], radius[order]
    znear = torch.full((H * W,), float("inf"), device=device)
    znear.scatter_reduce_(0, base_v * W + base_u, depth,
                          reduce="amin", include_self=True)
    if kernel not in SPLAT_KERNEL_CHOICES:
        raise ValueError(kernel)
    _splat_kernel_status.update(requested=kernel, used=kernel,
                                fallback_reason=None)
    if kernel == "triton_fused":
        try:
            acc, zbuf = _splat_triton_fused(
                torch, base_u, base_v, depth, col, radius, znear,
                cap, depth_tol, sigma_div, device)
        except Exception as exc:  # Triton 없음·컴파일 실패 등
            _splat_kernel_status.update(
                used=DEFAULT_SPLAT_FALLBACK,
                fallback_reason=f"{type(exc).__name__}: {exc}")
            acc, zbuf = _splat_expand_group(
                torch, base_u, base_v, depth, col, radius, znear,
                cap, depth_tol, sigma_div, device)
    elif kernel == "expand_group":
        acc, zbuf = _splat_expand_group(
            torch, base_u, base_v, depth, col, radius, znear,
            cap, depth_tol, sigma_div, device)
    else:
        acc, zbuf = _splat_base_loop(
            torch, base_u, base_v, depth, col, radius, znear,
            cap, depth_tol, sigma_div, device)
    wsum = acc[:, 3]
    hole = wsum <= 0
    img = torch.zeros((H * W, 3), device=device)
    img[~hole] = acc[~hole, :3] / wsum[~hole, None]
    img = img.reshape(H, W, 3).clamp(0, 255).to(torch.uint8)
    return (img.cpu().numpy(), hole.reshape(H, W).cpu().numpy(),
            zbuf.reshape(H, W).cpu().numpy())


class EgoGpu:
    """추출 ego 고정 래스터를 GPU float32로 합성한다.

    draw_extracted와 같은 수식(슈퍼샘플 2배, 배경 깊이 가림,
    알파 합성, 평균 다운샘플, 커버리지 절반 이상 z버퍼 갱신)을
    쓰되 float64 전체 화면 numpy 반복 대신 GPU 텐서로 한다.
    """

    def __init__(self, width=W, height=H, supersample=2,
                 brightness=1.0, device="cuda"):
        import torch
        from geo_ego_extracted import _raster_cache, get_parts
        from geo_ego_extracted import draw_extracted
        self.ss = supersample
        self.device = device
        parts = get_parts()
        # 캐시 채우기 (첫 래스터 비용은 워밍업에서 제외)
        dummy = np.zeros((height, width, 3), dtype=np.uint8)
        dz = np.full((height, width), np.inf, dtype=np.float32)
        draw_extracted(parts, dummy, dz, supersample=supersample,
                       brightness=brightness)
        key = (id(parts), width * supersample, height * supersample,
               brightness)
        color, depth, alpha = _raster_cache[key]
        self.color = torch.as_tensor(
            np.ascontiguousarray(color, dtype=np.float32), device=device)
        self.depth = torch.as_tensor(
            np.ascontiguousarray(depth, dtype=np.float32), device=device)
        self.alpha = torch.as_tensor(
            np.ascontiguousarray(alpha, dtype=np.float32), device=device)

    def __call__(self, img, zbuf):
        import torch
        ss = self.ss
        height, width = img.shape[:2]
        bg = torch.as_tensor(np.ascontiguousarray(img), device=self.device)
        bg = bg.float().repeat_interleave(ss, 0).repeat_interleave(ss, 1)
        bg_depth = torch.as_tensor(
            np.ascontiguousarray(zbuf), device=self.device)
        bg_depth = bg_depth.repeat_interleave(ss, 0) \
            .repeat_interleave(ss, 1)
        visible = (self.depth < bg_depth) & (self.alpha > 0)
        a = torch.where(visible, self.alpha,
                        torch.zeros_like(self.alpha))[..., None]
        comp = self.color * a + bg * (1 - a)
        out = comp.reshape(height, ss, width, ss, 3).mean(dim=(1, 3))
        out = out.clamp(0, 255).to(torch.uint8).cpu().numpy()
        ego_depth = torch.where(
            visible & (self.alpha > 0.5), self.depth,
            torch.full_like(self.depth, float("inf")))
        ego_depth = ego_depth.reshape(height, ss, width, ss) \
            .amin(dim=(1, 3))
        cov = (visible & (self.alpha > 0.5)).float() \
            .reshape(height, ss, width, ss).mean(dim=(1, 3))
        zb = torch.as_tensor(np.ascontiguousarray(zbuf),
                             device=self.device).clone()
        upd = cov >= 0.5
        zb[upd] = torch.minimum(zb[upd], ego_depth[upd])
        return out, zb.cpu().numpy()

_ego_gpu_cache = {}


def _cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _to_numpy(points, colors):
    """GPU 텐서 점구름을 CPU 비교 경로용 numpy로 내린다."""
    try:
        import torch
    except ImportError:
        return points, colors
    if isinstance(points, torch.Tensor):
        points = points.detach().cpu().numpy()
    if isinstance(colors, torch.Tensor):
        colors = colors.detach().cpu().numpy()
    return points, colors


def draw_ego_gpu_or_default(img, zbuf, brightness=1.0):
    """추출 ego GPU 합성(both의 ego 부분)을 기본으로 쓴다.

    EGO_RENDERER가 procedural/box면 그 선택을 존중해 기존
    합성으로 간다. auto에서 추출 에셋/CUDA가 없으면 절차적
    폴백으로 내려간다. extracted 명시 시 실패를 숨기지 않는다.
    밝기별로 EgoGpu 래스터를 캐시하므로 야간 0.5배도 같은
    경로를 탄다.
    """
    if brightness <= 0:
        raise ValueError(f"ego brightness는 양수여야 한다: {brightness}")
    choice = (os.environ.get("EGO_RENDERER") or "auto").lower()
    if choice in ("procedural", "box") or not _cuda_available():
        return draw_ego_default(img, zbuf, brightness=brightness)
    key = (img.shape[1], img.shape[0], float(brightness))
    ego_gpu = _ego_gpu_cache.get(key)
    if ego_gpu is None:
        try:
            ego_gpu = EgoGpu(width=key[0], height=key[1],
                             brightness=brightness)
        except Exception:
            if choice == "extracted":
                raise
            return draw_ego_default(img, zbuf,
                                    brightness=brightness)
        _ego_gpu_cache[key] = ego_gpu
    out = ego_gpu(img, zbuf)
    try:
        import geo_ego
        geo_ego._ego_default_last_used = "extracted"
    except Exception:
        pass
    return out


def log_mean_depth(depths):
    """여러 깊이 지도의 log 평균 (numpy). 없는 값은 nan으로 둔다.

    유효 범위(0.3~80m) 밖 값은 평균에서 제외한다. GPU판
    log_mean_depth_gpu와 같은 규칙이다.
    """
    stack = []
    for d in depths:
        d = np.asarray(d, dtype=np.float32)
        stack.append(np.where(np.isfinite(d) & (d > 0.3)
                              & (d < 80.0), d, np.nan))
    arr = np.stack(stack)
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(np.log(arr), axis=0)
    return np.exp(mean).astype(np.float32)


def _log_reduce_depth_gpu(depths, mode):
    """log 평균/중앙값을 GPU로 계산한다."""
    import torch
    stack = []
    for d in depths:
        t = torch.as_tensor(np.ascontiguousarray(d), device="cuda")
        t = torch.where(torch.isfinite(t) & (t > 0.3) & (t < 80.0),
                        torch.log(t.clamp(min=0.3)),
                        torch.full_like(t, float("nan")))
        stack.append(t)
    arr = torch.stack(stack)
    if mode == "cross_mean":
        reduced = torch.nanmean(arr, dim=0)
    else:
        reduced = torch.nanmedian(arr, dim=0).values
    return torch.exp(reduced).cpu().numpy().astype(np.float32)


def log_mean_depth_gpu(depths):
    """log 평균을 GPU로 계산한다 (교차 깊이 cross_mean용)."""
    return _log_reduce_depth_gpu(depths, "cross_mean")


def log_median_depth_gpu(depths):
    """log 중앙값을 GPU로 계산한다 (cross_median 비교용)."""
    return _log_reduce_depth_gpu(depths, "cross_median")


def _project_torch(pts, cam, w=640, h=360, rig=None,
                   fisheye_fov_deg=FOV_DEG):
    """ego 좌표 점들을 cam 어안 픽셀로 투영한다 (GPU).

    반환 px, py (float), dist, theta.
    """
    import torch
    rig = RIG if rig is None else rig
    pos = torch.tensor(rig[cam]["pos"], dtype=torch.float32,
                       device="cuda")
    rel = pts - pos[None, :]
    dist = torch.linalg.norm(rel, dim=1)
    f, r, u = camera_axes(rig[cam]["pitch"], rig[cam]["yaw"])
    axes = torch.as_tensor(np.stack([f, r, u]).astype(np.float32),
                           device="cuda")
    local = (rel / dist[:, None].clamp(min=1e-9)) @ axes.T
    theta = torch.acos(local[:, 0].clamp(-1, 1))
    f_px = (h / 2.0) / math.radians(fisheye_fov_deg / 2.0)
    rho = f_px * theta
    sin_t = torch.sin(theta)
    scale = torch.where(sin_t > 1e-9, rho / sin_t.clamp(min=1e-9),
                        torch.zeros_like(rho))
    px = w / 2.0 + scale * local[:, 1]
    py = h / 2.0 - scale * local[:, 2]
    return px, py, dist, theta


def warp_neighbor_depth(src_depth, src_cam, dst_cam, rig=None,
                        fisheye_fov_deg=FOV_DEG):
    """인접 카메라 깊이 점을 dst 카메라 깊이 지도로 옮긴다.

    픽셀마다 가장 가까운 거리만 남긴다(z-버퍼). 없는 픽셀은
    nan이다.
    """
    import torch
    h, w = src_depth.shape
    depth = torch.as_tensor(np.ascontiguousarray(src_depth),
                            device="cuda")
    dirs = torch.as_tensor(
        _dirs32(src_cam, w, h, rig=rig,
                fisheye_fov_deg=fisheye_fov_deg), device="cuda")
    valid = torch.isfinite(depth) & (depth > 0.3) & (depth < 80.0)
    idx = torch.nonzero(valid.ravel()).ravel()
    if len(idx) == 0:
        return np.full((h, w), np.nan, dtype=np.float32)
    rig = RIG if rig is None else rig
    pos = torch.tensor(rig[src_cam]["pos"], dtype=torch.float32,
                       device="cuda")
    pts = pos[None, :] + dirs[idx] * depth.ravel()[idx, None]
    px, py, dist, _theta = _project_torch(
        pts, dst_cam, w=w, h=h, rig=rig,
        fisheye_fov_deg=fisheye_fov_deg)
    px = torch.round(px).long()
    py = torch.round(py).long()
    inside = ((px >= 0) & (px < w) & (py >= 0) & (py < h)
              & (dist > 0.3) & (dist < 80.0))
    buf = torch.full((h * w,), float("inf"), dtype=torch.float32,
                     device="cuda")
    lin = py[inside] * w + px[inside]
    buf.scatter_reduce_(0, lin, dist[inside], reduce="amin",
                        include_self=True)
    out = buf.reshape(h, w).cpu().numpy()
    out[~np.isfinite(out)] = np.nan
    return out.astype(np.float32)


def cross_correct_depths(depths, mode=DEFAULT_DEPTH_CORRECTION,
                         rig=None, fisheye_fov_deg=FOV_DEG):
    """카메라 4대 깊이를 겹침 영역 교차 깊이로 보정한다.

    depths: {카메라: 깊이 지도}. 각 카메라마다 자기 깊이와
    인접 2대 워핑 깊이의 log 평균(cross_mean, 기본) 또는 log
    중앙값(cross_median)을 낸다. 합칠 수 없는 픽셀은 자기
    깊이를 유지한다. 반환 (보정 깊이 dict, 보정 픽셀 비율).
    mode="none"이면 원본을 그대로 반환한다.
    """
    if mode not in DEPTH_CORRECTION_CHOICES:
        raise ValueError(mode)
    if mode == "none":
        return dict(depths), 0.0
    out, fracs = {}, []
    for cam in CAMERAS:
        depth = depths[cam]
        warps = [warp_neighbor_depth(
            depths[n], n, cam, rig=rig,
            fisheye_fov_deg=fisheye_fov_deg)
            for n in CROSS_NEIGHBORS[cam]]
        reduced = _log_reduce_depth_gpu([depth] + warps, mode)
        ok = np.isfinite(reduced) & np.isfinite(depth)
        out[cam] = np.where(ok, reduced, depth).astype(np.float32)
        fracs.append(float(ok.mean()))
    return out, float(np.mean(fracs))


_cross_geom_cache = {}


def _cross_geometry(h, w, rig=None, fisheye_fov_deg=FOV_DEG):
    """교차 보정·점구름 구성용 카메라 기하 GPU 텐서 (캐시)."""
    import torch
    rig = RIG if rig is None else rig
    key = (h, w, rig_key(rig), float(fisheye_fov_deg))
    if key in _cross_geom_cache:
        return _cross_geom_cache[key]
    dirs = torch.stack([
        torch.from_numpy(np.ascontiguousarray(
            _dirs32(name, w, h, rig=rig,
                    fisheye_fov_deg=fisheye_fov_deg))).cuda()
        for name in CAMERAS])
    pos = torch.tensor(
        [rig[name]["pos"] for name in CAMERAS],
        dtype=torch.float32, device="cuda")
    axes = torch.stack([
        torch.as_tensor(
            np.stack(camera_axes(rig[name]["pitch"],
                                 rig[name]["yaw"])).astype(
                                     np.float32), device="cuda")
        for name in CAMERAS])
    geom = {"dirs": dirs, "pos": pos, "axes": axes}
    _cross_geom_cache[key] = geom
    return geom


def cross_correct_depths_gpu(depth_t, mode=DEFAULT_DEPTH_CORRECTION,
                             rig=None,
                             fisheye_fov_deg=FOV_DEG):
    """카메라 4대 깊이 (4,H,W)를 GPU에 둔 채 교차 보정한다.

    인접 카메라 워핑 8개(목적지 4대 x 인접 2대)를 한 배치로
    투영·z-버퍼 처리하고, 자기 깊이와 합쳐 log 평균/중앙값을
    낸다. 수식은 cross_correct_depths와 같다. 반환 (보정 깊이
    텐서, 보정 픽셀 비율 0차원 텐서). 비율을 텐서로 두는 이유는
    .item() 동기화로 GPU 파이프라인을 끊지 않기 위해서다.
    """
    import torch
    if mode not in DEPTH_CORRECTION_CHOICES:
        raise ValueError(mode)
    if mode == "none":
        return depth_t, torch.zeros((), device=depth_t.device)
    n_cam, h, w = depth_t.shape
    geom = _cross_geometry(h, w, rig=rig,
                           fisheye_fov_deg=fisheye_fov_deg)
    cam_index = {name: i for i, name in enumerate(CAMERAS)}
    pairs = [(cam_index[src], cam_index[dst])
             for dst in CAMERAS for src in CROSS_NEIGHBORS[dst]]
    src_idx = torch.tensor([p[0] for p in pairs], device="cuda")
    dst_idx = torch.tensor([p[1] for p in pairs], device="cuda")
    src_depth = depth_t[src_idx].reshape(len(pairs), -1)
    pts = (geom["pos"][src_idx][:, None, :]
           + geom["dirs"][src_idx]
           * src_depth[:, :, None])
    rel = pts - geom["pos"][dst_idx][:, None, :]
    dist = torch.linalg.norm(rel, dim=2)
    local = torch.einsum(
        "pni,pji->pnj", rel / dist[:, :, None].clamp(min=1e-9),
        geom["axes"][dst_idx])
    theta = torch.acos(local[:, :, 0].clamp(-1, 1))
    f_px = (h / 2.0) / math.radians(fisheye_fov_deg / 2.0)
    rho = f_px * theta
    sin_t = torch.sin(theta)
    scale = torch.where(sin_t > 1e-9,
                        rho / sin_t.clamp(min=1e-9),
                        torch.zeros_like(rho))
    px = torch.round(w / 2.0 + scale * local[:, :, 1]).long()
    py = torch.round(h / 2.0 - scale * local[:, :, 2]).long()
    inside = ((px >= 0) & (px < w) & (py >= 0) & (py < h)
              & torch.isfinite(src_depth)
              & (src_depth > 0.3) & (src_depth < 80.0)
              & (dist > 0.3) & (dist < 80.0))
    buf = torch.full((len(pairs) * h * w,), float("inf"),
                     dtype=torch.float32, device="cuda")
    pair_offset = (torch.arange(len(pairs), device="cuda")
                   * (h * w))[:, None]
    lin = (pair_offset + py * w + px)[inside]
    buf.scatter_reduce_(0, lin, dist[inside], reduce="amin",
                        include_self=True)
    warps = buf.reshape(n_cam, 2, h, w)
    cand = torch.cat([depth_t[:, None], warps], dim=1)
    valid = (torch.isfinite(cand) & (cand > 0.3)
             & (cand < 80.0))
    log_cand = torch.where(
        valid, torch.log(cand.clamp(min=0.3)),
        torch.full_like(cand, float("nan")))
    if mode == "cross_mean":
        reduced = torch.nanmean(log_cand, dim=1)
    else:
        reduced = torch.nanmedian(log_cand, dim=1).values
    reduced = torch.exp(reduced)
    ok = torch.isfinite(reduced) & torch.isfinite(depth_t)
    out = torch.where(ok, reduced, depth_t)
    return out, ok.float().mean()


def points_from_depths_gpu(depth_t, rgb_t, rig=None,
                           fisheye_fov_deg=FOV_DEG):
    """보정 깊이 (4,H,W)+색상 (4,H,W,3)에서 점구름을 GPU로 만든다.

    유효 범위와 ego 상자 제외 규칙, 점 순서는 frame_points_mode의
    CPU 구성과 같다(카메라 순서, 픽셀 평탄 순서).
    """
    import torch
    n_cam, h, w = depth_t.shape
    geom = _cross_geometry(h, w, rig=rig,
                           fisheye_fov_deg=fisheye_fov_deg)
    pts = (geom["pos"][:, None, :]
           + geom["dirs"] * depth_t.reshape(n_cam, -1, 1))
    valid = (torch.isfinite(depth_t) & (depth_t > 0.3)
             & (depth_t < 80.0)).reshape(n_cam, -1)
    ego_keep = ~((pts[:, :, 0].abs() < EGO_HALF[0] + 0.25)
                 & (pts[:, :, 1].abs() < EGO_HALF[1] + 0.25)
                 & (pts[:, :, 2] < EGO_HALF[2]))
    keep = (valid & ego_keep).reshape(-1)
    return (pts.reshape(-1, 3)[keep],
            rgb_t.reshape(-1, 3)[keep])


def frame_points_mode_gpu(da3, frame_dir):
    """한 프레임 점구름을 GPU 잔류 경로로 만든다.

    정렬·합성 배치 텐서 -> 교차 보정 -> 점구름 구성을 모두
    GPU에서 수행해 PointCacheGpu가 바로 캐시할 텐서를 반환한다.
    반환 (점 (N,3) float32, 색상 (N,3) uint8, 통계 dict).
    """
    import torch
    if hasattr(da3, "preload_frame"):
        da3.preload_frame(frame_dir)
    depth_t, rgb_t, stats_list = \
        da3.fused_depths_batched_tensors(frame_dir)
    mode = getattr(da3, "depth_correction",
                   DEFAULT_DEPTH_CORRECTION)
    if mode != "none":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        depth_t, frac = cross_correct_depths_gpu(
            depth_t, mode, rig=getattr(da3, "rig", None),
            fisheye_fov_deg=getattr(da3, "fisheye_fov_deg",
                                    FOV_DEG))
        end.record()
        if hasattr(da3, "_depth_correction_events"):
            da3._depth_correction_events.append((start, end))
            da3._depth_correction_frac.append(frac)
    pts, cols = points_from_depths_gpu(
        depth_t, rgb_t, rig=getattr(da3, "rig", None),
        fisheye_fov_deg=getattr(da3, "fisheye_fov_deg", FOV_DEG))
    stats = {name: stats_list[i]
             for i, name in enumerate(CAMERAS)}
    return pts, cols, stats


def frame_points_mode(da3, frame_dir, dynamic_mode, is_past,
                      depth_correction=None):
    """dynamic_mode: 'sem' | 'geo' | 'none'. geo/none은 과거 점
    필터를 호출자가 적용하므로 여기서는 제외하지 않는다.

    깊이는 점구름으로 만들기 전에 겹침 영역 교차 깊이로
    보정한다(기본 cross_mean, 2026-12-21 Lee 결정).
    depth_correction을 명시하면 그 값을, 아니면
    da3.depth_correction(Da3DepthMode 기본 cross_mean)을 쓴다.
    CUDA가 없으면 원본 깊이로 폴백하고 사유를 da3에 기록한다.
    """
    all_pts, all_cols, stats = [], [], {}
    if hasattr(da3, "preload_frame"):
        da3.preload_frame(frame_dir)
    raw_depths = {}
    if (getattr(da3, "fused_batched", False)
            and getattr(da3, "fused", None) == "gpu"
            and getattr(da3, "anchor_mode", None) == "geo"):
        # 정렬·합성 배치화 (2026-12-21): 카메라 4대·뷰 16개를
        # 한 배치로 합성한다. 캐시에 이미 있는 카메라는 재사용.
        missing = [n for n in CAMERAS
                   if (da3.anchor_mode, da3.night_tone,
                       frame_dir, n) not in da3._cache]
        if missing:
            da3.fused_depths_batched(frame_dir)
        for name in CAMERAS:
            raw_depths[name], stats[name] = da3.fused_depth(
                frame_dir, name)
    else:
        for name in CAMERAS:
            raw_depths[name], stats[name] = da3.fused_depth(
                frame_dir, name)
    mode = (depth_correction if depth_correction is not None
            else getattr(da3, "depth_correction",
                         DEFAULT_DEPTH_CORRECTION))
    if mode not in DEPTH_CORRECTION_CHOICES:
        raise ValueError(mode)
    depths = raw_depths
    if mode != "none":
        if _cuda_available():
            t0 = time.perf_counter()
            depths, frac = cross_correct_depths(
                raw_depths, mode,
                rig=getattr(da3, "rig", None),
                fisheye_fov_deg=getattr(
                    da3, "fisheye_fov_deg", FOV_DEG))
            ms = (time.perf_counter() - t0) * 1000
            if hasattr(da3, "_depth_correction_ms"):
                da3._depth_correction_ms.append(ms)
                da3._depth_correction_frac.append(frac)
        elif hasattr(da3, "_depth_correction_fallback"):
            da3._depth_correction_fallback = "CUDA 없음"
    for name in CAMERAS:
        depth = depths[name]
        h, w = depth.shape
        rgb_small = getattr(da3, "_rgb_small_cache", {}).get(
            (frame_dir, name))
        if rgb_small is None or rgb_small.shape[:2] != (h, w):
            rgb = Image.open(os.path.join(frame_dir, f"{name}.png")) \
                .convert("RGB")
            rgb_small = np.asarray(rgb.resize((w, h), Image.BILINEAR))
        valid = np.isfinite(depth) & (depth > 0.3) & (depth < 80.0)
        if is_past and dynamic_mode == "sem":
            sem = np.asarray(Image.open(
                os.path.join(frame_dir, f"{name}_semantic.png")))
            sem = sem[:, :, 0] if sem.ndim == 3 else sem
            valid &= ~np.isin(sem, DYNAMIC_TAGS)
        # 유효 픽셀만 점으로 만든다 (전체 이미지 점 배열 생성 생략).
        # 결과 점·색상은 기존 방식과 비트 단위 동일하다.
        idx = np.flatnonzero(valid.ravel())
        rig = getattr(da3, "rig", RIG)
        pts = (np.array(rig[name]["pos"], dtype=np.float32)[None, :]
               + _dirs32(name, w, h, rig=rig,
                         fisheye_fov_deg=getattr(
                             da3, "fisheye_fov_deg", FOV_DEG))[idx]
               * depth.ravel()[idx, None].astype(np.float32))
        keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + 0.25)
                 & (np.abs(pts[:, 1]) < EGO_HALF[1] + 0.25)
                 & (pts[:, 2] < EGO_HALF[2]))
        all_pts.append(pts[keep])
        all_cols.append(rgb_small.reshape(-1, 3)[idx[keep]])
    return np.concatenate(all_pts), np.concatenate(all_cols), stats


VARIANTS = {
    "sem": ("sem", "sem"),
    "geo_anchor": ("geo", "sem"),
    "geo_dynamic": ("sem", "geo"),
    "geo_both": ("geo", "geo"),
    "geo_anchor_nodyn": ("geo", "none"),
}


def collect_variant(data_root, run, index, da3_by_anchor, variant,
                    temporal_offsets=None,
                    load_gt=True):
    anchor_mode, dynamic_mode = VARIANTS[variant]
    da3 = da3_by_anchor[anchor_mode]
    if temporal_offsets is None:
        temporal_offsets = temporal_offsets_for(
            getattr(da3, "night", False))
    run_dir = os.path.join(data_root, run)
    cur_dir = os.path.join(run_dir, f"frame_{index:06d}")
    cur_meta = load_meta(cur_dir)
    cur_pts, cur_cols, stats = frame_points_mode(
        da3, cur_dir, dynamic_mode, is_past=False)
    pts_list, col_list, used = [cur_pts], [cur_cols], [index]
    dyn_ref = (prepare_dynamic_reference(cur_pts)
               if dynamic_mode == "geo" else None)
    past_kept = past_total = 0
    for off in temporal_offsets[1:]:
        idx = index + off
        if idx < 0:
            continue
        frame_dir = os.path.join(run_dir, f"frame_{idx:06d}")
        if not os.path.isdir(frame_dir):
            continue
        pts, cols, _ = frame_points_mode(
            da3, frame_dir, dynamic_mode, is_past=True)
        pts = transform_points(pts, load_meta(frame_dir), cur_meta)
        keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + 0.25)
                 & (np.abs(pts[:, 1]) < EGO_HALF[1] + 0.25)
                 & (pts[:, 2] < EGO_HALF[2]))
        past_total += int(keep.sum())
        if dynamic_mode == "geo":
            # ego 제외와 동적 제외를 합쳐 인덱싱은 한 번만 한다.
            sub = np.flatnonzero(keep)
            dyn = geometric_dynamic_keep(
                pts, reference=dyn_ref, indices=sub)
            final = sub[dyn]
            pts, cols = pts[final], cols[final]
        else:
            pts, cols = pts[keep], cols[keep]
        past_kept += len(pts)
        pts_list.append(pts)
        col_list.append(cols)
        used.append(idx)
    # GT 로딩은 평가용이다. 실차 경로에는 정답이 없으므로
    # load_gt=False로 끄면 구성 시간에서 제외된다 (약 0.08초).
    gt_img = (np.asarray(Image.open(os.path.join(cur_dir, "gt.png"))
                         .convert("RGB").resize((W, H), Image.LANCZOS))
              if load_gt else None)
    return (np.concatenate(pts_list), np.concatenate(col_list),
            gt_img, used,
            {"past_kept_frac": past_kept / max(past_total, 1),
             "anchor_frac_mean": float(np.mean(
                 [s["anchor_frac_mean"] for s in stats.values()])),
             "depth_abs_rel": float(np.mean(
                 [s["gt_all"]["abs_rel"] for s in stats.values()
                  if s.get("gt_all")] or [np.nan]))})


class PointCache:
    """프레임별 점구름(자기 ego 좌표계) 캐시.

    영상에서는 각 프레임이 현재 1회+과거 4회로 재사용되므로,
    깊이에서 점구름을 만드는 비용을 한 번만 낸다. 자세 변환과
    동적 제외는 키프레임마다 다시 한다(현재 자세 기준이라서).
    """

    def __init__(self, da3, prune_window=True):
        self.da3 = da3
        self.prune_window = prune_window
        self.cache = {}
        self.timers = {"frame_points_s": 0.0, "transform_dyn_s": 0.0,
                       "concat_s": 0.0}
        self.misses = 0
        self.evicted = 0
        self.max_entries = 0

    def _cached_dirs(self):
        dirs = set(self.cache)
        dirs.update(getattr(self, "gpu_cache", {}))
        return dirs

    def _note_entries(self):
        self.max_entries = max(self.max_entries,
                               len(self._cached_dirs()))

    @staticmethod
    def _frame_index(frame_dir):
        name = os.path.basename(os.path.normpath(frame_dir))
        if not name.startswith("frame_"):
            return None
        try:
            return int(name[6:])
        except ValueError:
            return None

    def _evict(self, frame_dir):
        removed = False
        if frame_dir in self.cache:
            del self.cache[frame_dir]
            removed = True
        gpu_cache = getattr(self, "gpu_cache", None)
        if gpu_cache is not None and frame_dir in gpu_cache:
            del gpu_cache[frame_dir]
            removed = True
        if removed:
            self.evicted += 1
            evict = getattr(self.da3, "evict_frame", None)
            if evict is not None:
                evict(frame_dir)
        return removed

    def prune_to_window(self, data_root, run, index,
                        offsets=DEFAULT_TEMPORAL_OFFSETS):
        """누적 구간 밖 점구름을 폐기해 캐시 수명을 제한한다.

        주간 short 기본 오프셋(0/-2/-4/-6/-8)에서는 캐시가
        최대 5프레임, 야간 long08(0/-2/.../-16)에서는 최대
        9프레임이다. 다른 run의 프레임도 함께 버린다.
        폐기한 프레임 수를 반환한다.
        """
        run_dir = os.path.join(data_root, run)
        lo = index + min(offsets)
        hi = index + max(offsets)
        removed = 0
        for frame_dir in list(self._cached_dirs()):
            idx = self._frame_index(frame_dir)
            if (os.path.dirname(os.path.normpath(frame_dir)) != run_dir
                    or idx is None or idx < lo or idx > hi):
                removed += int(self._evict(frame_dir))
        return removed

    def clear(self):
        """구간 종료 시 캐시를 전부 비운다. 폐기 수를 반환한다."""
        removed = 0
        for frame_dir in list(self._cached_dirs()):
            removed += int(self._evict(frame_dir))
        return removed

    def cache_bytes(self):
        total = sum(p.nbytes + c.nbytes
                    for p, c in self.cache.values())
        for pts, cols in getattr(self, "gpu_cache", {}).values():
            total += (pts.numel() * pts.element_size()
                      + cols.numel() * cols.element_size())
        return int(total)

    def stats(self):
        return {"entries": len(self._cached_dirs()),
                "max_entries": self.max_entries,
                "misses": self.misses,
                "evicted": self.evicted,
                "cache_bytes": self.cache_bytes(),
                "prune_window": self.prune_window}

    def frame_points(self, frame_dir):
        if frame_dir not in self.cache:
            t0 = time.perf_counter()
            pts, cols, _ = frame_points_mode(
                self.da3, frame_dir, "geo", is_past=False)
            self.timers["frame_points_s"] += time.perf_counter() - t0
            self.cache[frame_dir] = (pts, cols)
            self.misses += 1
            self._note_entries()
        return self.cache[frame_dir]

    def collect(self, data_root, run, index, offsets=None):
        if offsets is None:
            offsets = temporal_offsets_for(
                getattr(self.da3, "night", False))
        if self.prune_window:
            self.prune_to_window(data_root, run, index, offsets)
        run_dir = os.path.join(data_root, run)
        cur_dir = os.path.join(run_dir, f"frame_{index:06d}")
        cur_meta = load_meta(cur_dir)
        cur_pts, cur_cols = self.frame_points(cur_dir)
        pts_list, col_list = [cur_pts], [cur_cols]
        dyn_ref = prepare_dynamic_reference(cur_pts)
        for off in offsets[1:]:
            idx = index + off
            if idx < 0:
                continue
            frame_dir = os.path.join(run_dir, f"frame_{idx:06d}")
            if not os.path.isdir(frame_dir):
                continue
            pts, cols = self.frame_points(frame_dir)
            t0 = time.perf_counter()
            pts = transform_points(pts, load_meta(frame_dir), cur_meta)
            keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + 0.25)
                     & (np.abs(pts[:, 1]) < EGO_HALF[1] + 0.25)
                     & (pts[:, 2] < EGO_HALF[2]))
            sub = np.flatnonzero(keep)
            dyn = geometric_dynamic_keep(pts, reference=dyn_ref,
                                         indices=sub)
            final = sub[dyn]
            pts_list.append(pts[final])
            col_list.append(cols[final])
            self.timers["transform_dyn_s"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        out = (np.concatenate(pts_list), np.concatenate(col_list))
        self.timers["concat_s"] += time.perf_counter() - t0
        return out


class PointCacheGpu(PointCache):
    """점구름 캐시를 GPU 텐서로 두고 구성까지 GPU에서 한다.

    자세 변환·ego 상자 제외·동적 제외(현재 복셀 격자 27 이웃
    팽창 조회)를 GPU 텐서 연산으로 수행하고, 결과를 GPU에 둔
    채 splat_gpu_offset에 바로 넘긴다. 판정 수식은 CPU 구성과
    동일하다.
    """

    def __init__(self, da3, device="cuda", prune_window=True):
        super().__init__(da3, prune_window=prune_window)
        self.device = device
        self.gpu_cache = {}

    def frame_points_gpu(self, frame_dir):
        import torch
        if frame_dir not in self.gpu_cache:
            da3 = self.da3
            use_gpu_resident = (
                getattr(da3, "cross_gpu", False)
                and getattr(da3, "fused_batched", False)
                and getattr(da3, "fused", None) == "gpu"
                and getattr(da3, "anchor_mode", None) == "geo"
                and not getattr(da3, "eval_gt", False)
                and _cuda_available())
            if use_gpu_resident:
                # 교차 보정·점구름 구성 GPU 잔류 (2026-12-21
                # Lee 결정): CPU 왕복 없이 텐서를 바로 캐시한다.
                t0 = time.perf_counter()
                pts, cols, _ = frame_points_mode_gpu(da3, frame_dir)
                self.timers["frame_points_s"] += \
                    time.perf_counter() - t0
                self.misses += 1
                self.gpu_cache[frame_dir] = (pts, cols)
                self._note_entries()
                return self.gpu_cache[frame_dir]
            pts, cols = self.frame_points(frame_dir)
            self.gpu_cache[frame_dir] = (
                torch.as_tensor(np.ascontiguousarray(pts),
                                device=self.device),
                torch.as_tensor(np.ascontiguousarray(cols),
                                device=self.device))
            # GPU 복사본만 남긴다. CPU/GPU 중복 보관을 없애
            # 캐시 상한이 프레임 수 x 점구름 1벌로 읽힌다.
            self.cache.pop(frame_dir, None)
            self._note_entries()
        return self.gpu_cache[frame_dir]

    def _dilated_grid(self, cur_pts):
        import torch
        import torch.nn.functional as F
        cell = torch.clamp(
            torch.floor(cur_pts / VOXEL).long() + 256, 0, 511)
        lo = torch.clamp(cell.amin(dim=0) - 1, 0, 511)
        hi = torch.clamp(cell.amax(dim=0) + 1, 0, 511)
        dims = (hi - lo + 1).tolist()
        grid = torch.zeros(dims, dtype=torch.bool, device=self.device)
        q = cell - lo
        grid[q[:, 0], q[:, 1], q[:, 2]] = True
        dilated = F.max_pool3d(
            grid.float()[None, None], kernel_size=3, stride=1,
            padding=1)[0, 0] > 0
        return dilated, lo, hi

    def collect_gpu(self, data_root, run, index, offsets=None):
        import torch
        if offsets is None:
            offsets = temporal_offsets_for(
                getattr(self.da3, "night", False))
        if self.prune_window:
            self.prune_to_window(data_root, run, index, offsets)
        run_dir = os.path.join(data_root, run)
        cur_dir = os.path.join(run_dir, f"frame_{index:06d}")
        cur_meta = load_meta(cur_dir)
        cur_pts, cur_cols = self.frame_points_gpu(cur_dir)
        pts_list, col_list = [cur_pts], [cur_cols]
        t0 = time.perf_counter()
        dilated, lo, hi = self._dilated_grid(cur_pts)
        _r_to, t_to = ego_matrix(cur_meta)
        for off in offsets[1:]:
            idx = index + off
            if idx < 0:
                continue
            frame_dir = os.path.join(run_dir, f"frame_{idx:06d}")
            if not os.path.isdir(frame_dir):
                continue
            pts, cols = self.frame_points_gpu(frame_dir)
            r_from, t_from = ego_matrix(load_meta(frame_dir))
            r_to, _ = ego_matrix(cur_meta)
            matrix = torch.as_tensor(
                (r_from.T @ r_to).astype(np.float32),
                device=self.device)
            offset = torch.as_tensor(
                ((t_from - t_to) @ r_to).astype(np.float32),
                device=self.device)
            pts = pts @ matrix + offset
            ego_keep = ~((pts[:, 0].abs() < EGO_HALF[0] + 0.25)
                         & (pts[:, 1].abs() < EGO_HALF[1] + 0.25)
                         & (pts[:, 2] < EGO_HALF[2]))
            cell = torch.clamp(
                torch.floor(pts / VOXEL).long() + 256, 0, 511)
            inside = ((cell >= lo) & (cell <= hi)).all(dim=1)
            hit = torch.zeros(len(pts), dtype=torch.bool,
                              device=self.device)
            q = cell[inside] - lo
            hit[inside] = dilated[q[:, 0], q[:, 1], q[:, 2]]
            keep = ego_keep & ((pts[:, 2] < GROUND_Z_MAX) | hit)
            pts_list.append(pts[keep])
            col_list.append(cols[keep])
        torch.cuda.synchronize()
        self.timers["transform_dyn_s"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        out = (torch.cat(pts_list), torch.cat(col_list))
        torch.cuda.synchronize()
        self.timers["concat_s"] += time.perf_counter() - t0
        return out


def render(points, colors, modes=("soft_r2", "soft_r3", "median5"),
           hole_fill=DEFAULT_HOLE_FILL, return_zbuf=False,
           ego_brightness=1.0, render_mode=DEFAULT_RENDER_MODE,
           splat_mode=DEFAULT_SPLAT_MODE, ego=True):
    # ego=False: 자차 분리 합성(2026-12-22 Lee 지시) — 주변 장면만
    # 그리고, 자차는 평활 이후 geo_ego_separated로 불투명 합성한다.
    """최종 렌더. 기본은 both(2026-12-20 Lee 결정)다.

    both = 스플랫 GPU 투영+오프셋 순회 누적(splat_gpu_offset)
    + 추출 ego GPU float32 합성(EgoGpu). ego는 로컬 추출
    Model3 v2를 쓰고, 에셋이 없으면 ego 합성만 절차적 메시
    폴백으로 내려간다. EGO_RENDERER로 강제 가능.
    render_mode="base"(기존 스플랫+CPU ego 합성),
    "ego_gpu", "splat_gpu"는 비교용으로 명시할 수 있다.
    스플랫 기본은 scale30_tol15(2026-12-20 Lee 결정, 반경
    배율 3.0·허용오차 1.5m·Triton 커널, 없으면
    expand_group 폴백)이고 splat_mode="triton_fused"(기존
    2.0/0.75m) 또는 "preagg_mean_cap4"
    (기존 오프셋 루프) 또는 "both_cap6" 명시 시 비교할 수 있다.
    soft_r3 비교 모드는 기존 cap6·사전 집계 없음으로 유지한다.
    CUDA가 없으면 both여도 기존 CPU 렌더로 간다.
    구멍 채움 기본값은 harmonic_fast(2026-12-20 Lee 결정)이고,
    hole_fill="nearest"로 기존 방식을 비교용으로 쓸 수 있다.
    주의: 2026-12-19 시맨틱 제거 실험 수치는 박스 ego 기준이라,
    이 함수 재실행 수치는 그때와 직접 비교하면 안 된다."""
    if render_mode not in RENDER_MODE_CHOICES:
        raise ValueError(render_mode)
    if splat_mode not in SPLAT_MODE_CHOICES:
        raise ValueError(splat_mode)
    (splat_cap, splat_preagg, splat_kernel, splat_radius_scale,
     splat_depth_tol) = _SPLAT_MODE_PARAMS[splat_mode]
    use_splat_gpu = (render_mode in ("both", "splat_gpu")
                     and _cuda_available())
    use_ego_gpu = render_mode in ("both", "ego_gpu")
    cpu_points, cpu_colors = (points, colors) if use_splat_gpu \
        else _to_numpy(points, colors)
    out = {}
    for name, scale in (("soft_r2", 2.0), ("soft_r3", 3.0)):
        if name not in modes:
            continue
        if use_splat_gpu:
            if name == "soft_r2":
                # soft_r2 이름은 기존 모드 이름이고, 실제 반경
                # 배율·허용오차는 splat_mode가 정한다
                # (기본 scale30_tol15: 3.0/1.5m).
                img, hole, zbuf = splat_gpu_offset(
                    points, colors, splat_radius_scale,
                    cap=splat_cap, preagg=splat_preagg,
                    kernel=splat_kernel, depth_tol=splat_depth_tol)
            else:
                img, hole, zbuf = splat_gpu_offset(
                    points, colors, scale, cap=6, preagg=None,
                    kernel="base_loop")
        else:
            img, hole, zbuf = splat_soft(cpu_points, cpu_colors, scale)
        if ego and use_ego_gpu:
            img, zbuf = draw_ego_gpu_or_default(
                img, zbuf, brightness=ego_brightness)
        elif ego:
            img, zbuf = draw_ego_default(img, zbuf,
                                         brightness=ego_brightness)
        hole = ~np.isfinite(zbuf)
        filled = fill_holes(img, hole, hole_fill)
        out[name] = ((filled, float((~hole).mean()), zbuf)
                     if return_zbuf
                     else (filled, float((~hole).mean())))
    if "median5" in modes:
        cpu_points, cpu_colors = _to_numpy(points, colors)
        img, hole, zbuf = splat(cpu_points, cpu_colors)
        if ego and use_ego_gpu:
            img, zbuf = draw_ego_gpu_or_default(
                img, zbuf, brightness=ego_brightness)
        elif ego:
            img, zbuf = draw_ego_default(img, zbuf,
                                         brightness=ego_brightness)
        hole = ~np.isfinite(zbuf)
        filled = fill_holes(img, hole, hole_fill)
        med = median_filter(filled, 5)
        out["median5"] = ((med, float((~hole).mean()), zbuf)
                          if return_zbuf
                          else (med, float((~hole).mean())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    # 모델은 1개만 올리고 anchor_mode만 바꿔 쓴다.
    da3 = Da3DepthMode(args.model, "sem", eval_gt=True,
                       fused="cpu")
    da3_by_anchor = {"sem": da3, "geo": da3}
    print("DA3 loaded", round(time.time() - t_start, 1), "s", flush=True)

    specs = []
    for part in args.pairs.split(";"):
        run, idxs = part.split(":")
        specs += [(run, int(i)) for i in idxs.split(",")]

    rows = []
    for run, index in specs:
        pid = f"{run}_frame_{index:06d}"
        row = {"id": pid, "run": run, "index": index, "variants": {}}
        for variant in VARIANTS:
            da3.anchor_mode = VARIANTS[variant][0]
            t0 = time.time()
            points, colors, gt_img, used, extra = collect_variant(
                args.data_root, run, index, da3_by_anchor, variant)
            if variant == "sem":
                Image.fromarray(gt_img).save(
                    os.path.join(args.out, f"{pid}_target.png"))
            entry = {"points": int(len(points)), "frames_used": used,
                     **{k: round(v, 4) for k, v in extra.items()},
                     "renders": {}}
            for name, (img, cov) in render(points, colors).items():
                Image.fromarray(img).save(os.path.join(
                    args.out, f"{pid}_{variant}_{name}.png"))
                m = image_metrics(img, gt_img, img)
                m["edge_f1"] = round(edge_f1(img, gt_img), 4)
                m["coverage"] = round(cov, 4)
                entry["renders"][name] = m
            entry["elapsed_s"] = round(time.time() - t0, 1)
            row["variants"][variant] = entry
            print(pid, variant,
                  {k: v["ssim_gt"]
                   for k, v in entry["renders"].items()}, flush=True)
        rows.append(row)
        with open(os.path.join(args.out, "metrics.json"), "w") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)

    summary = {
        "elapsed_s": round(time.time() - t_start, 1),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1024 ** 2),
        "da3_views": len(da3.infer_ms),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
