#!/usr/bin/env python3
"""SDXL 복구 x 깊이 5종 렌더 조합 실험 초안 (2026-12-21 설계).

질문: SDXL(생성 모델) 복구를 깊이 모델 5종(DA3 / VGGT+Fisheye3R /
MapAnything+Fisheye3R / pi3+Fisheye3R / Camera3R LoRA)의 기하
재투영 렌더에 적용하면, 어느 깊이에서 얼마나 좋아지는가?

배경 (기존 보고서 근거):
- DA3 빈곳만 복구(geo_hole_repair.py): 빈곳이 키프레임의 0.67%뿐이라
  빈곳 MAE는 25.11->23.90으로 줄었지만 전체 SSIM은 -0.0001~-0.0002,
  키프레임당 10.5~13.8초라 실시간 기각, harmonic_fast 유지.
- 나머지 4종은 커버리지 0.68~0.82(DA3 0.91)로 빈곳이 크고, 반점
  노이즈·안개가 화면 전체에 있어 "빈곳만"이 아니라 "전체 화면 약한
  복구(img2img, 낮은 strength)"가 먹힐 여지가 DA3보다 크다. 이
  가설을 같은 조건에서 5종 모두에 대해 검증하는 것이 이 실험이다.
- 주의 패턴: (1) 가이드 없는 확산 복구는 SSIM 전 쌍 하락(2026-12-18).
  (2) B안 cond 스윕 최적 0.6, 0.3~0.6 고원, 1.0 이상 하락.
  (3) 회색 씻김 함정: SSIM이 올라도 엣지 F1이 무너지면 기각
  (pi3 조합 SSIM 0.5558/엣지 0.0034). 그래서 판정 게이트에 엣지
  F1 하한을 함께 건다.

비교 조건 통일: 5종 모두 같은 구간 town10_day 20:118:2(표시 50,
키프레임 26), 같은 렌더(scale30_tol15, 누적 오프셋 (0,-4,-8),
cross_mean, harmonic_fast 구멍 채움). 즉 각 모델의 "원본 재현"
수치가 베이스다. Camera3R/pi3의 scale80+ema0.2 조합(안개) 렌더는
베이스로 쓰지 않는다(엣지가 이미 무너져 SDXL 효과를 분리 못 함).
조합 렌더 입력은 phase3 통과 후 별도 후속으로만 본다.

복구 변형:
- hole_*: SDXL ControlNet 인페인팅, 합성은 원래 빈곳 픽셀만
  (밖 바이트 동일 assert). geo_hole_repair.py와 동일 방식.
- full_*: SDXL ControlNet img2img로 전체 화면을 약하게 다시 그림.
  strength가 낮을수록 원본 유지, cond가 클수록 가이드 구조선 강제.
- blend50: full 출력을 베이스와 50% 섞은 파생 변형(추가 SDXL
  호출 없이 report 단계에서 계산). 과생성 완충 후보.
- 가이드는 의미 지도(CARLA 시맨틱 정답 투영, 상한 진단)+깊이 경계
  canny. 실차에서는 분할 모델 출력으로 교체해야 하며, 그 의존도는
  --guide basecanny(베이스 렌더 canny, 실차 가능) ablation으로 잰다.

단계와 부분집합 (SDXL 1회 약 7~14초, sequential CPU offload 기준):
- collect: 5종 x 키프레임 26장 전부 수집(깊이 추론만, 수 분).
  복구는 부분집합만 하므로 수집은 한 번에 끝낸다.
- phase1 격자 탐색: 대표 3종(da3=깨끗한 대조, pi3=반점+엣지 유지,
  mapanything=최저 SSIM) x 키 5장(ki 2,7,12,17,22) x 변형 7종
  = 105회, 약 15~22분.
- phase2 일반화: 나머지 2종(vggt, camera3r) x 키 5장 x
  (phase1 상위 full 2종 + hole_mild) = 30회, 약 4~6분.
  phase1 3종 결과는 같은 키라 재사용한다.
- phase3 확정: phase2에서 게이트를 통과한 변형이 있을 때만,
  그 변형 1종 x 5종 x 키 26장 = 130회, 약 18~28분. 표시 50프레임
  slerp2_ema05 지표+영상까지 낸다. 통과 변형이 없으면 여기서 종료.
- 부속: 최고 변형 steps 20->8 속도/품질 ablation(키 5장 x 1종),
  guide basecanny ablation(같은 규모). 각 5회.

판정 게이트 (사전 등록):
- 채택 후보: 자기 베이스 대비 키 SSIM +0.01 이상 AND 엣지 F1
  하락 0.02 이하 AND 빈곳 MAE 악화 없음.
- DA3 베이스(키 SSIM 0.5603)와의 격차도 함께 기록한다. 격리 모델
  (VGGT/pi3/Camera3R 비상업 가중치)은 이겨도 제품 본선 불가,
  격리 후보 기록까지만이다. MapAnything(Apache-2.0)과 DA3만
  상업-깨끗 경로 후보다.
- 속도: 키프레임당 복구 ms를 그대로 기록한다. 200ms 실시간
  예산과는 두 자릿수 배 차이라, 이겨도 기본 경로는 오프라인
  후처리로 분류하고 실시간화(스텝 축소·증류·offload 제거)는
  별도 결정으로 분리한다.

실행 순서 (메인 서버, CARLA 미실행, 다른 작업과 GPU 경합 없을 때):
  collect(venv-da3) -> repair(venv-sdxl) -> report(venv-da3)
  python geo_sdxl_combo.py plan            # 호출 수/시간 추정만
  python geo_sdxl_combo.py collect --out <dir> --models da3,pi3,mapanything
  python geo_sdxl_combo.py repair  --out <dir> --phase 1
  python geo_sdxl_combo.py report  --out <dir>
repair는 이미 있는 PNG를 건너뛰므로 중단 후 재실행이 안전하다.

미검증 표시: 이 파일은 설계 초안으로 서버에서 아직 실행하지 않았다.
특히 img2img 파이프라인을 인페인팅 파이프라인 components로 공유
생성하는 부분과, 의미 지도 색상 캐시 교체가 4종 깊이 소스에서도
동작하는지(DA3에서는 geo_hole_repair로 검증됨)는 첫 실행 때
assert/가이드 이미지 육안으로 확인해야 한다.
"""
import argparse
import json
import os
import statistics
import subprocess
import time

import numpy as np
from PIL import Image

# 기록된 원본 재현 수치 (표시 50프레임 SSIM/커버리지/엣지 F1).
# 출처: 각 모델 2026-12-21 보고서. collect 재현이 이 값과 크게
# 어긋나면 조건이 달라진 것이므로 복구 비교를 시작하면 안 된다.
MODELS = {
    "da3": {"label": "DA3 (기본 기하 재투영)",
            "recorded": {"ssim": 0.5745, "coverage": 0.9109,
                         "edge_f1": 0.1776},
            "license": "Apache-2.0 (상업-깨끗)"},
    "vggt": {"label": "VGGT+Fisheye3R 392x224",
             "recorded": {"ssim": 0.4533, "coverage": 0.7687,
                          "edge_f1": 0.1986},
             "license": "비상업 격리"},
    "mapanything": {"label": "MapAnything+Fisheye3R 지면 배율 보정",
                    "recorded": {"ssim": 0.4492, "coverage": 0.6830,
                                 "edge_f1": 0.1904},
                    "license": "Apache-2.0 (상업-깨끗)"},
    "pi3": {"label": "pi3+Fisheye3R 392x224",
            "recorded": {"ssim": 0.4634, "coverage": 0.7562,
                         "edge_f1": 0.1998},
            "license": "CC BY-NC 4.0 비상업 격리"},
    "camera3r": {"label": "Camera3R LoRA (VGGT 본체, 토큰 끔)",
                 "recorded": {"ssim": 0.4260, "coverage": 0.8160,
                              "edge_f1": 0.2984},
                 "license": "비상업 격리 (VGGT 본체)"},
}

# mode: hole=빈곳만 인페인팅 합성, full=전체 화면 img2img.
# cond 근거: B안 최적 0.6/고원 0.3~0.6, 빈곳 복구 strong 1.2/mild 0.8.
# strength 근거: 0.35는 가이드 없는 복구에서 하락, 0.25는 빈곳에서
# 무해. 전체 화면은 그 아래 0.15부터 본다.
VARIANTS = {
    "hole_mild": {"mode": "hole", "cond": 0.8, "strength": 0.25,
                  "steps": 20},
    "hole_strong": {"mode": "hole", "cond": 1.2, "strength": 0.35,
                    "steps": 20},
    "full_c03_s015": {"mode": "full", "cond": 0.3, "strength": 0.15,
                      "steps": 20},
    "full_c03_s025": {"mode": "full", "cond": 0.3, "strength": 0.25,
                      "steps": 20},
    "full_c06_s015": {"mode": "full", "cond": 0.6, "strength": 0.15,
                      "steps": 20},
    "full_c06_s025": {"mode": "full", "cond": 0.6, "strength": 0.25,
                      "steps": 20},
    "full_c09_s025": {"mode": "full", "cond": 0.9, "strength": 0.25,
                      "steps": 20},
}

SUBSET_KI = [2, 7, 12, 17, 22]  # 키프레임 26장 중 대표 5장
PHASE1_MODELS = ["da3", "pi3", "mapanything"]
PHASE2_MODELS = ["vggt", "camera3r"]
# phase2 변형은 phase1 결과로 정한다. 기본값은 사전 등록 후보이며,
# --variants로 상위 2종을 지정해 덮어쓴다.
PHASE2_VARIANTS = ["hole_mild", "full_c06_s015", "full_c06_s025"]

PROMPT = ("photorealistic driving scene from behind and above "
          "a car, asphalt road with lane markings, sidewalk, "
          "buildings, trees, parked cars, daylight, sharp")
NEGATIVE = ("cartoon, painting, blurry, distorted, extra cars, "
            "text, watermark")


def plan():
    """SDXL 호출 수와 시간 추정 (GPU 없이 로컬 실행 가능)."""
    # 실측: strength 0.25 약 10.5초, 0.35 약 13.8초/키프레임
    # (geo_hole_repair, sequential offload, 20스텝). 0.15는
    # 유효 스텝이 적어 약 7~8초로 추정한다(미실측).
    est_s = {0.15: 7.5, 0.25: 10.5, 0.35: 13.8}

    def cost(models, kis, variants):
        n = len(models) * len(kis) * len(variants)
        sec = len(models) * len(kis) * sum(
            est_s[VARIANTS[v]["strength"]] for v in variants)
        return n, sec / 60

    rows = [
        ("phase1 격자", PHASE1_MODELS, SUBSET_KI, list(VARIANTS)),
        ("phase2 일반화", PHASE2_MODELS, SUBSET_KI, PHASE2_VARIANTS),
        ("phase3 확정(게이트 통과 시)", list(MODELS), list(range(26)),
         ["full_c06_s025"]),
    ]
    for name, models, kis, variants in rows:
        n, minutes = cost(models, kis, variants)
        print(f"{name}: 모델 {len(models)}종 x 키 {len(kis)}장 x "
              f"변형 {len(variants)}종 = SDXL {n}회, "
              f"약 {minutes:.0f}분 (추정)")
    print("collect(깊이 5종 x 키 26장)는 별도 수 분, "
          "모델 로딩 각 15~25초 포함.")


def make_depth_src(name, args):
    """깊이 소스 생성. 각 원본 스크립트의 기본 인자를 그대로 쓴다."""
    fisheye3r = os.path.expanduser(
        "~/carla-work/vggt-fisheye3r-exp/fisheye3r")
    model_root = os.path.expanduser(
        "~/carla-work/vggt-fisheye3r-exp/model")
    if name == "da3":
        from geo_nosem import Da3DepthMode
        src = Da3DepthMode(args.da3_model, "geo", night=False)
        print("da3 warmup", src.warmup_compile(), flush=True)
        return src
    if name == "vggt":
        from geo_vggt_fisheye3r import VggtFisheye3rDepth
        # 보고서 수치는 392x224 기준(스크립트 기본 518 아님).
        return VggtFisheye3rDepth(fisheye3r, f"{model_root}/vggt",
                                  392, 224, use_fisheye3r=True)
    if name == "mapanything":
        from geo_mapanything_fisheye3r import MapAnythingFisheye3rDepth
        # 미터 그대로(0.4110)가 아닌 지면 배율 보정(0.4492)이 베이스.
        return MapAnythingFisheye3rDepth(
            fisheye3r, f"{model_root}/mapanything", 392, 224,
            use_fisheye3r=True, ground_scale_correct=True)
    if name == "pi3":
        from geo_pi3_fisheye3r import Pi3Fisheye3rDepth
        return Pi3Fisheye3rDepth(fisheye3r, f"{model_root}/pi3",
                                 392, 224, use_fisheye3r=True,
                                 ground_scale_correct=True)
    if name == "camera3r":
        from geo_vggt_fisheye3r import VggtFisheye3rDepth
        return VggtFisheye3rDepth(fisheye3r, f"{model_root}/vggt",
                                  392, 224, use_fisheye3r=False,
                                  lora_file=args.lora_file)
    raise ValueError(name)


def stage_collect(args):
    from da3_depth import CAMERAS
    from geo_hole_repair import sem_color_image
    from geo_nosem import (DEFAULT_TEMPORAL_OFFSETS, PointCacheGpu,
                           render, warmup_splat_kernel)
    from geo_video import _load_gt, is_keyframe
    start, end, stride = (int(v) for v in args.segment.split(":"))
    indices = list(range(start, end + 1, stride))
    key_indices = [idx for n, idx in enumerate(indices)
                   if is_keyframe(n, len(indices))]
    print("splat warmup", warmup_splat_kernel(), flush=True)
    for name in args.models.split(","):
        out = os.path.join(args.out, name)
        os.makedirs(out, exist_ok=True)
        if os.path.exists(os.path.join(out, "collect.json")) \
                and not args.force:
            print(name, "collect.json 있음, 건너뜀", flush=True)
            continue
        src = make_depth_src(name, args)
        cache = PointCacheGpu(src)
        key_points, collect_ms = [], []
        for index in key_indices:
            t0 = time.perf_counter()
            key_points.append(cache.collect_gpu(
                args.data_root, args.run, index,
                offsets=DEFAULT_TEMPORAL_OFFSETS))
            collect_ms.append((time.perf_counter() - t0) * 1000)
        cache.clear()
        # 의미 지도 점구름: 깊이 캐시는 두고 색상 캐시만 시맨틱
        # 팔레트로 교체해 다시 수집한다(geo_hole_repair 방식).
        # 4종 소스에서도 동작하는지는 첫 실행 때 가이드 이미지로
        # 확인할 것. 아래 assert는 교체가 안 돼 RGB가 그대로
        # 나오는 경우를 잡기 위한 것이다.
        run_dir = os.path.join(args.data_root, args.run)
        for index in key_indices:
            for off in DEFAULT_TEMPORAL_OFFSETS:
                fd = os.path.join(run_dir, f"frame_{index + off:06d}")
                if os.path.isdir(fd):
                    src.preload_frame(fd)
                    for cam in CAMERAS:
                        src._rgb_small_cache[(fd, cam)] = \
                            sem_color_image(fd, cam)
        sem_cache = PointCacheGpu(src)
        sem_points = [sem_cache.collect_gpu(
            args.data_root, args.run, index,
            offsets=DEFAULT_TEMPORAL_OFFSETS)
            for index in key_indices]
        sem_cache.clear()

        rows = []
        for ki, index in enumerate(key_indices):
            points, colors = key_points[ki]
            img, cov, zbuf = render(
                points, colors, modes=("soft_r2",),
                return_zbuf=True, ego_brightness=1.0)["soft_r2"]
            sem_img, _, _ = render(
                sem_points[ki][0], sem_points[ki][1],
                modes=("soft_r2",), return_zbuf=True,
                ego_brightness=1.0)["soft_r2"]
            if ki == 0:
                assert not np.array_equal(sem_img, img), \
                    f"{name}: 의미 지도 교체 실패(RGB 그대로)"
            hole = ~np.isfinite(zbuf)
            tag = f"key_{ki:02d}_frame_{index:06d}"
            Image.fromarray(img).save(
                os.path.join(out, f"{tag}_base.png"))
            Image.fromarray(sem_img).save(
                os.path.join(out, f"{tag}_sem.png"))
            np.save(os.path.join(out, f"{tag}_zbuf.npy"), zbuf)
            np.save(os.path.join(out, f"{tag}_hole.npy"), hole)
            Image.fromarray(_load_gt(
                args.data_root, args.run, index)).save(
                os.path.join(out, f"{tag}_gt.png"))
            rows.append({"ki": ki, "index": index, "tag": tag,
                         "coverage": round(float(cov), 4),
                         "hole_frac": round(float(hole.mean()), 4),
                         "collect_ms": round(collect_ms[ki], 1)})
            print(name, tag, rows[-1], flush=True)
        with open(os.path.join(out, "collect.json"), "w") as f:
            json.dump({"model": name, "run": args.run,
                       "segment": args.segment, "indices": indices,
                       "recorded": MODELS[name]["recorded"],
                       "rows": rows}, f, ensure_ascii=False, indent=2)
        del src


def guide_for(args, out, tag, base):
    from geo_hole_repair import guide_image
    if args.guide == "basecanny":
        import cv2
        edges = cv2.Canny(base, 50, 150)
        return np.repeat(edges[:, :, None], 3, axis=2)
    sem = np.asarray(Image.open(
        os.path.join(out, f"{tag}_sem.png")).convert("RGB"))
    zbuf = np.load(os.path.join(out, f"{tag}_zbuf.npy"))
    return guide_image(sem, zbuf)


def stage_repair(args):
    import cv2
    import torch
    from diffusers import (ControlNetModel,
                           StableDiffusionXLControlNetImg2ImgPipeline,
                           StableDiffusionXLControlNetInpaintPipeline)
    if args.phase == 1:
        models, variants = PHASE1_MODELS, list(VARIANTS)
    elif args.phase == 2:
        models, variants = PHASE2_MODELS, PHASE2_VARIANTS
    else:
        models, variants = list(MODELS), ["full_c06_s025"]
    if args.models:
        models = args.models.split(",")
    if args.variants:
        variants = args.variants.split(",")
    kis = list(range(26)) if args.phase == 3 else SUBSET_KI
    if args.kis:
        kis = [int(v) for v in args.kis.split(",")]

    controlnet = ControlNetModel.from_pretrained(
        args.controlnet, torch_dtype=torch.float16, variant="fp16")
    inpaint = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
        args.sdxl, controlnet=controlnet, torch_dtype=torch.float16,
        variant="fp16")
    # 메인 8GiB에서는 model offload가 로딩 중 OOM이라 기존 SDXL
    # 실험과 같은 sequential CPU offload를 쓴다.
    inpaint.enable_sequential_cpu_offload()
    inpaint.set_progress_bar_config(disable=True)
    # 가중치를 두 벌 올리지 않도록 components를 공유한다.
    # 첫 실행 때 이 공유 생성이 되는지 확인할 것(미검증).
    img2img = StableDiffusionXLControlNetImg2ImgPipeline(
        **inpaint.components)
    img2img.enable_sequential_cpu_offload()
    img2img.set_progress_bar_config(disable=True)

    for name in models:
        out = os.path.join(args.out, name)
        with open(os.path.join(out, "collect.json")) as f:
            collect = json.load(f)
        rows = {r["ki"]: r for r in collect["rows"]}
        timing_path = os.path.join(out, "repair_timing.json")
        timing = {}
        if os.path.exists(timing_path):
            with open(timing_path) as f:
                timing = json.load(f)
        for vname in variants:
            cfg = dict(VARIANTS[vname])
            if args.steps:
                cfg["steps"] = args.steps
            suffix = vname if args.guide == "semdepth" \
                else f"{vname}_{args.guide}"
            if args.steps:
                suffix = f"{suffix}_steps{args.steps}"
            times = []
            for ki in kis:
                tag = rows[ki]["tag"]
                dst = os.path.join(out, f"{tag}_{suffix}.png")
                if os.path.exists(dst) and not args.force:
                    print(name, suffix, tag, "있음, 건너뜀", flush=True)
                    continue
                base = np.asarray(Image.open(os.path.join(
                    out, f"{tag}_base.png")).convert("RGB"))
                hole = np.load(os.path.join(out, f"{tag}_hole.npy"))
                guide = guide_for(args, out, tag, base)
                gen = torch.Generator("cpu").manual_seed(0)
                common = dict(
                    prompt=PROMPT, negative_prompt=NEGATIVE,
                    image=Image.fromarray(base),
                    control_image=Image.fromarray(guide),
                    controlnet_conditioning_scale=cfg["cond"],
                    strength=cfg["strength"],
                    num_inference_steps=cfg["steps"],
                    guidance_scale=5.0, generator=gen)
                t0 = time.perf_counter()
                if cfg["mode"] == "hole":
                    mask = cv2.dilate(
                        hole.astype(np.uint8),
                        np.ones((5, 5), np.uint8)) * 255
                    result = inpaint(
                        mask_image=Image.fromarray(mask),
                        **common).images[0]
                else:
                    result = img2img(**common).images[0]
                times.append((time.perf_counter() - t0) * 1000)
                cand = np.asarray(result.convert("RGB").resize(
                    (base.shape[1], base.shape[0]), Image.BILINEAR))
                if cfg["mode"] == "hole":
                    repaired = base.copy()
                    repaired[hole] = cand[hole]
                    assert np.array_equal(
                        repaired[~hole], base[~hole]), \
                        "빈곳 밖이 바뀌었다"
                else:
                    repaired = cand
                Image.fromarray(repaired).save(dst)
                print(name, suffix, tag, round(times[-1]), "ms",
                      flush=True)
            if times:
                timing[suffix] = {
                    **cfg, "guide": args.guide,
                    "repair_ms_median": round(
                        statistics.median(times), 1),
                    "repair_ms_mean": round(
                        statistics.mean(times), 1),
                    "n_timed": len(times)}
                with open(timing_path, "w") as f:
                    json.dump(timing, f, ensure_ascii=False, indent=2)


def key_metrics(img, gt, hole):
    from geo_da3 import image_metrics
    from geo_splat import edge_f1
    out = {"ssim": image_metrics(img, gt, img)["ssim_gt"],
           "edge_f1": edge_f1(img, gt),
           "brightness": float(img.mean())}
    if hole.any():
        out["hole_mae"] = float(np.abs(
            img[hole].astype(np.float32)
            - gt[hole].astype(np.float32)).mean())
    if (~hole).any():
        out["nonhole_mae"] = float(np.abs(
            img[~hole].astype(np.float32)
            - gt[~hole].astype(np.float32)).mean())
    return out


def mean_metrics(rows):
    keys = rows[0].keys()
    return {k: round(float(np.mean([r[k] for r in rows])), 4)
            for k in keys}


def stage_report(args):
    summary = {"subset_ki": SUBSET_KI, "models": {}}
    for name in MODELS:
        out = os.path.join(args.out, name)
        if not os.path.exists(os.path.join(out, "collect.json")):
            continue
        with open(os.path.join(out, "collect.json")) as f:
            collect = json.load(f)
        rows = {r["ki"]: r for r in collect["rows"]}
        timing = {}
        timing_path = os.path.join(out, "repair_timing.json")
        if os.path.exists(timing_path):
            with open(timing_path) as f:
                timing = json.load(f)
        entry = {"label": MODELS[name]["label"],
                 "license": MODELS[name]["license"],
                 "recorded": MODELS[name]["recorded"],
                 "hole_frac_subset_mean": round(float(np.mean(
                     [rows[ki]["hole_frac"] for ki in SUBSET_KI])), 4),
                 "variants": {}}
        # 복구 PNG가 있는 변형만 평가한다. blend50은 full 출력에서
        # 파생하므로 파일 없이 계산한다.
        found = sorted({fn.split("_", 4)[-1][:-4]
                        for fn in os.listdir(out)
                        if fn.startswith("key_") and fn.endswith(".png")
                        and not fn.endswith(
                            ("_base.png", "_sem.png", "_gt.png"))})
        for vname in ["base", *found]:
            per_key = []
            for ki in SUBSET_KI:
                tag = rows[ki]["tag"]
                path = os.path.join(out, f"{tag}_{vname}.png")
                if not os.path.exists(path):
                    per_key = None
                    break
                img = np.asarray(Image.open(path).convert("RGB"))
                gt = np.asarray(Image.open(os.path.join(
                    out, f"{tag}_gt.png")).convert("RGB"))
                hole = np.load(os.path.join(out, f"{tag}_hole.npy"))
                per_key.append(key_metrics(img, gt, hole))
            if per_key:
                entry["variants"][vname] = mean_metrics(per_key)
                if vname in timing:
                    entry["variants"][vname].update(timing[vname])
        for vname in list(entry["variants"]):
            if not vname.startswith("full_"):
                continue
            per_key = []
            for ki in SUBSET_KI:
                tag = rows[ki]["tag"]
                base = np.asarray(Image.open(os.path.join(
                    out, f"{tag}_base.png")).convert("RGB"))
                full = np.asarray(Image.open(os.path.join(
                    out, f"{tag}_{vname}.png")).convert("RGB"))
                gt = np.asarray(Image.open(os.path.join(
                    out, f"{tag}_gt.png")).convert("RGB"))
                hole = np.load(os.path.join(out, f"{tag}_hole.npy"))
                blend = np.clip(
                    0.5 * base.astype(np.float32)
                    + 0.5 * full.astype(np.float32),
                    0, 255).astype(np.uint8)
                per_key.append(key_metrics(blend, gt, hole))
            entry["variants"][f"{vname}_blend50"] = mean_metrics(per_key)
        # phase3: 키 26장이 다 있는 변형은 표시 50프레임 지표도 낸다
        # (geo_hole_repair report와 같은 slerp2_ema05 경로).
        for vname in list(entry["variants"]):
            if vname.endswith("_blend50"):
                continue
            if not all(os.path.exists(os.path.join(
                    out, f"{rows[ki]['tag']}_{vname}.png"))
                    for ki in rows):
                continue
            from geo_night_gap import sequence_metrics
            from geo_slerp import slerp2_ema05_sequence
            from geo_video import _load_gt, _load_meta, is_keyframe
            indices = collect["indices"]
            gts = [_load_gt(args.data_root, collect["run"], i)
                   for i in indices]
            metas = [_load_meta(args.data_root, collect["run"], i)
                     for i in indices]
            renders = [None] * len(indices)
            zbufs = [None] * len(indices)
            coverages = [None] * len(indices)
            for ki, row in rows.items():
                n = indices.index(row["index"])
                renders[n] = np.asarray(Image.open(os.path.join(
                    out, f"{row['tag']}_{vname}.png")).convert("RGB"))
                zbufs[n] = np.load(os.path.join(
                    out, f"{row['tag']}_zbuf.npy"))
                coverages[n] = row["coverage"]
            imgs, holes = slerp2_ema05_sequence(renders, zbufs, metas)
            hole_iter = iter(holes)
            for n in range(len(indices)):
                if not is_keyframe(n, len(indices)):
                    coverages[n] = 1.0 - next(hole_iter)
            metrics = sequence_metrics(imgs, gts, coverages, [])
            metrics.pop("rows", None)
            metrics.pop("keyframe_median_ms", None)
            entry["variants"][vname]["display_metrics"] = metrics
        # 사전 등록 게이트 판정
        base = entry["variants"].get("base")
        if base:
            for vname, m in entry["variants"].items():
                if vname == "base":
                    continue
                m["delta_ssim"] = round(m["ssim"] - base["ssim"], 4)
                m["delta_edge_f1"] = round(
                    m["edge_f1"] - base["edge_f1"], 4)
                m["gate_pass"] = bool(
                    m["delta_ssim"] >= 0.01
                    and m["delta_edge_f1"] >= -0.02
                    and m.get("hole_mae", 0)
                    <= base.get("hole_mae", 0) + 1e-6)
        summary["models"][name] = entry
        print(name, json.dumps(entry, ensure_ascii=False), flush=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("게이트 통과:",
          [(n, v) for n, e in summary["models"].items()
           for v, m in e["variants"].items() if m.get("gate_pass")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",
                    choices=["plan", "collect", "repair", "report"])
    ap.add_argument("--data-root", default=os.path.expanduser(
        "~/carla-work"))
    ap.add_argument("--out", default=os.path.expanduser(
        "~/carla-work/geo-sdxl-combo-out"))
    ap.add_argument("--run", default="geo-night-ped-data/town10_day")
    ap.add_argument("--segment", default="20:118:2")
    ap.add_argument("--models", default=None,
                    help="쉼표 구분. collect 기본은 5종 전부")
    ap.add_argument("--variants", default=None,
                    help="쉼표 구분. phase 기본 변형 덮어쓰기")
    ap.add_argument("--phase", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--kis", default=None, help="키프레임 번호 덮어쓰기")
    ap.add_argument("--guide", default="semdepth",
                    choices=["semdepth", "basecanny"])
    ap.add_argument("--steps", type=int, default=0,
                    help="0이면 변형 기본 20스텝")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--da3-model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    ap.add_argument("--lora-file", default=os.path.expanduser(
        "~/carla-work/camera3r-lora-out/camera3r_lora_vggt.pth"))
    ap.add_argument("--sdxl", default=os.path.expanduser(
        "~/carla-work/sdxl-base-1.0"))
    ap.add_argument("--controlnet", default=os.path.expanduser(
        "~/carla-work/controlnet-canny-sdxl-1.0"))
    args = ap.parse_args()
    if args.stage == "plan":
        plan()
    elif args.stage == "collect":
        if not args.models:
            args.models = ",".join(MODELS)
        stage_collect(args)
    elif args.stage == "repair":
        stage_repair(args)
    else:
        stage_report(args)


if __name__ == "__main__":
    main()
