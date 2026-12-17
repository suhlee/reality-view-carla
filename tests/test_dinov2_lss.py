#!/usr/bin/env python3
"""dinov2_lss 기하/프로브 단위 테스트 (torch 불필요)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dinov2_lss import (BEV_N, DEPTH_BINS, ENCODERS, bev_label_map,
                        depth_distribution,
                        merge_bev, pca_project, ridge_probe, sample_grid,
                        splat_bev)

passed = failed = 0


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


# 깊이 분포: 가우시안 합=1, 중심 bin 최대
prob = depth_distribution(np.array([10.0]), "da3_gauss")
check("가우시안 분포 합=1", abs(prob.sum() - 1) < 1e-9)
check("가우시안 중심 bin 최대",
      abs(DEPTH_BINS[np.argmax(prob[0])] - 10.0) < 2.0,
      f"bin={DEPTH_BINS[np.argmax(prob[0])]:.1f}")
prob_u = depth_distribution(np.array([10.0, np.nan]), "uniform")
check("균일 분포", np.allclose(prob_u, 1.0 / len(DEPTH_BINS)))
prob_p = depth_distribution(np.array([np.nan, 5.0]), "gt_point")
check("무효 깊이 0 행 + one-hot",
      prob_p[0].sum() == 0 and prob_p[1].sum() == 1
      and (prob_p[1] > 0).sum() == 1)

# splat: 전방 10m 점 특징이 BEV 전방 셀에 들어간다
feat = np.array([[1.0, 0.0]], dtype=np.float32)
dirs = np.array([[1.0, 0.0, 0.0]])
prob = depth_distribution(np.array([10.0]), "da3_point")
bev, weight = splat_bev(feat, dirs, np.zeros(3), prob)
iy, ix = np.unravel_index(np.argmax(weight), weight.shape)
# 가장 가까운 bin 중심 10.7m -> 행 (15-10.7)/0.25=17, y=0 -> 열 60
check("splat 전방 10m 셀 위치", abs(iy - 17) <= 1 and abs(ix - 60) <= 1,
      f"iy={iy} ix={ix}")
check("splat 특징 보존", abs(bev[iy, ix, 0] - 1.0) < 1e-6)

# 균일 분포는 광선 따라 번진다 (가중치 있는 셀 수 > point)
bev_u, weight_u = splat_bev(
    feat, dirs, np.zeros(3), depth_distribution(np.array([10.0]), "uniform"))
check("균일 분포 번짐", (weight_u > 0).sum() > (weight > 0).sum() * 3,
      f"uniform={(weight_u > 0).sum()} point={(weight > 0).sum()}")

# merge: 가중평균
b1 = (np.ones((BEV_N, BEV_N, 2), np.float32), np.ones((BEV_N, BEV_N)))
b2 = (np.zeros((BEV_N, BEV_N, 2), np.float32),
      np.full((BEV_N, BEV_N), 3.0))
merged, wsum = merge_bev([b1, b2])
check("merge 가중평균 0.25", abs(merged[0, 0, 0] - 0.25) < 1e-6
      and wsum[0, 0] == 4.0)

# PCA: 저랭크 데이터 복원 분산
rng = np.random.default_rng(0)
base = rng.normal(size=(200, 4))
mix = rng.normal(size=(4, 32))
data = base @ mix
proj, _m, _c, eig = pca_project(data, dim=4)
check("PCA 4차원이 분산 대부분 설명",
      eig[:4].sum() / eig.sum() > 0.99,
      f"{eig[:4].sum() / eig.sum():.3f}")
check("PCA 투영 shape", proj.shape == (200, 4))

# 프로브: 분리 가능한 합성 클래스
x_tr = np.concatenate([rng.normal(0, 0.1, (100, 8)),
                       rng.normal(3, 0.1, (100, 8))])
y_tr = np.array([0] * 100 + [4] * 100)  # road / vehicle
x_te = np.concatenate([rng.normal(0, 0.1, (50, 8)),
                       rng.normal(3, 0.1, (50, 8))])
y_te = np.array([0] * 50 + [4] * 50)
res = ridge_probe(x_tr, y_tr, x_te, y_te)
check("프로브 분리 클래스 정확도 1.0",
      res["ridge_acc"] == 1.0 and res["centroid_cosine_acc"] == 1.0,
      f"ridge={res['ridge_acc']:.3f}")
check("프로브 precision/IoU/F1 1.0",
      res["per_class_precision"]["vehicle"] == 1.0
      and res["per_class_iou"]["vehicle"] == 1.0
      and res["per_class_f1"]["vehicle"] == 1.0
      and res["mean_iou"] == 1.0)

# sample_grid 중심 샘플
arr = np.arange(480 * 640).reshape(480, 640)
g = sample_grid(arr)
check("sample_grid shape", g.shape == (27, 36))

# 라벨 맵: 전부 도로/깊이 10m면 라벨 셀 존재, footprint 무효
sems = {n: np.ones((360, 640), dtype=np.uint8) for n in
        ["front", "rear", "left", "right"]}
gts = {n: np.full((360, 640), 10.0) for n in sems}
label, purity, votes = bev_label_map(sems, gts)
check("라벨 맵 도로 셀 존재", (label == 0).sum() > 100,
      f"road={(label == 0).sum()}")
check("footprint 라벨 무효", label[BEV_N // 2, BEV_N // 2] == -1)

# 인코더 설정: ViT-S 384/6, ViT-B 768/12 (head_dim 둘 다 64)
check("인코더 설정 ViT-S/B",
      ENCODERS["vits14"] == {"embed_dim": 384, "heads": 6}
      and ENCODERS["vitb14"] == {"embed_dim": 768, "heads": 12}
      and all(v["embed_dim"] // v["heads"] == 64
              for v in ENCODERS.values()))
# PCA는 ViT-B 차원(768)에서도 64로 줄인다
proj_b, _m, _c, _e = pca_project(rng.normal(size=(300, 768)), dim=64)
check("PCA 768->64 shape", proj_b.shape == (300, 64))

print(f"\n{passed}/{passed + failed} 통과")
sys.exit(1 if failed else 0)
