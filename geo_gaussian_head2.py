#!/usr/bin/env python3
"""메인 트랙: 가우시안 헤드 확장 (2026-12-22 후속).

이전 헤드(29프레임, 국소 특징 11개, 크기·불투명도만)는 규칙 대비
+0.0050, 최고 0.5953이었지만 게이트(+0.01, 엣지 80%) 실패였다.
이번에는 원인을 분리해 네 단계를 같은 스텝 수로 학습한다.

  A data300   : 학습 프레임 수백 장, 기존 특징 11개
  B +geom     : A + 법선 3 + 로컬 밀도 2
  C +dino     : B + DINOv2 패치 특징 PCA 16 (어안 투영으로 점에 부착)
  D +offset   : C + 위치 오프셋 3축 예측 (진폭 규제)

규제(크기 진폭 0.35, 불투명도 진폭 1.0, 기울기 손실 2.0)는 이전
최고 설정을 유지한다. 학습 town15+town12, 평가 town10_day 분리,
자차 마스크 손실, 초기 출력 0이라 시작점은 규칙 기반과 동일하다.
DINO 가중치가 없으면 특징을 0으로 두고 summary에 기록한다
(조용히 성공한 것처럼 보이지 않게 dino_used=False 명시).
gsplat(Apache-2.0), DINOv2(Apache-2.0)만 쓴다.
"""
import argparse, json, math, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)

from da3_depth import CAMERAS, RIG
from geo_3dgs_render import build_gaussians, gt_camera
from geo_ego_separated import ego_pixel_mask, filter_ego_points
from geo_flicker import label_frame
from geo_gaussian_ceiling import (INDICES, KEYS, Gaussians,
                                  evaluate_sequence, grad_loss,
                                  render_gt_view, render_torch)
from geo_gaussian_head import features as base_features
from geo_video import _load_gt, _load_meta

# 수백 장: town15 40..460 step2=211장, town12 10..70 step1=61장.
# 존재하지 않는 프레임은 collect에서 건너뛰고 실제 수를 기록한다.
TRAIN_RUNS = [("geo-nosem-data/town15_clear", list(range(40, 461, 2))),
              ("geo-nosem-data/town12_clear", list(range(10, 71, 1)))]
EVAL_RUN = "geo-night-ped-data/town10_day"
TW, TH = 512, 288
DINO_DIM = 16
FEAT_DIMS = {"data300": 11, "geom": 16, "dino": 16 + DINO_DIM,
             "offset": 16 + DINO_DIM}


# ---------------------------------------------------------------- 특징
def voxel_keys(pts, size):
    return np.floor(pts / size).astype(np.int64)


def local_density(pts, sizes=(0.25, 0.75)):
    """복셀 점유 수 log를 밀도 특징으로. 이웃 탐색 없이 O(N log N)."""
    out = []
    for size in sizes:
        keys = voxel_keys(pts, size)
        # 해시 충돌을 피하려고 구조화 배열로 고유 복셀을 센다.
        view = np.ascontiguousarray(keys).view(
            np.dtype((np.void, keys.dtype.itemsize * 3))).ravel()
        uniq, inverse, counts = np.unique(
            view, return_inverse=True, return_counts=True)
        out.append(np.log1p(counts[inverse]).astype(np.float32)[:, None])
    return np.concatenate(out, axis=1)


def estimate_normals(pts, voxel=1.0):
    """복셀 내 공분산의 최소 고유벡터를 법선으로. 점이 적은 복셀은
    위쪽(0,0,1)으로 둔다. 부호는 위쪽·바깥쪽으로 맞춘다."""
    keys = voxel_keys(pts, voxel)
    view = np.ascontiguousarray(keys).view(
        np.dtype((np.void, keys.dtype.itemsize * 3))).ravel()
    uniq, inverse = np.unique(view, return_inverse=True)
    normals = np.zeros_like(pts, dtype=np.float32)
    normals[:, 2] = 1.0
    order = np.argsort(inverse, kind="stable")
    sorted_inv = inverse[order]
    bounds = np.searchsorted(sorted_inv, np.arange(len(uniq) + 1))
    for gi in range(len(uniq)):
        idx = order[bounds[gi]:bounds[gi + 1]]
        if len(idx) < 6:
            continue
        p = pts[idx].astype(np.float64)
        cov = np.cov((p - p.mean(0)).T)
        if not np.isfinite(cov).all():
            continue
        _, vecs = np.linalg.eigh(cov)
        n = vecs[:, 0].astype(np.float32)
        # 부호: 지면은 위, 벽은 자차 반대쪽이 되도록
        ref = np.array([pts[idx, 0].mean(), pts[idx, 1].mean(), 2.0])
        if np.dot(n, ref) < 0:
            n = -n
        normals[idx] = n
    return normals


def geom_features(pts):
    return np.concatenate([estimate_normals(pts),
                           local_density(pts)], axis=1).astype(np.float32)


def project_fisheye(pts, cam_name, width=1280, height=720, fov_deg=190.0):
    """ego 좌표 점 -> 어안 등거리 투영 픽셀. 반환 (uv, valid, angle).

    카메라 광축은 yaw/pitch 회전. CARLA pitch 음수가 아래쪽이라
    광축 z 성분은 sin(pitch)다. 등거리: r = f * theta,
    f = (height/2) / (fov/2 rad)."""
    cam = RIG[cam_name]
    pos = np.array(cam["pos"], np.float64)
    yaw, pitch = math.radians(cam["yaw"]), math.radians(cam["pitch"])
    axis = np.array([math.cos(pitch) * math.cos(yaw),
                     math.cos(pitch) * math.sin(yaw),
                     math.sin(pitch)])
    # 카메라 오른쪽/위 벡터 (광축과 직교)
    up_world = np.array([0.0, 0.0, 1.0])
    right = np.cross(axis, up_world)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, axis)
    d = pts.astype(np.float64) - pos
    dist = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
    dn = d / dist[:, None]
    cos_t = np.clip(dn @ axis, -1.0, 1.0)
    theta = np.arccos(cos_t)
    f = (height / 2.0) / math.radians(fov_deg / 2.0)
    r = f * theta
    denom = np.maximum(np.sin(theta), 1e-9)
    u = width / 2.0 + r * (dn @ right) / denom
    v = height / 2.0 - r * (dn @ up) / denom
    valid = (theta <= math.radians(fov_deg / 2.0)) & \
        (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return np.stack([u, v], axis=1), valid, theta


class DinoFeaturizer:
    """어안 4장 DINOv2 패치 특징을 점에 부착. PCA는 학습 프레임에서만
    맞추고 평가에 그대로 쓴다(평가 정보 누수 방지)."""

    def __init__(self, weights):
        self.ok = bool(weights) and os.path.exists(weights)
        self.model = None
        self.mean = None
        self.comp = None
        if self.ok:
            from dinov2_lss import build_dinov2
            self.model, info = build_dinov2(weights, "vits14")
            print("dino loaded", info, flush=True)

    def patch_maps(self, run, index):
        from dinov2_lss import dino_features
        imgs = []
        for cam in CAMERAS:
            path = os.path.join(ROOT, run, f"frame_{index:06d}",
                                f"{cam}.png")
            imgs.append(np.asarray(Image.open(path).convert("RGB")))
        return dino_features(self.model, imgs)  # cam별 (27,36,384)

    def point_features_raw(self, run, index, pts):
        """점별 384차원 원특징. 가장 중심에 가까운 카메라를 쓴다."""
        maps = self.patch_maps(run, index)
        best_theta = np.full(len(pts), 1e9)
        best = np.zeros((len(pts), maps[0].shape[2]), np.float32)
        for cam, fmap in zip(CAMERAS, maps):
            uv, valid, theta = project_fisheye(pts, cam)
            gh, gw = fmap.shape[:2]
            gx = np.clip((uv[:, 0] / 1280.0 * gw).astype(int), 0, gw - 1)
            gy = np.clip((uv[:, 1] / 720.0 * gh).astype(int), 0, gh - 1)
            take = valid & (theta < best_theta)
            best[take] = fmap[gy[take], gx[take]]
            best_theta[take] = theta[take]
        return best

    def fit_pca(self, samples):
        x = np.concatenate(samples, axis=0).astype(np.float64)
        self.mean = x.mean(0)
        _, _, vt = np.linalg.svd(x - self.mean, full_matrices=False)
        self.comp = vt[:DINO_DIM].T.astype(np.float32)  # (384,16)

    def transform(self, raw):
        if raw.shape[1] == DINO_DIM:
            return raw.astype(np.float32)
        z = (raw.astype(np.float32) - self.mean.astype(np.float32)) @ self.comp
        return np.tanh(z / 5.0).astype(np.float32)

    def fit_pca_from_runs(self, run, indices):
        samples = []
        for i in indices:
            if not os.path.isdir(os.path.join(ROOT, run, f"frame_{i:06d}")):
                continue
            for fmap in self.patch_maps(run, i):
                samples.append(fmap.reshape(-1, fmap.shape[2]))
        self.fit_pca(samples)
        print("dino pca fitted from patches", len(samples), flush=True)


# ---------------------------------------------------------------- 헤드
class Head2:
    def __init__(self, torch, in_dim, offset=False, scale_amp=0.35,
                 op_amp=1.0, offset_amp=0.15):
        self.torch, self.offset = torch, offset
        self.scale_amp, self.op_amp = scale_amp, op_amp
        self.offset_amp = offset_amp
        out = 5 if offset else 2
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, 128), torch.nn.ReLU(),
            torch.nn.Linear(128, 128), torch.nn.ReLU(),
            torch.nn.Linear(128, out)).cuda()
        with torch.no_grad():
            self.net[-1].weight.zero_(); self.net[-1].bias.zero_()

    def apply(self, gs, feat):
        torch = self.torch
        d = self.net(feat)
        gs.log_scales = gs.log_scales0 + \
            torch.tanh(d[:, 0:1]) * self.scale_amp
        gs.op_logit = gs.op_logit0 + torch.tanh(d[:, 1]) * self.op_amp
        if self.offset:
            gs.means = gs.means0 + \
                torch.tanh(d[:, 2:5]) * self.offset_amp
        return d


def collect(cache, run, indices, dino):
    out, skipped = [], 0
    for i in indices:
        if not os.path.isdir(os.path.join(ROOT, run, f"frame_{i:06d}")):
            skipped += 1
            continue
        pts, cols = filter_ego_points(
            *cache.collect_gpu(ROOT, run, i, offsets=(0,)))
        pts = pts.detach().cpu().numpy() if hasattr(pts, "detach") else pts
        cols = cols.detach().cpu().numpy() if hasattr(cols, "detach") else cols
        pts = pts.astype(np.float32)
        g = build_gaussians(pts, np.clip(cols, 0, 255).astype(np.uint8),
                            scale_mode="iso_dist", opacity=0.15,
                            dist_coef=0.009, max_gaussians=1500000)
        base = base_features(g["means"], g["colors"] * 255, g["scales"])
        geom = geom_features(g["means"])
        raw = (dino.transform(dino.point_features_raw(run, i, g["means"]))
               if dino.ok else None)
        out.append({"g": g, "gt": _load_gt(ROOT, run, i),
                    "base": base, "geom": geom, "dino_raw": raw})
        if len(out) % 25 == 0:
            print("collected", run, len(out), flush=True)
    print("collect done", run, len(out), "skipped", skipped, flush=True)
    return out


def feature_matrix(item, stage, dino):
    if stage == "data300":
        return item["base"]
    parts = [item["base"], item["geom"]]
    if stage in ("dino", "offset"):
        if dino.ok and item["dino_raw"] is not None:
            parts.append(dino.transform(item["dino_raw"]))
        else:
            parts.append(np.zeros((len(item["base"]), DINO_DIM),
                                  np.float32))
    return np.concatenate(parts, axis=1).astype(np.float32)


def make_gs(item, stage, dino, torch):
    g = item["g"]
    gs = Gaussians.__new__(Gaussians)
    gs.torch = torch
    gs.means0 = torch.tensor(g["means"], device="cuda")
    gs.means = torch.nn.Parameter(gs.means0.clone())
    gs.log_scales = torch.nn.Parameter(torch.tensor(
        np.log(np.maximum(g["scales"], 1e-4)), device="cuda"))
    gs.quats = torch.nn.Parameter(torch.tensor(g["quats"], device="cuda"))
    op = np.clip(g["opacities"], 1e-4, 1 - 1e-4)
    gs.op_logit = torch.nn.Parameter(torch.tensor(
        np.log(op / (1 - op)).astype(np.float32), device="cuda"))
    col = np.clip(g["colors"], 1e-4, 1 - 1e-4)
    gs.col_logit = torch.nn.Parameter(torch.tensor(
        np.log(col / (1 - col)).astype(np.float32), device="cuda"))
    gs.n = len(g["means"])
    gs.log_scales0 = gs.log_scales.detach().clone()
    gs.op_logit0 = gs.op_logit.detach().clone()
    gs.col_logit0 = gs.col_logit.detach().clone()
    feat = torch.tensor(feature_matrix(item, stage, dino), device="cuda")
    return gs, feat


def train(head, data, stage, dino, steps, torch, lr=1e-3, grad_w=2.0,
          offset_reg=0.01):
    opt = torch.optim.Adam(head.net.parameters(), lr=lr)
    viewmat, k = gt_camera(TW, TH)
    vm = torch.tensor(viewmat[None], device="cuda")
    kk = torch.tensor(k[None], device="cuda")
    mask = torch.tensor((~ego_pixel_mask(TW, TH)).astype(np.float32),
                        device="cuda")[None]
    rng = np.random.default_rng(0)
    losses = []
    for step in range(1, steps + 1):
        item = data[rng.integers(len(data))]
        gs, feat = make_gs(item, stage, dino, torch)
        d = head.apply(gs, feat)
        rgb, alpha = render_torch(gs, vm, kk, TW, TH)
        tgt = torch.tensor(
            np.asarray(Image.fromarray(item["gt"]).resize((TW, TH)))
            .astype(np.float32) / 255.0, device="cuda")[None]
        l1 = ((rgb - tgt).abs().mean(-1) * mask).sum() / mask.sum()
        l_alpha = ((1.0 - alpha) * mask).sum() / mask.sum()
        loss = l1 + grad_w * grad_loss(rgb, tgt, mask) + 0.05 * l_alpha
        if head.offset:
            loss = loss + offset_reg * (torch.tanh(d[:, 2:5]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if step % 100 == 0:
            print(stage, "step", step, "loss",
                  round(statistics.mean(losses[-100:]), 5), flush=True)
        del gs, feat, rgb, alpha
        torch.cuda.empty_cache()
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--dino-weights", default=os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    ap.add_argument("--stages", default="data300,geom,dino,offset")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    from geo_nosem import PointCacheGpu, warmup_splat_kernel
    from geo_sdxl_combo import make_depth_src
    print("warmup", warmup_splat_kernel(), flush=True)
    print("gpu", torch.cuda.get_device_name(0),
          torch.cuda.get_device_properties(0).total_memory // 2**20,
          "MiB", flush=True)

    class A:
        da3_model = os.path.expanduser("~/carla-work/da3-weights/DA3-BASE")
        model = "da3"; lora_file = ""
    cache = PointCacheGpu(make_depth_src("da3", A()))
    dino = DinoFeaturizer(args.dino_weights)
    if dino.ok:
        # 원특징 384차원을 전부 들고 있으면 RAM이 터진다. 학습 구간
        # 패치로 PCA를 먼저 맞추고 점 특징은 16차원으로만 저장한다.
        dino.fit_pca_from_runs(TRAIN_RUNS[0][0], TRAIN_RUNS[0][1][:20])
    train_data = []
    for run, idx in TRAIN_RUNS:
        train_data += collect(cache, run, idx, dino)
    eval_data = collect(cache, EVAL_RUN, KEYS, dino)
    cache.clear(); torch.cuda.empty_cache()
    # PCA는 수집 전에 학습 구간 패치로 이미 맞췄다.

    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    summary = {"train_frames": len(train_data),
               "dino_used": bool(dino.ok), "steps": args.steps,
               "variants": {}}
    images = {}

    def evaluate(name, stage, head=None):
        renders, ms = [], []
        for item in eval_data:
            t0 = time.perf_counter()
            gs, feat = make_gs(item, stage, dino, torch)
            if head is not None:
                with torch.no_grad():
                    head.apply(gs, feat)
            renders.append(render_gt_view(gs, torch))
            ms.append((time.perf_counter() - t0) * 1000)
            del gs, feat; torch.cuda.empty_cache()
        m, imgs = evaluate_sequence(name, renders, gts, metas, ms)
        m["render_median_ms"] = round(statistics.median(ms), 1)
        summary["variants"][name] = m
        images[name] = imgs
        print("eval", name, m, flush=True)
        return m

    rule = evaluate("rule", "data300")
    for stage in [s.strip() for s in args.stages.split(",") if s.strip()]:
        head = Head2(torch, FEAT_DIMS[stage], offset=(stage == "offset"))
        losses = train(head, train_data, stage, dino, args.steps, torch)
        m = evaluate(f"head_{stage}", stage, head)
        m["delta_vs_rule"] = round(m["ssim_mean"] - rule["ssim_mean"], 4)
        m["edge_key_retention_vs_rule"] = round(
            m["edge_f1_key"] / max(rule["edge_f1_key"], 1e-9), 4)
        m["loss_first100"] = round(statistics.mean(losses[:100]), 5)
        m["loss_last100"] = round(statistics.mean(losses[-100:]), 5)
        torch.save(head.net.state_dict(),
                   os.path.join(args.out, f"head_{stage}.pt"))
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    print("SUMMARY", json.dumps(
        {k: v["ssim_mean"] for k, v in summary["variants"].items()}),
        flush=True)
    mid = len(INDICES) // 2
    rows = []
    for name, imgs in images.items():
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], imgs[mid],
            f"main gaussian-head2 {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    best = max((k for k in images if k != "rule"),
               key=lambda k: summary["variants"][k]["ssim_mean"],
               default="rule")
    for name in ("rule", best):
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main head2 {name} frame {INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18",
             os.path.join(args.out, f"gt_vs_{name}.mp4")],
            check=True, capture_output=True)
    print("DONE best", best, flush=True)


if __name__ == "__main__":
    main()
