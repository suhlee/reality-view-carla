#!/usr/bin/env python3
"""서브 트랙: VGGT 광선 임베딩 학습 (2026-12-23, Lee 큐 재개).

리그 토큰(어느 카메라인지만 알려주는 전역 숫자)은 무이득이었다.
이번에는 알려진 어안 캘리브레이션과 리그 자세에서 계산한
픽셀별 광선 방향을 패치 단위로 요약해, 패치 토큰마다 직접 더한다.

특징(패치당 14개):
  카메라 로컬 광선 방향 3, 자차 좌표계 광선 방향 3,
  카메라 원점(위치/2.4m) 3, 광축과의 각도 theta(95도로 나눈 값) 1,
  패치 안 로컬 광선 성분의 표준편차 3,
  theta가 95도를 넘는 픽셀 비율 1. CARLA 풀프레임 어안은
  렌즈 원 밖(theta>95도, 가로 가장자리 약 169도)까지 유효
  픽셀이므로 자르지 않고 실제 광선 방향을 그대로 주며,
  극단 영역임을 이 비율로 따로 표시한다.
입력 392x224, 패치 14 -> 28x16=448 패치. 특수 토큰 5개에는
0을 더한다. 주입 위치는 캘리브레이션 토큰과 같은 인코더
20~23층 + 프레임 블록 24 + 전역 블록 24이며, 층마다 별도
선형 투영(14->1024)을 0으로 초기화한다. 따라서 시작점은 기존
smooth 토큰과 정확히 같고, 본체와 캘리브레이션 토큰은 얼린 채
광선 투영만 학습한다.

대조군은 리그 실험에서 이미 같은 데이터·500스텝·학습률로 돌린
캘리브레이션 토큰 추가 학습 결과를 그대로 쓴다. 학습률 부족
여부를 가르기 위해 3e-4와 10배인 3e-3을 모두 돌린다.
학습/평가 분리, 손실은 smooth 토큰과 동일(로그 깊이 + 기울기
0.5). 가중치는 서버에만 둔다(VGGT 비상업 격리).
"""
import argparse, json, math, os, random, statistics, sys, time

import numpy as np

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
from da3_depth import CAMERAS, RIG, fisheye_rays, ground_range  # noqa: E402
from geo_vggt_token_ft2 import load_views, loss_fn  # noqa: E402

W, H, PATCH = 392, 224, 14
GW, GH = W // PATCH, H // PATCH          # 28 x 16
N_PATCH = GW * GH                        # 448
N_SPECIAL = 5                            # 카메라 1 + 레지스터 4
FEAT_DIM = 14
THETA_IDX = 9
ENCODER_LAYERS = (20, 21, 22, 23)


def ray_features():
    """[4, 448, 13] 패치별 광선 특징. 행 순서는 CAMERAS 고정."""
    local, theta = fisheye_rays(W, H)                    # [H,W,3], [H,W]
    beyond = (theta > math.radians(95.0)).astype(np.float64)
    def patch_mean(a):
        a = a.reshape(GH, PATCH, GW, PATCH, -1)
        return a.mean(axis=(1, 3)).reshape(N_PATCH, -1)

    def patch_std(a):
        a = a.reshape(GH, PATCH, GW, PATCH, -1)
        return a.std(axis=(1, 3)).reshape(N_PATCH, -1)

    local_m = patch_mean(local)
    local_m /= np.linalg.norm(local_m, axis=1, keepdims=True)
    theta_m = patch_mean(theta[..., None])[:, 0] / math.radians(95.0)
    beyond_m = patch_mean(beyond[..., None])[:, 0]
    spread = patch_std(local)
    feats = []
    for cam in CAMERAS:
        ego = ground_range(cam, W, H)[2]                 # [H,W,3]
        ego_m = patch_mean(ego)
        ego_m /= np.linalg.norm(ego_m, axis=1, keepdims=True)
        origin = np.tile(np.asarray(RIG[cam]["pos"], dtype=np.float64)
                         / 2.4, (N_PATCH, 1))
        feats.append(np.concatenate(
            [local_m, ego_m, origin, theta_m[:, None], spread,
             beyond_m[:, None]],
            axis=1))
    out = np.stack(feats).astype(np.float32)
    assert out.shape == (4, N_PATCH, FEAT_DIM), out.shape
    return out


def attach_ray(model, torch):
    """인코더 후반/프레임/전역 블록 입력에 광선 임베딩을 더한다."""
    from torch import nn

    agg = model.model.aggregator
    assert agg.patch_start_idx == N_SPECIAL, agg.patch_start_idx

    class RayEmbedding(nn.Module):
        def __init__(self):
            super().__init__()
            self.enabled = True
            self.cam_mask = [1.0, 1.0, 1.0, 1.0]   # probe용
            self.register_buffer(
                "features", torch.from_numpy(ray_features()))
            self.encoder_w = nn.Parameter(torch.zeros(
                len(ENCODER_LAYERS), FEAT_DIM, 1024))
            self.frame_w = nn.Parameter(torch.zeros(
                len(agg.frame_blocks), FEAT_DIM, 1024))
            self.global_w = nn.Parameter(torch.zeros(
                len(agg.global_blocks), FEAT_DIM, 1024))

        def _emb(self, weight):
            # [4, 448, 1024], 특수 토큰 자리 0을 앞에 붙인 [4, 453, 1024]
            emb = torch.einsum("cpf,fd->cpd", self.features, weight)
            mask = torch.tensor(self.cam_mask, device=emb.device,
                                dtype=emb.dtype)
            emb = emb * mask[:, None, None]
            pad = emb.new_zeros(4, N_SPECIAL, emb.shape[2])
            return torch.cat([pad, emb], dim=1)

        def add(self, kind, i, x):
            if not self.enabled:
                return x
            weight = {"encoder": self.encoder_w,
                      "frame": self.frame_w,
                      "global": self.global_w}[kind][i]
            emb = self._emb(weight).to(x.dtype)
            if x.shape[0] == 4:            # 인코더/프레임 [4, 453, C]
                assert x.shape[1] == emb.shape[1], tuple(x.shape)
                return x + emb
            assert x.shape[0] == 1, tuple(x.shape)
            # 전역 [1, 4*453, C]: 카메라 구간 순서가 CAMERAS와 같다
            assert x.shape[1] == 4 * emb.shape[1], tuple(x.shape)
            return x + emb.reshape(1, -1, emb.shape[2])

    ray = RayEmbedding().cuda()
    groups = (("encoder",
               [agg.patch_embed.blocks[i] for i in ENCODER_LAYERS]),
              ("frame", agg.frame_blocks),
              ("global", agg.global_blocks))
    for kind, blocks in groups:
        for i, block in enumerate(blocks):
            inner = block.forward

            def fwd(x, *a, _kind=kind, _i=i, _inner=inner, **k):
                return _inner(ray.add(_kind, _i, x), *a, **k)

            block.forward = fwd
    return ray


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--smooth-w", type=float, default=0.5)
    ap.add_argument("--data-root",
                    default=os.path.join(ROOT, "sub-train-data"))
    ap.add_argument("--init-token", default=os.path.join(
        ROOT, "sub-ft2-smooth/calibration_tokens_vggt_ft2_2000.pth"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, os.path.join(ROOT, "vggt-fisheye3r-exp/fisheye3r"))
    import torch
    from inference import load_model
    model, _ = load_model(
        "vggt", os.path.join(ROOT, "vggt-fisheye3r-exp/model/vggt"),
        torch.device("cuda"))
    del model.model.point_head; del model.model.track_head
    torch.cuda.empty_cache()
    model.dtype = torch.float32
    ckpt = torch.load(args.init_token, map_location="cuda",
                      weights_only=True)
    model.calib_tokens.load_state_dict(
        {k.removeprefix("calib_tokens."): v for k, v in ckpt.items()},
        strict=True)
    ray = attach_ray(model, torch)
    for p in model.parameters():
        p.requires_grad_(False)
    params = list(ray.parameters())
    for p in params:
        p.requires_grad_(True)
    print("ray trainable", sum(p.numel() for p in params),
          "lr", args.lr, flush=True)
    feats = ray.features.detach().cpu().numpy()
    feat_stats = {
        "theta_norm_min": round(float(feats[:, :, THETA_IDX].min()), 4),
        "theta_norm_max": round(float(feats[:, :, THETA_IDX].max()), 4),
        "center_patch_local": [round(float(v), 4) for v in
                               feats[0, (GH // 2) * GW + GW // 2, :3]],
        "corner_patch_local": [round(float(v), 4) for v in
                               feats[0, 0, :3]],
        "front_center_ego": [round(float(v), 4) for v in
                             feats[0, (GH // 2) * GW + GW // 2, 3:6]],
        "left_center_ego": [round(float(v), 4) for v in
                            feats[2, (GH // 2) * GW + GW // 2, 3:6]],
    }
    print("feat_stats", feat_stats, flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.steps)

    def frames(run, lo, hi, stride):
        return [os.path.join(args.data_root, run, f"frame_{i:06d}")
                for i in range(lo, hi, stride)
                if os.path.isdir(os.path.join(
                    args.data_root, run, f"frame_{i:06d}"))]

    train = frames("town15_clear", 0, 400, 2) + \
        frames("town12_clear", 0, 300, 2)
    evalf = frames("town12_clear", 300, 400, 5) + \
        frames("town15_clear", 400, 500, 5)
    random.seed(0); random.shuffle(train)
    print("train", len(train), "eval", len(evalf), flush=True)
    assert train and evalf

    def evaluate():
        model.eval(); ls = []
        with torch.no_grad():
            for fd in evalf:
                v, gt = load_views(fd, W, H, torch)
                preds = model(v, memory_efficient_inference=True)
                ls.append(float(loss_fn(preds, gt, torch)[0]))
        model.train(); return statistics.mean(ls)

    # 행/구간 매핑 검증: front 광선만 켜면 front 깊이가 가장
    # 크게 변해야 한다(theta 특징 열만 0.05로 임시 설정).
    model.eval()
    v, _ = load_views(evalf[0], W, H, torch)
    with torch.no_grad():
        base = [p["depth_along_ray"][0, :, :, 0].float().clone()
                for p in model(v, memory_efficient_inference=True)]
        with torch.no_grad():
            for w in (ray.encoder_w, ray.frame_w, ray.global_w):
                w[:, THETA_IDX, :] = 0.05
            ray.cam_mask = [1.0, 0.0, 0.0, 0.0]
        pert = [p["depth_along_ray"][0, :, :, 0].float().clone()
                for p in model(v, memory_efficient_inference=True)]
        with torch.no_grad():
            for w in (ray.encoder_w, ray.frame_w, ray.global_w):
                w.zero_()
            ray.cam_mask = [1.0, 1.0, 1.0, 1.0]
    probe = [round(float((torch.log(p.clamp(min=1e-3))
                          - torch.log(b.clamp(min=1e-3)))
                         .abs().mean()), 4)
             for b, p in zip(base, pert)]
    print("probe front-only |dlog depth| per cam", probe, flush=True)
    model.train()

    hist = [{"step": 0, "eval_log_mae": round(evaluate(), 4)}]
    print(hist[-1], flush=True)
    t0 = time.time(); losses = []
    for step in range(1, args.steps + 1):
        fd = train[(step - 1) % len(train)]
        v, gt = load_views(fd, W, H, torch)
        preds = model(v, memory_efficient_inference=True)
        loss, _ = loss_fn(preds, gt, torch, args.smooth_w)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); losses.append(float(loss))
        if step % 100 == 0:
            print(step, "loss",
                  round(statistics.mean(losses[-100:]), 4),
                  "peakMiB",
                  torch.cuda.max_memory_allocated() // 1048576,
                  "elapsed", round(time.time() - t0), flush=True)
    hist.append({"step": args.steps,
                 "train_loss": round(statistics.mean(losses[-100:]), 4),
                 "eval_log_mae": round(evaluate(), 4)})
    print(hist[-1], flush=True)
    torch.save({k: v.detach().cpu() for k, v in ray.state_dict().items()
                if k != "features"},
               os.path.join(args.out, "ray_embedding_vggt.pth"))
    norms = {}
    for name, w in (("encoder", ray.encoder_w), ("frame", ray.frame_w),
                    ("global", ray.global_w)):
        emb = torch.einsum("cpf,lfd->clpd", ray.features, w.detach())
        norms[name] = {
            "weight_norm": round(float(w.float().norm()), 4),
            "emb_rms": round(float(emb.float().pow(2).mean().sqrt()), 5),
            "emb_absmax": round(float(emb.float().abs().max()), 4),
        }
    summary = {"mode": "ray", "steps": args.steps, "lr": args.lr,
               "smooth_w": args.smooth_w,
               "init_token": os.path.basename(args.init_token),
               "train_frames": len(train), "eval_frames": len(evalf),
               "feat_dim": FEAT_DIM, "feat_stats": feat_stats,
               "probe_front_only_dlog_per_cam": probe,
               "norms": norms, "history": hist,
               "peak_vram_mib":
                   int(torch.cuda.max_memory_allocated() // 1048576),
               "train_s": round(time.time() - t0, 1)}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"),
              indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
