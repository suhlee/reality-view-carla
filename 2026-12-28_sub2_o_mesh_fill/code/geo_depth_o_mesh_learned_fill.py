#!/usr/bin/env python3
"""서브2 O안 메시 구멍 전용 소형 학습 채움 (2026-12-28).

입력: 조화 채움 영상 + 구멍 마스크 + 관측 원본(구멍 0).
출력: 절반 해상도(384x216) 채움 영상. 최종 합성은 구멍 영역만 교체하고
관측 영역은 바이트 동일 보존을 assert 한다.
학습 프레임: 평가 대표15/표시50/검증29와 ±6프레임 이내를 제외한
hires 수집 프레임에서 뽑고, 내부 검증은 별도 프레임 블록으로 분리한다.
손실은 구멍 영역에서만 계산한다(L1 + 기울기). 의미 정답은 쓰지 않는다.
"""
import argparse, json, math, os, sys, time
import numpy as np
from PIL import Image

ROOT = os.environ.get("O_ROOT", "/mnt/hdd/suhlee/o-mesh-fill-20261228")
os.environ["G_ROOT"] = ROOT
sys.path.insert(0, os.path.join(ROOT, "code"))
os.chdir(ROOT)
import geo_depth_o_mesh as O
import geo_depth_o_mesh_fill as F
from geo_depth_common import DISP, EVAL15, REP
from geo_ego_separated import composite_ego_opaque, coverage_with_ego
from geo_inpaint import fill_holes
from sdxl_lora_train import ssim_gray, edge_f1

OUT = F.OUT
IMG = F.IMG
CACHE = F.CACHE
TRAIN_CACHE = os.path.join(OUT, "train_cache")
DATA = O.DATA
TRAIN_RUNS = ["town15_clear", "town10_rain", "town10_clear", "town12_clear",
              "town12_cloudy", "town10_sunset", "town12_sunset",
              "town10_cloudy", "town10_rain_tr", "town12_rain_tr",
              "town15_rain_tr", "town12_clear2_tr", "town15_cloudy_tr",
              "town12_sunset_tr", "town15_sunset_tr"]


def excluded():
    ex = {}
    for run, idx in EVAL15 + DISP + F.VAL29:
        ex.setdefault(run, set()).update(range(idx - 6, idx + 7))
    return ex


def pick_frames(n_train=240, n_val=40):
    ex = excluded()
    pool = []
    for run in TRAIN_RUNS:
        rd = os.path.join(DATA, run)
        if not os.path.isdir(rd):
            continue
        idxs = sorted(int(d.split("_")[1]) for d in os.listdir(rd)
                      if d.startswith("frame_"))
        idxs = [i for i in idxs if i not in ex.get(run, set())]
        # 런마다 고르게 최대 32장
        if len(idxs) > 32:
            sel = np.linspace(0, len(idxs) - 1, 32).round().astype(int)
            idxs = [idxs[i] for i in sorted(set(sel))]
        pool += [(run, i) for i in idxs]
    rng = np.random.default_rng(20261228)
    order = rng.permutation(len(pool))
    pool = [pool[i] for i in order]
    return pool[:n_train], pool[n_train:n_train + n_val]


def render_cache(frames, renderer):
    os.makedirs(TRAIN_CACHE, exist_ok=True)
    for run, idx in frames:
        pid = f"{run}_frame_{idx:06d}"
        rp = os.path.join(TRAIN_CACHE, f"{pid}_raw.png")
        if os.path.exists(rp):
            continue
        rain = O.rain_detect(run, idx)
        spec = O.ARMS[O.ARMS["mesh_cond"]["cond"][1 if rain else 0]]
        verts, tris, cols = O.build_mesh(
            run, idx, spec["stride"], spec["cut"], spec["accum"],
            spec.get("min_depth", 0.3), spec.get("max_edge"))
        raw, hole = renderer.render(verts, tris, cols)
        Image.fromarray(raw).save(rp)
        Image.fromarray((hole * 255).astype(np.uint8)).save(
            os.path.join(TRAIN_CACHE, f"{pid}_hole.png"))
        print("render", pid, "rain" if rain else "clear", flush=True)


def load_pair(cache_dir, run, idx):
    pid = f"{run}_frame_{idx:06d}"
    raw = np.asarray(Image.open(os.path.join(cache_dir, f"{pid}_raw.png"))
                     .convert("RGB"))
    hole = np.asarray(Image.open(os.path.join(cache_dir, f"{pid}_hole.png"))
                      .convert("L")) > 127
    gt = O.load_gt(run, idx)
    harm = fill_holes(raw, hole, "harmonic_fast") if hole.any() else raw
    return raw, hole, harm, gt


def make_model():
    import torch
    import torch.nn as nn

    def block(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1),
                             nn.GroupNorm(8, cout), nn.SiLU(),
                             nn.Conv2d(cout, cout, 3, padding=1),
                             nn.GroupNorm(8, cout), nn.SiLU())

    class UNet(nn.Module):
        def __init__(self, base=32):
            super().__init__()
            self.e1 = block(7, base)
            self.e2 = block(base, base * 2)
            self.e3 = block(base * 2, base * 4)
            self.e4 = block(base * 4, base * 4)
            self.pool = nn.MaxPool2d(2)
            self.up = nn.Upsample(scale_factor=2, mode="bilinear",
                                  align_corners=False)
            self.d3 = block(base * 8, base * 2)
            self.d2 = block(base * 4, base)
            self.d1 = block(base * 2, base)
            self.head = nn.Conv2d(base, 3, 3, padding=1)

        def forward(self, x):
            e1 = self.e1(x)
            e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2))
            e4 = self.e4(self.pool(e3))
            d3 = self.d3(torch.cat([self.up(e4), e3], 1))
            d2 = self.d2(torch.cat([self.up(d3), e2], 1))
            d1 = self.d1(torch.cat([self.up(d2), e1], 1))
            return torch.sigmoid(self.head(d1) + x[:, :3])

    return UNet()


def to_tensor(raw, hole, harm, gt=None):
    """절반 해상도 입력 7채널: 조화3 + 구멍1 + 관측원본3."""
    def half(im):
        return np.asarray(Image.fromarray(im).resize((384, 216),
                                                     Image.BILINEAR))
    h = half(harm).astype(np.float32) / 255.0
    r = half(np.where(hole[..., None], 0, raw)).astype(np.float32) / 255.0
    m = np.asarray(Image.fromarray((hole * 255).astype(np.uint8))
                   .resize((384, 216), Image.BILINEAR),
                   dtype=np.float32)[None] / 255.0
    x = np.concatenate([h.transpose(2, 0, 1), m, r.transpose(2, 0, 1)], 0)
    if gt is None:
        return x
    y = half(gt).astype(np.float32) / 255.0
    return x, y.transpose(2, 0, 1), m[0] > 0.25


def train_and_eval(steps=3000, batch=8, seed=0):
    import torch
    import torch.nn.functional as TF
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_frames, val_frames = pick_frames()
    renderer = O.Renderer()
    render_cache(train_frames + val_frames, renderer)
    print(f"train {len(train_frames)} val {len(val_frames)}", flush=True)

    def dataset(frames):
        xs, ys, ms = [], [], []
        for run, idx in frames:
            raw, hole, harm, gt = load_pair(TRAIN_CACHE, run, idx)
            x, y, m = to_tensor(raw, hole, harm, gt)
            xs.append(x); ys.append(y); ms.append(m)
        return (torch.from_numpy(np.stack(xs)),
                torch.from_numpy(np.stack(ys)),
                torch.from_numpy(np.stack(ms)))

    Xtr, Ytr, Mtr = dataset(train_frames)
    Xva, Yva, Mva = dataset(val_frames)
    dev = "cuda"
    model = make_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rng = np.random.default_rng(seed)
    best = (1e9, None)
    hist = []
    t0 = time.time()
    for step in range(1, steps + 1):
        sel = rng.choice(len(Xtr), batch, replace=False)
        x, y, m = Xtr[sel].to(dev), Ytr[sel].to(dev), Mtr[sel].to(dev)
        if rng.random() < 0.5:
            x, y, m = x.flip(-1), y.flip(-1), m.flip(-1)
        pred = model(x)
        w = m.float().unsqueeze(1)
        l1 = (TF.l1_loss(pred, y, reduction="none") * w).sum() \
            / w.sum().clamp(min=1) / 3
        gx = (pred[..., :, 1:] - pred[..., :, :-1]
              - (y[..., :, 1:] - y[..., :, :-1])).abs()
        gy = (pred[..., 1:, :] - pred[..., :-1, :]
              - (y[..., 1:, :] - y[..., :-1, :])).abs()
        wx = w[..., :, 1:] * w[..., :, :-1]
        wy = w[..., 1:, :] * w[..., :-1, :]
        grad = ((gx * wx).sum() / wx.sum().clamp(min=1)
                + (gy * wy).sum() / wy.sum().clamp(min=1)) / 3
        loss = l1 + 0.5 * grad
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 250 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                vl = []
                for i in range(0, len(Xva), 8):
                    p = model(Xva[i:i + 8].to(dev))
                    wv = Mva[i:i + 8].to(dev).float().unsqueeze(1)
                    vl.append(float(((p - Yva[i:i + 8].to(dev)).abs() * wv)
                                    .sum() / wv.sum().clamp(min=1) / 3))
                vloss = float(np.mean(vl))
            model.train()
            hist.append({"step": step, "train_l1_hole": round(float(l1), 4),
                         "val_l1_hole": round(vloss, 4)})
            print(hist[-1], f"{time.time()-t0:.0f}s", flush=True)
            if vloss < best[0]:
                best = (vloss, {k: v.detach().cpu().clone()
                                for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    torch.save(best[1], os.path.join(OUT, "learned_fill.pt"))
    train_sec = round(time.time() - t0, 1)

    # 평가 94장: 캐시된 메시 raw/hole 재사용
    model.eval()
    rows = []
    for run, idx in EVAL15 + DISP + F.VAL29:
        pid = f"{run}_frame_{idx:06d}"
        raw, hole, harm, gt = load_pair(CACHE, run, idx)
        t0 = time.perf_counter()
        x = torch.from_numpy(to_tensor(raw, hole, harm)[None]).to(dev)
        with torch.no_grad():
            pred = model(x)[0].cpu().numpy().transpose(1, 2, 0)
        pred_full = np.asarray(Image.fromarray(
            (np.clip(pred, 0, 1) * 255).astype(np.uint8))
            .resize((768, 432), Image.BILINEAR))
        img = raw.copy(); img[hole] = pred_full[hole]
        assert (img[~hole] == raw[~hole]).all()
        final = composite_ego_opaque(img)
        keep = ~hole & ~F.EGO_DIL
        assert (final[keep] == raw[keep]).all()
        ms = round((time.perf_counter() - t0) * 1000, 1)
        m = F.metrics(final, gt, hole)
        bands = {b: {"ssim": float(ssim_gray(final[y0:y1].mean(-1),
                                             gt[y0:y1].mean(-1))),
                     "edge_f1": float(edge_f1(final[y0:y1], gt[y0:y1]))}
                 for b, (y0, y1) in F.BANDS.items()}
        if pid in set(REP) or run == "town10_disp":
            Image.fromarray(final).save(os.path.join(IMG, f"{pid}_learned.png"))
        rows.append({"id": pid, "run": run, "index": idx,
                     "arms": {"learned": m}, "ms_fill": {"learned": ms},
                     "cov_obs": round(coverage_with_ego(
                         float((~hole).mean())), 4),
                     "hole_frac": round(float(hole.mean()), 4),
                     "bands": {"learned": bands}})
        print(pid, round(m["ssim_gt"], 4), flush=True)
    agg = F.aggregate_all(rows)
    summary = {"experiment": "O mesh hole-only learned fill (UNet-lite, "
                             "half-res, hole-only loss, observed preserved)",
               "train_frames": len(train_frames),
               "val_frames": len(val_frames), "steps": steps,
               "batch": batch, "seed": seed, "train_sec": train_sec,
               "best_val_l1_hole": round(best[0], 4), "hist": hist,
               "agg": agg, "rows": rows}
    with open(os.path.join(OUT, "summary_learned.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v["arms"]["learned"]["ssim_gt"]
                      for k, v in agg.items()}), flush=True)
    print("DONE learned", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    args = ap.parse_args()
    train_and_eval(steps=args.steps)
