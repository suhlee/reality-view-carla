#!/usr/bin/env python3
"""(깊이센서) 서브2 F안 마지막 검증: 어안 해상도 1280x720->1920x1080.

Lee 결정 F안 마지막 검증. 깊이센서 조건 동일: 어안4+깊이센서,
깊이만, 시맨틱 GT 없음, 에고 CARLA Model3, GT 뒤8m·위5m,
워핑 없음, 관측 영역 보존 마스크 강제(마스크 밖 바이트 동일 assert).

해상도만 바꾼다:
- RGB 어안 1280x720(face512) -> 1920x1080(face768)
- 깊이 어안 640x360(face256) -> 960x540(face384)  (같은 1.5배,
  점 개수를 결정하는 깊이 격자도 함께 올려야 해상도 효과가 생긴다.
  기존 frame_points는 RGB를 깊이 크기로 줄여 점 색으로 쓰므로
  RGB만 올리면 점 개수·위치가 그대로다.)
- GT 관전 카메라는 1280x720 그대로(평가 기준 고정).
- 헤드 가중치 color025_edge4 그대로(점별 MLP, 입력 해상도만 변경).
- F 채움 UNet은 같은 레시피(구멍만, 진폭0.25, 6000스텝)로
  고해상도 쌍 991장 재학습, 씨앗 0/1/2.
- 같은 평가 프레임 대표15·맑음9·비6·표시50·검증29.
  같은 런/스폰/교통 씨앗으로 재수집하고 궤적(ego 위치) 일치를 검증.
- 원경 구간(z>=25m) 마스크 SSIM 별도, 게이트 Δ+0.01/엣지>=80%/
  커버리지>=0.85, 속도/VRAM/점 개수 보고.

모드: gen(쌍 생성) / train(씨앗 0/1/2 학습+평가+미디어)
서브2 /mnt/hdd/suhlee/f-fill-hires/
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
OLD_BASE = "/mnt/hdd/suhlee/f-fill"
BIG_BASE = "/mnt/hdd/suhlee/f-fill-big"
BASE = os.environ.get("F_FILL_HIRES_ROOT", "/mnt/hdd/suhlee/f-fill-hires")
DATA_HI = os.path.join(BASE, "b-depth-data-hires")
PAIRS = os.path.join(BASE, "pairs")
OUT = os.path.join(BASE, "out")
HEAD_W = os.path.join(OLD_BASE, "color025_edge4.pt")
ARM = "hole_a25_hires"

EVAL15 = [("town15_clear", 10), ("town15_clear", 82),
          ("town15_clear", 124), ("town15_clear", 163),
          ("town15_clear", 205), ("town15_clear", 247),
          ("town10_rain", 10), ("town10_rain", 37),
          ("town10_rain", 64), ("town10_rain", 94),
          ("town10_rain", 121), ("town10_rain", 154),
          ("town10_clear", 10), ("town12_clear", 34),
          ("town12_cloudy", 199)]
DISP = [("town10_disp", i) for i in range(30, 80)]
REP = ["town15_clear_frame_000010", "town15_clear_frame_000124",
       "town10_rain_frame_000064", "town10_rain_frame_000121",
       "town12_clear_frame_000034", "town12_cloudy_frame_000199"]


def dilate_np(m, it=1):
    for _ in range(it):
        p = np.pad(m, 1)
        m = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] |
             p[1:-1, :-2] | p[1:-1, 2:] | p[:-2, :-2] |
             p[:-2, 2:] | p[2:, :-2] | p[2:, 2:])
    return m


def masks_from(alpha, zbuf, ego_m):
    hole = (alpha < 0.05) & ~ego_m
    z = np.nan_to_num(np.where(np.isfinite(zbuf), zbuf, np.nan))
    edge = (np.abs(np.gradient(z, axis=1)) +
            np.abs(np.gradient(z, axis=0))) > 1.5
    low = (((alpha >= 0.05) & (alpha < 0.5)) |
           dilate_np(edge, 1)) & ~hole & ~ego_m
    return hole, low


# ---------------- 쌍 생성 ----------------

def frame_lists():
    """기존(1280) 학습/검증 프레임 목록을 그대로 가져온다."""
    import geo_depth_head_div as DIV
    old_train, old_val, per_run = DIV.train_frames()
    sel = [("train", r, i) for r, i in old_train]
    sel += [("val", r, i) for r, i in old_val]
    with open(os.path.join(BIG_BASE, "new_frames.json")) as f:
        new = json.load(f)
    for split, run, idx in new["sel"]:
        sel.append(("newtrain" if split == "newtrain" else "newval",
                    run, idx))
    sel += [("eval15", r, i) for r, i in EVAL15]
    sel += [("disp50", r, i) for r, i in DISP]
    return sel, per_run


def trajectory_check(sel):
    """재수집 궤적이 기존과 같은지 ego 위치 거리로 검증."""
    rows = []
    for split, run, idx in sel:
        if split not in ("eval15", "disp50", "val"):
            continue
        a = os.path.join(ROOT, "b-depth-data", run,
                         f"frame_{idx:06d}", "meta.json")
        b = os.path.join(DATA_HI, run, f"frame_{idx:06d}", "meta.json")
        if not (os.path.exists(a) and os.path.exists(b)):
            rows.append({"id": f"{run}_frame_{idx:06d}",
                         "missing": True})
            continue
        ma, mb = json.load(open(a)), json.load(open(b))
        la, lb = ma["ego_location"], mb["ego_location"]
        d = float(np.sqrt(sum((la[k] - lb[k]) ** 2
                              for k in ("x", "y", "z"))))
        dyaw = abs((ma["ego_rotation"]["yaw"]
                    - mb["ego_rotation"]["yaw"] + 180) % 360 - 180)
        rows.append({"id": f"{run}_frame_{idx:06d}", "dist_m": round(d, 3),
                     "dyaw_deg": round(float(dyaw), 2)})
    ok = [r for r in rows if not r.get("missing")]
    summ = {"n": len(rows), "missing": len(rows) - len(ok),
            "dist_median": round(float(np.median(
                [r["dist_m"] for r in ok])), 3) if ok else None,
            "dist_max": round(float(np.max(
                [r["dist_m"] for r in ok])), 3) if ok else None,
            "dyaw_max": round(float(np.max(
                [r["dyaw_deg"] for r in ok])), 2) if ok else None,
            "rows": rows}
    print("trajectory", {k: summ[k] for k in
                         ("n", "missing", "dist_median", "dist_max",
                          "dyaw_max")}, flush=True)
    return summ


def frame_points_hi(run, index, max_depth=80.0):
    from da3_depth import CAMERAS, RIG, ground_range
    from da3_multiview import decode_carla_depth
    from geo_reproject import EGO_HALF
    fd = os.path.join(DATA_HI, run, f"frame_{index:06d}")
    all_pts, all_cols = [], []
    for name in CAMERAS:
        rgb = Image.open(os.path.join(fd, f"{name}.png")).convert("RGB")
        assert rgb.size == (1920, 1080), (run, index, name, rgb.size)
        depth_img = Image.open(os.path.join(
            fd, f"{name}_depth.png")).convert("RGB")
        assert depth_img.size == (960, 540), depth_img.size
        depth = decode_carla_depth(np.asarray(depth_img))
        h, w = depth.shape
        rgb_small = np.asarray(rgb.resize((w, h), Image.BILINEAR))
        _t, _theta, dirs = ground_range(name, w, h)
        valid = np.isfinite(depth) & (depth > 0.3) & (depth < max_depth)
        pts = (np.array(RIG[name]["pos"])[None, None, :]
               + dirs * depth[..., None])
        valid &= ~((np.abs(pts[..., 0]) < EGO_HALF[0] + 0.25)
                   & (np.abs(pts[..., 1]) < EGO_HALF[1] + 0.25)
                   & (pts[..., 2] < EGO_HALF[2]))
        all_pts.append(pts[valid].astype(np.float32))
        all_cols.append(rgb_small[valid])
    return np.concatenate(all_pts), np.concatenate(all_cols)


def load_gt_hi(run, index):
    return np.asarray(Image.open(os.path.join(
        DATA_HI, run, f"frame_{index:06d}", "gt.png"))
        .convert("RGB").resize((768, 432), Image.LANCZOS))


def gen_pairs():
    os.makedirs(PAIRS, exist_ok=True)
    import torch
    from geo_depth_head_color2 import HeadC, head_gaussians_c
    from geo_depth_common import finish_eval
    from geo_3dgs_render import build_gaussians, render_gsplat
    from geo_ego_separated import ego_pixel_mask
    from geo_gaussian_head import features as base_features
    from geo_gaussian_head2 import DinoFeaturizer, geom_features

    sel, per_run = frame_lists()
    print("sel", len(sel), "per_run", per_run, flush=True)
    traj = trajectory_check(sel)
    with open(os.path.join(BASE, "trajectory_check.json"), "w") as f:
        json.dump(traj, f, ensure_ascii=False, indent=1)
    done = {f[:-4] for f in os.listdir(PAIRS) if f.endswith(".npz")}
    todo = [(s, r, i) for s, r, i in sel
            if f"{s}_{r}_frame_{i:06d}" not in done]
    print("pairs total", len(sel), "todo", len(todo), flush=True)
    if not todo:
        return
    dino = DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    assert dino.ok
    import geo_depth_head_div as DIV
    train_list, _v, _p = DIV.train_frames()
    # PCA 기저는 기존과 같은 town10_sunset 앞 20장(기존 데이터 기준)
    dino.fit_pca_from_runs(
        "b-depth-data/town10_sunset",
        [i for r, i in train_list[:20] if r == "town10_sunset"])
    head = HeadC(torch, 32, offset_amp=0.15, color=True, color_amp=0.25)
    head.net.load_state_dict(torch.load(HEAD_W)); head.net.eval()
    ego_m = ego_pixel_mask()
    np.save(os.path.join(BASE, "ego_mask.npy"), ego_m)
    # DINO 점 특징은 기존 경로(b-depth-data) RGB를 읽는다. 같은 장면
    # 재수집이라 특징은 사실상 같고, 해상도 변수는 점군 쪽으로 분리된다.
    stats = []
    stats_path = os.path.join(BASE, "gen_stats.json")
    if os.path.exists(stats_path):
        stats = json.load(open(stats_path))
    torch.cuda.reset_peak_memory_stats()
    for n, (split, run, idx) in enumerate(todo):
        t0 = time.time()
        pts, cols = frame_points_hi(run, idx)
        n_raw = len(pts)
        g = build_gaussians(pts, cols, scale_mode="iso_dist",
                            opacity=0.15, dist_coef=0.009,
                            max_gaussians=1500000)
        base = base_features(g["means"], g["colors"] * 255, g["scales"])
        geom = geom_features(g["means"])
        draw = dino.transform(dino.point_features_raw(
            f"b-depth-data/{run}", idx, g["means"]))
        feat = np.concatenate([base, geom, draw], axis=1).astype(np.float32)
        item = {"run": run, "index": idx, "g": g, "feat": feat,
                "gt": load_gt_hi(run, idx)}
        gg = head_gaussians_c(item, "offset", head, torch)
        raw, _h, zbuf, alpha = render_gsplat(
            gg, alpha_threshold=0.05, normalize=True)
        final, _m, _c = finish_eval(raw, alpha < 0.05, item["gt"])
        hole, low = masks_from(alpha, zbuf, ego_m)
        np.savez_compressed(
            os.path.join(PAIRS, f"{split}_{run}_frame_{idx:06d}.npz"),
            inp=final, gt=item["gt"], alpha=alpha.astype(np.float16),
            hole=hole, low=low,
            zbuf=np.where(np.isfinite(zbuf), zbuf, 999).astype(np.float16))
        stats.append({"id": f"{split}_{run}_frame_{idx:06d}",
                      "points_raw": int(n_raw),
                      "gaussians": int(g["stats"]["gaussians"]),
                      "voxel": g["stats"]["voxel"],
                      "sec": round(time.time() - t0, 2)})
        if (n + 1) % 20 == 0 or n + 1 == len(todo):
            print("pairs done", n + 1, "/", len(todo),
                  "pts", n_raw, "gauss", g["stats"]["gaussians"],
                  "voxel", g["stats"]["voxel"],
                  "sec/frame", round(float(np.mean(
                      [s["sec"] for s in stats[-20:]])), 2), flush=True)
            with open(stats_path, "w") as f:
                json.dump(stats, f)
        del item, gg, feat
        torch.cuda.empty_cache()
    print("gen vram peak MiB",
          round(torch.cuda.max_memory_allocated() / 1048576), flush=True)


# ---------------- 학습/평가 ----------------

def load_pairs(split, base=BASE):
    pair_dir = os.path.join(base, "pairs")
    out = []
    for f in sorted(os.listdir(pair_dir)):
        if f.startswith(split + "_") and f.endswith(".npz"):
            d = np.load(os.path.join(pair_dir, f))
            out.append({k: d[k] for k in d.files} |
                       {"id": f[:-4], "key": f[len(split) + 1:-4]})
    return out


def load_pair_file(fname, base=BASE):
    d = np.load(os.path.join(base, "pairs", fname + ".npz"))
    return {k: d[k] for k in d.files}


def build_unet(torch, in_ch, amp, base=32):
    nn = torch.nn
    def blk(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout),
            nn.SiLU(), nn.Conv2d(cout, cout, 3, padding=1),
            nn.GroupNorm(8, cout), nn.SiLU())
    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1, self.e2 = blk(in_ch, base), blk(base, base * 2)
            self.e3, self.mid = blk(base * 2, base * 4), blk(base * 4, base * 4)
            self.d3 = blk(base * 8, base * 2)
            self.d2 = blk(base * 4, base)
            self.d1 = blk(base * 2, base)
            self.out = nn.Conv2d(base, 3, 3, padding=1)
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
            self.pool = nn.MaxPool2d(2)
            self.up = nn.Upsample(scale_factor=2, mode="bilinear",
                                  align_corners=False)
            self.amp = amp
        def forward(self, x):
            e1 = self.e1(x); e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2)); m = self.mid(self.pool(e3))
            d3 = self.d3(torch.cat([self.up(m), e3], 1))
            d2 = self.d2(torch.cat([self.up(d3), e2], 1))
            d1 = self.d1(torch.cat([self.up(d2), e1], 1))
            return torch.tanh(self.out(d1)) * self.amp
    return UNet().cuda()


def make_x(pair):
    chans = [pair["inp"].transpose(2, 0, 1).astype(np.float32) / 255.0,
             pair["hole"][None].astype(np.float32),
             np.clip(pair["alpha"].astype(np.float32), 0, 1)[None]]
    return np.concatenate(chans, 0)


class Data:
    def __init__(self, pairs):
        self.x = np.stack([make_x(p) for p in pairs])
        self.y = np.stack([p["gt"].transpose(2, 0, 1)
                           .astype(np.float32) / 255.0 for p in pairs])
        self.m = np.stack([p["hole"][None].astype(np.float32)
                           for p in pairs])


def composite(torch, model, x, m, ego_t):
    inp = x[:, :3]
    cand = (inp + model(x)).clamp(0, 1)
    md = torch.nn.functional.max_pool2d(m, 3, stride=1, padding=1)
    md = md * (1 - ego_t)
    return inp * (1 - md) + cand * md, md


def ssim_batch(torch, out, y):
    def blur(a):
        return torch.nn.functional.avg_pool2d(
            torch.nn.functional.pad(a, (5, 5, 5, 5), mode="replicate"),
            11, stride=1)
    a = out.mean(1, keepdim=True) * 255.0
    b = y.mean(1, keepdim=True) * 255.0
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = blur(a), blur(b)
    var_a = (blur(a * a) - mu_a ** 2).clamp(min=0)
    var_b = (blur(b * b) - mu_b ** 2).clamp(min=0)
    cov = blur(a * b) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    return (num / den).mean(dim=(1, 2, 3))


def ssim_map_np(img, gt):
    """그레이 SSIM 맵 (image_metrics와 같은 box window)."""
    def blur(a):
        p = np.pad(a, 5, mode="edge")
        c = np.cumsum(np.cumsum(p, 0), 1)
        c = np.pad(c, ((1, 0), (1, 0)))
        s = (c[11:, 11:] - c[:-11, 11:] - c[11:, :-11] + c[:-11, :-11])
        return s / 121.0
    a = img.mean(2).astype(np.float64)
    b = gt.mean(2).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = blur(a), blur(b)
    var_a = np.maximum(blur(a * a) - mu_a ** 2, 0)
    var_b = np.maximum(blur(b * b) - mu_b ** 2, 0)
    cov = blur(a * b) - mu_a * mu_b
    return ((2 * mu_a * mu_b + c1) * (2 * cov + c2) /
            ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)))


def val_ssim(torch, model, data, ego_t):
    model.eval(); vals = []
    with torch.no_grad():
        for i in range(0, len(data.x), 16):
            x = torch.tensor(data.x[i:i + 16]).cuda()
            y = torch.tensor(data.y[i:i + 16]).cuda()
            m = torch.tensor(data.m[i:i + 16]).cuda()
            out, _ = composite(torch, model, x, m, ego_t)
            vals.extend(ssim_batch(torch, out, y).cpu().tolist())
    model.train()
    return float(np.mean(vals))


def train_arm(torch, train_pairs, val_pairs, ego_t, seed=0, steps=6000):
    torch.manual_seed(seed)
    td, vd = Data(train_pairs), Data(val_pairs)
    print(ARM, "seed", seed, "train", len(td.x), "val", len(vd.x),
          "mask_frac", round(float(td.m.mean()), 4), flush=True)
    base_val = val_ssim(torch, build_unet(torch, 5, 0.25), vd, ego_t)
    model = build_unet(torch, 5, 0.25)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rng = np.random.default_rng(seed)
    tx = torch.tensor(td.x); ty = torch.tensor(td.y); tm = torch.tensor(td.m)
    best, best_state, hist = -1, None, []
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, steps + 1):
        idx = rng.integers(0, len(tx), 8)
        x, y, m = tx[idx].cuda(), ty[idx].cuda(), tm[idx].cuda()
        if rng.random() < 0.5:
            x, y, m = x.flip(-1), y.flip(-1), m.flip(-1)
        out, md = composite(torch, model, x, m, ego_t)
        denom = md.sum() * 3 + 1e-6
        l1 = ((out - y).abs() * md).sum() / denom
        gx = ((out[..., 1:] - out[..., :-1]) -
              (y[..., 1:] - y[..., :-1])).abs()
        gy = ((out[..., 1:, :] - out[..., :-1, :]) -
              (y[..., 1:, :] - y[..., :-1, :])).abs()
        edge = (gx * md[..., 1:]).sum() / (md[..., 1:].sum() * 3 + 1e-6) + \
               (gy * md[..., 1:, :]).sum() / (md[..., 1:, :].sum() * 3 + 1e-6)
        loss = l1 + 2.0 * edge
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sched.step()
        if step % 500 == 0 or step == steps:
            v = val_ssim(torch, model, vd, ego_t)
            hist.append({"step": step, "loss": round(float(loss), 5),
                         "val_ssim": round(v, 4)})
            print(ARM, "seed", seed, hist[-1], flush=True)
            if v > best:
                best = v
                best_state = {k: t.detach().cpu().clone()
                              for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(OUT, f"fill_{ARM}_seed{seed}.pt"))
    return model, {"val_head": round(base_val, 4),
                   "val_best": round(best, 4), "hist": hist,
                   "vram_peak_mib": round(
                       torch.cuda.max_memory_allocated() / 1048576)}


def predict(torch, model, pair, ego_m, ego_t):
    x = make_x(pair)
    with torch.no_grad():
        xt = torch.tensor(x[None]).cuda()
        mt = torch.tensor(pair["hole"][None, None].astype(np.float32)).cuda()
        out, md = composite(torch, model, xt, mt, ego_t)
    img = np.clip((out[0].cpu().numpy().transpose(1, 2, 0) * 255).round(),
                  0, 255).astype(np.uint8)
    m = md[0, 0].cpu().numpy() > 0.5
    img[~m] = pair["inp"][~m]
    assert np.array_equal(img[~m], pair["inp"][~m])
    assert np.array_equal(img[ego_m], pair["inp"][ego_m])
    return img


def region_ssim(img, gt, mask):
    if mask.sum() < 50:
        return None
    return round(float(ssim_map_np(img, gt)[mask].mean()), 4)


def evaluate(torch, model, ego_m, ego_t, save_img=False):
    from sdxl_lora_train import image_metrics
    splits = {"eval15": load_pairs("eval15"),
              "disp50": load_pairs("disp50"),
              "val29": load_pairs("val")}
    splits["clear9"] = [p for p in splits["eval15"]
                        if not p["key"].startswith("town10_rain")]
    splits["rain6"] = [p for p in splits["eval15"]
                       if p["key"].startswith("town10_rain")]
    result = {}
    for split, pairs in splits.items():
        rows = []
        for p in pairs:
            gt, head = p["gt"], p["inp"]
            img = predict(torch, model, p, ego_m, ego_t)
            z = p["zbuf"].astype(np.float32)
            far = np.isfinite(z) & (z >= 25) & (z < 200) & ~ego_m
            mid = np.isfinite(z) & (z >= 10) & (z < 25) & ~ego_m
            near = np.isfinite(z) & (z < 10) & ~ego_m
            holem = dilate_np(p["hole"], 1) & ~ego_m
            row = {"id": p["key"], "arms": {}, "coverage": {}}
            for name, im in (("head_hires", head), (ARM, img)):
                met = image_metrics(im, gt, gt); met.pop("ssim_bev")
                met["far_ssim"] = region_ssim(im, gt, far)
                met["mid_ssim"] = region_ssim(im, gt, mid)
                met["near_ssim"] = region_ssim(im, gt, near)
                met["hole_ssim"] = region_ssim(im, gt, holem)
                row["arms"][name] = met
            m = holem
            oimg = head.copy(); oimg[m] = gt[m]
            met = image_metrics(oimg, gt, gt); met.pop("ssim_bev")
            row["arms"]["oracle_hole"] = met
            cov = float((~p["hole"]).mean())
            row["coverage"]["head_hires"] = round(
                cov * (1 - float(ego_m.mean())) + float(ego_m.mean()), 4)
            row["far_frac"] = round(float(far.mean()), 4)
            row["hole_frac"] = round(float(holem.mean()), 4)
            if save_img and split in ("eval15", "disp50"):
                Image.fromarray(img).save(os.path.join(
                    OUT, f"{p['key']}_{ARM}.png"))
                Image.fromarray(head).save(os.path.join(
                    OUT, f"{p['key']}_head_hires.png"))
            rows.append(row)
        agg = {}
        for name in rows[0]["arms"]:
            agg[name] = {}
            for mm in ("ssim_gt", "psnr_gt", "edge_f1_gt",
                       "hist_corr_gt", "far_ssim", "mid_ssim",
                       "near_ssim", "hole_ssim"):
                vals = [r["arms"][name].get(mm) for r in rows]
                vals = [v for v in vals if v is not None]
                if vals:
                    agg[name][mm] = round(float(np.mean(vals)), 4)
            agg[name]["wins_vs_head"] = int(sum(
                1 for r in rows
                if r["arms"][name]["ssim_gt"]
                > r["arms"]["head_hires"]["ssim_gt"]))
            agg[name]["delta_vs_head"] = round(
                agg[name]["ssim_gt"] - agg["head_hires"]["ssim_gt"], 4)
            agg[name]["edge_retention_vs_head"] = round(
                agg[name]["edge_f1_gt"]
                / agg["head_hires"]["edge_f1_gt"], 4)
        agg["head_hires"]["coverage"] = round(float(np.mean(
            [r["coverage"]["head_hires"] for r in rows])), 4)
        result[split] = {"agg": agg, "rows": rows}
        print(split, json.dumps(agg), flush=True)
    return result


def baseline1280_far(ego_m):
    """기존 1280 본체/채움의 원경 SSIM (고해상도 z버퍼 마스크 공용)."""
    from sdxl_lora_train import image_metrics
    out = {}
    for split in ("eval15", "disp50"):
        rows = []
        for p in load_pairs(split):
            old = load_pair_file(f"{split}_{p['key']}", OLD_BASE)
            z = p["zbuf"].astype(np.float32)
            far = np.isfinite(z) & (z >= 25) & (z < 200) & ~ego_m
            holem = dilate_np(p["hole"], 1) & ~ego_m
            fill_path = os.path.join(
                BIG_BASE, "out", f"{p['key']}_hole_a25_big.png")
            fill = np.asarray(Image.open(fill_path).convert("RGB")) \
                if os.path.exists(fill_path) else None
            row = {"id": p["key"]}
            for name, im in (("head_1280", old["inp"]),
                             ("hole_a25_big_1280", fill)):
                if im is None:
                    continue
                met = image_metrics(im, old["gt"], old["gt"])
                met.pop("ssim_bev")
                met["far_ssim"] = region_ssim(im, old["gt"], far)
                met["hole_ssim"] = region_ssim(im, old["gt"], holem)
                row[name] = met
            rows.append(row)
        agg = {}
        for name in ("head_1280", "hole_a25_big_1280"):
            vals = [r[name] for r in rows if name in r]
            if vals:
                agg[name] = {mm: round(float(np.mean(
                    [v[mm] for v in vals if v.get(mm) is not None])), 4)
                    for mm in ("ssim_gt", "edge_f1_gt", "far_ssim",
                               "hole_ssim")}
        out[split] = {"agg": agg, "rows": rows}
        print("baseline1280", split, json.dumps(agg), flush=True)
    return out


def label(img, text):
    out = Image.fromarray(img).copy()
    d = ImageDraw.Draw(out)
    d.rectangle([0, 0, 8 + 7 * len(text), 20], fill=(0, 0, 0))
    d.text((4, 4), text, fill=(255, 255, 0))
    return np.asarray(out)


def make_media():
    rows = []
    for pid in REP:
        p = load_pair_file(f"eval15_{pid}")
        cells = []
        for im, tag in ((p["gt"], f"{pid} GT"),
                        (p["inp"], "head hires"),
                        (np.asarray(Image.open(os.path.join(
                            OUT, f"{pid}_{ARM}.png")).convert("RGB")),
                         ARM)):
            cells.append(label(np.asarray(Image.fromarray(im).resize(
                (512, 288), Image.LANCZOS)), tag))
        rows.append(np.hstack(cells))
    sheet = os.path.join(OUT, f"contact_{ARM}.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    frames = os.path.join(OUT, f"frames_{ARM}")
    os.makedirs(frames, exist_ok=True)
    for n, idx in enumerate(range(30, 80)):
        pid = f"town10_disp_frame_{idx:06d}"
        p = load_pair_file(f"disp50_{pid}")
        gt = np.asarray(Image.fromarray(p["gt"]).resize(
            (512, 288), Image.LANCZOS))
        im = np.asarray(Image.open(os.path.join(
            OUT, f"{pid}_{ARM}.png")).convert("RGB")
            .resize((512, 288), Image.LANCZOS))
        Image.fromarray(np.hstack([label(gt, f"GT {pid}"),
                                   label(im, f"{ARM} {pid}")])).save(
            os.path.join(frames, f"{n:03d}.png"))
    video = os.path.join(OUT, f"gt_vs_{ARM}.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(frames, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", video],
                   check=True, capture_output=True)
    return sheet, video


def collect_profiles():
    out = {}
    if os.path.isdir(DATA_HI):
        for run in sorted(os.listdir(DATA_HI)):
            pf = os.path.join(DATA_HI, run, "profile.json")
            if os.path.exists(pf):
                p = json.load(open(pf))
                out[run] = {"wall_s": round(p["wall_s"], 1),
                            "fps": round(p["effective_fps_wall"], 3),
                            "saved": p["saved_frames"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gen", "train"])
    ap.add_argument("--steps", type=int, default=6000)
    args = ap.parse_args()
    os.makedirs(BASE, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    if args.mode == "gen":
        t0 = time.time(); gen_pairs()
        print("gen sec", round(time.time() - t0, 1), flush=True)
        return
    import torch
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    ego_m = np.load(os.path.join(BASE, "ego_mask.npy"))
    ego_t = torch.tensor(ego_m[None, None].astype(np.float32)).cuda()
    train_pairs = load_pairs("train") + load_pairs("newtrain")
    val_pairs = load_pairs("val") + load_pairs("newval")
    print("train", len(train_pairs), "val", len(val_pairs), flush=True)
    seeds = {}
    for seed in (0, 1, 2):
        t0 = time.time()
        model, info = train_arm(torch, train_pairs, val_pairs, ego_t,
                                seed=seed, steps=args.steps)
        info["steps"] = args.steps
        info["train_sec"] = round(time.time() - t0, 1)
        p = val_pairs[0]
        predict(torch, model, p, ego_m, ego_t)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(20):
            predict(torch, model, p, ego_m, ego_t)
        torch.cuda.synchronize()
        info["infer_ms"] = round((time.time() - t0) / 20 * 1000, 1)
        result = evaluate(torch, model, ego_m, ego_t,
                          save_img=(seed == 0))
        seeds[str(seed)] = {"train": info,
                            "agg": {s: result[s]["agg"] for s in result},
                            "rows": {s: result[s]["rows"]
                                     for s in result}}
        print("seed", seed, "eval15", result["eval15"]["agg"][ARM],
              "infer_ms", info["infer_ms"], flush=True)
        del model; torch.cuda.empty_cache()
    media = make_media()
    agg0 = seeds["0"]["agg"]["eval15"]
    gate = bool(agg0[ARM]["delta_vs_head"] >= 0.01 and
                agg0[ARM]["edge_retention_vs_head"] >= 0.80 and
                agg0["head_hires"]["coverage"] >= 0.85)
    gen_stats = []
    gs = os.path.join(BASE, "gen_stats.json")
    if os.path.exists(gs):
        gen_stats = json.load(open(gs))
    summary = {"arm": ARM, "gate_vs_head_hires": gate,
               "data": {"train": len(train_pairs), "val": len(val_pairs),
                        "steps": args.steps},
               "seeds": seeds, "media": media,
               "baseline1280": baseline1280_far(ego_m),
               "collect_profiles": collect_profiles(),
               "gen_stats_agg": {
                   "n": len(gen_stats),
                   "points_raw_mean": round(float(np.mean(
                       [s["points_raw"] for s in gen_stats]))) if gen_stats else None,
                   "gaussians_mean": round(float(np.mean(
                       [s["gaussians"] for s in gen_stats]))) if gen_stats else None,
                   "sec_per_frame_mean": round(float(np.mean(
                       [s["sec"] for s in gen_stats])), 2) if gen_stats else None,
                   "voxel_values": sorted({str(s["voxel"])
                                           for s in gen_stats})}}
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print("GATE", gate, flush=True)
    print("DONE f-sub2-fill-hires", flush=True)


if __name__ == "__main__":
    main()
