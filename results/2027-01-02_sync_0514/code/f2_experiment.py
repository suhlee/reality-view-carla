import os
#!/usr/bin/env python3
"""F2안: 바로 전 생성 화면을 자차 움직임만큼 워핑해 다음 생성의
힌트/조건으로 주는 자기회귀 방식 (2026-12-30 Lee 지시).

팔:
- control: 이전 화면 없음 (기존 base768 생성 모델)
- warp_hint: 워핑한 이전 생성 화면 힌트 (학습+자기회귀 추론)
- prev_hint: 워핑 없는 이전 생성 화면 힌트 (학습+자기회귀 추론)
- reset10 / reset30: warp_hint 모델, 10/30프레임마다 힌트 초기화

관측 영역은 현재 기하 본체로 고정(구멍 마스크 안에서만 합성)하므로
이전 그림 오류가 관측 영역을 덮지 않는다. 깊이 본선 조건만 사용,
시맨틱·라이다·웨이포인트 없음.
학습 힌트는 base768 모델의 이전 프레임 생성 결과를 워핑한 것이다.
"""
import json, os, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
import f_list_experiment as F

BASE = "/mnt/data/f2-20261230"
OUT = os.path.join(BASE, "out")
STEPS = 1500


def warp_image(prev_img, prev_frame, run, prev_idx, cur_idx):
    """이전 생성 화면을 자차 움직임만큼 현재 화면으로 워핑."""
    from geo_ego_separated import ego_pixel_mask
    ego_m = ego_pixel_mask(768, 432)
    pos_p, basis_p, _ = F.pose_of(run, prev_idx)
    pos_c, basis_c, _ = F.pose_of(run, cur_idx)
    zbuf = prev_frame["zbuf"].astype(np.float32)
    pos, f, r, u, fx, _dirs = F.gt_rays(768, 432)
    us, vs = np.meshgrid(np.arange(768), np.arange(432))
    du = (us - 384.0) / fx
    dv = (216.0 - vs) / fx
    ray = f + du[..., None] * r + dv[..., None] * u
    depth = zbuf.copy()
    # 깊이 없는(구멍) 픽셀은 지면(z=0) 교차 깊이로 근사해
    # 생성된 지면 내용이 힌트로 옮겨지게 한다
    bad = ~np.isfinite(depth) | (depth <= 0.5)
    rz = ray[..., 2]
    ground_ok = bad & (rz < -0.05)
    t_ground = np.where(ground_ok, -pos[2] / np.where(rz == 0, -1, rz), 0)
    depth = np.where(ground_ok & (t_ground > 0.5) & (t_ground < 60),
                     t_ground, depth)
    valid = np.isfinite(depth) & (depth > 0.5) & (depth < 80) & ~ego_m
    pts_prev = pos + depth[..., None] * ray
    world_xy = pos_p + pts_prev[..., :2] @ basis_p.T
    cur_xy = (world_xy - pos_c) @ basis_c
    pts_cur = np.stack([cur_xy[..., 0], cur_xy[..., 1],
                        pts_prev[..., 2]], axis=-1)
    uu, vv, dep = F.project_points(pts_cur.reshape(-1, 3), 768, 432)
    iu = np.round(uu).astype(int).reshape(432, 768)
    iv = np.round(vv).astype(int).reshape(432, 768)
    dep = dep.reshape(432, 768)
    ok = valid & (dep > 0.5) & (iu >= 0) & (iu < 768) \
        & (iv >= 0) & (iv < 432)
    src = np.where(ok)
    order = np.argsort(-dep[src])
    hint = np.zeros((432, 768, 3), np.uint8)
    hint_valid = np.zeros((432, 768), bool)
    hint[iv[src][order], iu[src][order]] = \
        prev_img[src[0][order], src[1][order]]
    hint_valid[iv[src][order], iu[src][order]] = True
    return hint, hint_valid


def make_x_hint(frame, hint, hint_valid):
    inp = frame["inp"].transpose(2, 0, 1).astype(np.float32) / 255.0
    mask = frame["hole"][None].astype(np.float32)
    alpha = np.clip(frame["alpha"].astype(np.float32), 0, 1)[None]
    parts = [inp, mask, alpha,
             hint.transpose(2, 0, 1).astype(np.float32) / 255.0,
             hint_valid[None].astype(np.float32)]
    return np.concatenate(parts, 0)


def predict_hint(torch, model, frame, hint, hint_valid):
    x = make_x_hint(frame, hint, hint_valid)
    with torch.no_grad():
        xt = torch.tensor(x[None]).cuda()
        mt = torch.tensor(frame["hole"][None, None]
                          .astype(np.float32)).cuda()
        out, md = F.composite_t(torch, model, xt, mt)
    img = np.clip((out[0].cpu().numpy().transpose(1, 2, 0) * 255).round(),
                  0, 255).astype(np.uint8)
    m = md[0, 0].cpu().numpy() > 0.5
    img[~m] = frame["inp"][~m]
    from geo_ego_separated import composite_ego_opaque
    return composite_ego_opaque(img)


def load_model(torch, in_ch, path):
    model = F.build_unet(torch, in_ch).cuda()
    model.load_state_dict(torch.load(path))
    model.eval()
    return model


def train_hint(torch, arm, ids, base_model):
    """arm: warp_hint | prev_hint. 힌트 = base768 이전 생성 결과."""
    def build(id_list):
        data = []
        for fid_str in id_list:
            run, idx = fid_str.rsplit("_frame_", 1)
            idx = int(idx)
            frame = F.load_frame(fid_str, "768")
            p = F.prev_of(run, idx)
            if p is None:
                hint = np.zeros((432, 768, 3), np.uint8)
                hv = np.zeros((432, 768), bool)
            else:
                prev_frame = F.load_frame(F.fid(run, p), "768")
                prev_img = F.predict(torch, base_model, prev_frame,
                                     "base768")
                if arm == "warp_hint":
                    hint, hv = warp_image(prev_img, prev_frame, run, p, idx)
                else:
                    hint = prev_img
                    hv = np.ones((432, 768), bool)
            data.append((fid_str, frame, hint, hv))
        return data
    train_data = build(ids["train"])
    val_data = build(ids["val"])
    torch.manual_seed(0)
    model = F.build_unet(torch, 9).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3,
                            weight_decay=1e-4, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    rng = np.random.default_rng(0)
    best, best_state, hist = -1, None, []
    t0 = time.time()
    for step in range(1, STEPS + 1):
        sel = rng.integers(0, len(train_data), 2)
        xs, ys, ms = [], [], []
        for j in sel:
            _fid, frame, hint, hv = train_data[j]
            xs.append(make_x_hint(frame, hint, hv))
            ys.append(frame["gt"].transpose(2, 0, 1)
                      .astype(np.float32) / 255.0)
            ms.append(frame["hole"][None].astype(np.float32))
        x = torch.tensor(np.stack(xs)).cuda()
        y = torch.tensor(np.stack(ys)).cuda()
        m = torch.tensor(np.stack(ms)).cuda()
        if rng.random() < 0.5:
            x, y, m = x.flip(-1), y.flip(-1), m.flip(-1)
        out, md = F.composite_t(torch, model, x, m)
        denom = md.sum() * 3 + 1e-6
        l1 = ((out - y).abs() * md).sum() / denom
        gx = ((out[..., 1:] - out[..., :-1])
              - (y[..., 1:] - y[..., :-1])).abs()
        gy = ((out[..., 1:, :] - out[..., :-1, :])
              - (y[..., 1:, :] - y[..., :-1, :])).abs()
        edge = (gx * md[..., 1:]).sum() / (md[..., 1:].sum() * 3 + 1e-6) \
            + (gy * md[..., 1:, :]).sum() / (md[..., 1:, :].sum() * 3 + 1e-6)
        loss = l1 + 2.0 * edge
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sched.step()
        if step % 500 == 0 or step == STEPS:
            model.eval(); vals = []
            with torch.no_grad():
                for _fid, frame, hint, hv in val_data:
                    img = predict_hint(torch, model, frame, hint, hv)
                    vals.append(F.metrics(img, frame["gt"])["ssim_gt"])
            model.train()
            v = float(np.mean(vals))
            hist.append({"step": step, "loss": round(float(loss), 5),
                         "val_ssim768": round(v, 4)})
            print(arm, hist[-1], flush=True)
            if v > best:
                best = v
                best_state = {k: t.detach().cpu().clone()
                              for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    torch.save(best_state, os.path.join(OUT, f"{arm}.pt"))
    info = {"steps": STEPS, "val_best_ssim768": round(best, 4),
            "hist": hist, "train_sec": round(time.time() - t0, 1)}
    return model, info


def dilate(mask, r):
    out = mask.copy()
    for _ in range(r):
        m = out.copy()
        m[1:] |= out[:-1]; m[:-1] |= out[1:]
        m[:, 1:] |= out[:, :-1]; m[:, :-1] |= out[:, 1:]
        out = m
    return out


def boundary_mae(img, frame):
    hole = frame["hole"]
    dil = dilate(hole, 3)
    band = dil & ~hole
    if band.sum() < 10:
        return float("nan")
    return float(np.abs(img.astype(np.float32)
                        - frame["gt"].astype(np.float32))[band].mean())


def run_sequence(torch, arm, model, base_model, ids_disp, reset=None):
    """표시50 연속 자기회귀. reset=N이면 N프레임마다 힌트 초기화."""
    rows, imgs = [], []
    prev_img, prev_frame, prev_idx = None, None, None
    hint_cov = []
    for n, fid_str in enumerate(ids_disp):
        run, idx = fid_str.rsplit("_frame_", 1)
        idx = int(idx)
        frame = F.load_frame(fid_str, "768")
        if arm == "control" or prev_img is None \
                or (reset and n % reset == 0):
            if arm == "control":
                img = F.predict(torch, base_model, frame, "base768")
            else:
                hint = np.zeros((432, 768, 3), np.uint8)
                hv = np.zeros((432, 768), bool)
                img = predict_hint(torch, model, frame, hint, hv)
        else:
            if arm == "prev_hint":
                hint, hv = prev_img, np.ones((432, 768), bool)
            else:
                hint, hv = warp_image(prev_img, prev_frame, run,
                                      prev_idx, idx)
            hint_cov.append(float((hv & frame["hole"]).sum()
                                  / max(frame["hole"].sum(), 1)))
            img = predict_hint(torch, model, frame, hint, hv)
        m = F.metrics(img, frame["gt"])
        m["boundary_mae"] = round(boundary_mae(img, frame), 3)
        rows.append({"id": fid_str, "n": n, **m})
        imgs.append(img)
        prev_img, prev_frame, prev_idx = img, frame, idx
    return rows, imgs, hint_cov


def run_eval15(torch, arm, model, base_model, ids_eval):
    """대표15: 이전 프레임 base768 생성 → 힌트 1단계 자기회귀."""
    rows, imgs = [], []
    for fid_str in ids_eval:
        run, idx = fid_str.rsplit("_frame_", 1)
        idx = int(idx)
        frame = F.load_frame(fid_str, "768")
        if arm == "control":
            img = F.predict(torch, base_model, frame, "base768")
        else:
            p = F.prev_of(run, idx)
            if p is None:
                hint = np.zeros((432, 768, 3), np.uint8)
                hv = np.zeros((432, 768), bool)
            else:
                prev_frame = F.load_frame(F.fid(run, p), "768")
                prev_img = F.predict(torch, base_model, prev_frame,
                                     "base768")
                if arm == "prev_hint":
                    hint, hv = prev_img, np.ones((432, 768), bool)
                else:
                    hint, hv = warp_image(prev_img, prev_frame, run, p, idx)
            img = predict_hint(torch, model, frame, hint, hv)
        m = F.metrics(img, frame["gt"])
        m["boundary_mae"] = round(boundary_mae(img, frame), 3)
        rows.append({"id": fid_str, **m})
        imgs.append(img)
    return rows, imgs


def summarize(rows):
    ssims = np.array([r["ssim_gt"] for r in rows])
    slope = float(np.polyfit(np.arange(len(rows)), ssims, 1)[0]) \
        if len(rows) > 2 else 0.0
    return {
        "n": len(rows),
        "ssim": round(float(ssims.mean()), 4),
        "psnr": round(float(np.mean([r["psnr_gt"] for r in rows])), 4),
        "edge_f1": round(float(np.mean([r["edge_f1_gt"]
                                        for r in rows])), 4),
        "boundary_mae": round(float(np.nanmean(
            [r["boundary_mae"] for r in rows])), 3),
        "ssim_slope_per_frame": round(slope, 6),
        "ssim_first10": round(float(ssims[:10].mean()), 4),
        "ssim_last10": round(float(ssims[-10:].mean()), 4),
    }


def bg_motion(imgs, ids_disp):
    gts = [F.load_frame(f, "768")["gt"] for f in ids_disp]
    def mad(seq):
        return float(np.mean([np.abs(seq[i + 1].astype(np.float32)
                                     - seq[i].astype(np.float32)).mean()
                              for i in range(len(seq) - 1)]))
    return {"result_mad": round(mad(imgs), 3),
            "gt_mad": round(mad(gts), 3),
            "ratio": round(mad(imgs) / max(mad(gts), 1e-6), 4)}


def media(arm, eval_imgs, ids_eval, disp_imgs, ids_disp):
    rep = [0, 6, 13]
    sheet = Image.new("RGB", (512 * 2, 312 * len(rep)), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    for ri, i in enumerate(rep):
        gt = Image.fromarray(F.load_frame(ids_eval[i], "768")["gt"]) \
            .resize((512, 288))
        img = Image.fromarray(eval_imgs[i]).resize((512, 288))
        sheet.paste(gt, (0, ri * 312 + 24))
        sheet.paste(img, (512, ri * 312 + 24))
        d.text((6, ri * 312 + 5), f"GT {ids_eval[i]}", fill=(255, 255, 0))
        d.text((518, ri * 312 + 5), arm, fill=(255, 255, 0))
    contact = os.path.join(OUT, f"contact_{arm}.jpg")
    sheet.save(contact, quality=88)
    tmp = f"/tmp/f2_{arm}_frames"
    os.makedirs(tmp, exist_ok=True)
    for n, (fid_str, img) in enumerate(zip(ids_disp, disp_imgs)):
        gt = Image.fromarray(F.load_frame(fid_str, "768")["gt"]) \
            .resize((512, 288))
        canvas = Image.new("RGB", (1024, 288))
        canvas.paste(gt, (0, 0))
        canvas.paste(Image.fromarray(img).resize((512, 288)), (512, 0))
        dd = ImageDraw.Draw(canvas)
        dd.text((8, 6), "GT", fill=(255, 255, 0))
        dd.text((520, 6), arm, fill=(255, 255, 0))
        canvas.save(os.path.join(tmp, f"{n:04d}.png"))
    video = os.path.join(OUT, f"gt_vs_{arm}.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(tmp, "%04d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    video], capture_output=True)
    return contact, video



# ---------- 특징(feature map) 수준 워핑/융합 팔 ----------
def warp_grid(cur_frame, run, prev_idx, cur_idx, hw=(108, 192)):
    """현재 픽셀 -> 이전 화면 좌표 격자 (grid_sample용, 정규화)."""
    h, w = hw
    pos_p, basis_p, _ = F.pose_of(run, prev_idx)
    pos_c, basis_c, _ = F.pose_of(run, cur_idx)
    # 현재 프레임 깊이를 192x108로 축소
    zbuf = cur_frame["zbuf"].astype(np.float32)
    zsmall = np.asarray(Image.fromarray(
        np.where(np.isfinite(zbuf), zbuf, 0).astype(np.float32))
        .resize((w, h), Image.BILINEAR))
    pos, f, r, u, fx, _ = F.gt_rays(768, 432)
    fx_s = fx * w / 768.0
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    du = (us - w / 2.0) / fx_s
    dv = (h / 2.0 - vs) / fx_s
    ray = f + du[..., None] * r + dv[..., None] * u
    depth = zsmall.copy()
    bad = ~np.isfinite(depth) | (depth <= 0.5)
    rz = ray[..., 2]
    ground_ok = bad & (rz < -0.05)
    t_ground = np.where(ground_ok, -pos[2] / np.where(rz == 0, -1, rz), 0)
    depth = np.where(ground_ok & (t_ground > 0.5) & (t_ground < 60),
                     t_ground, depth)
    pts_cur = pos + depth[..., None] * ray
    world_xy = pos_c + pts_cur[..., :2] @ basis_c.T
    prev_xy = (world_xy - pos_p) @ basis_p
    pts_prev = np.stack([prev_xy[..., 0], prev_xy[..., 1],
                         pts_cur[..., 2]], axis=-1)
    uu, vv, dep = F.project_points(pts_prev.reshape(-1, 3), w, h)
    grid = np.stack([uu / max(w - 1, 1) * 2 - 1,
                     vv / max(h - 1, 1) * 2 - 1], axis=-1)
    valid = (dep > 0.5).reshape(h, w) & np.isfinite(depth) & (depth > 0.5)
    return grid.reshape(h, w, 2).astype(np.float32), valid


def build_feat_model(torch):
    nn = torch.nn
    base_unet = F.build_unet(torch, 5)
    class FeatModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.unet = base_unet
            self.prev_enc = nn.Sequential(
                nn.Conv2d(3, 32, 3, stride=2, padding=1),
                nn.GroupNorm(8, 32), nn.SiLU(),
                nn.Conv2d(32, 32, 3, stride=2, padding=1),
                nn.GroupNorm(8, 32), nn.SiLU())
            self.fuse = nn.Conv2d(64, 32, 1)
        def forward(self, x, prev_img, grid):
            # x: base5 432x768, prev_img: 3x432x768, grid: 108x192x2
            feat = self.prev_enc(prev_img)  # 32x108x192
            warped = nn.functional.grid_sample(
                feat, grid, align_corners=True,
                padding_mode="zeros")
            up = nn.functional.interpolate(
                warped, size=(216, 384), mode="bilinear",
                align_corners=False)
            # UNet 내부 e1(32ch,432x768) 뒤에 융합하는 대신
            # 입력 단계 융합: e1 특징을 직접 계산해 합친다
            e1 = self.unet.e1(x)
            e1_small = nn.functional.interpolate(
                e1, size=(216, 384), mode="bilinear",
                align_corners=False)
            fused = self.fuse(torch.cat([e1_small, up], 1))
            if getattr(self, "layer_inject", True):
                e1 = e1 + nn.functional.interpolate(
                    fused, size=(432, 768), mode="bilinear",
                    align_corners=False)
            e2 = self.unet.e2(self.unet.pool(e1))
            e3 = self.unet.e3(self.unet.pool(e2))
            mid = self.unet.mid(self.unet.pool(e3))
            d3 = self.unet.d3(torch.cat(
                [nn.functional.interpolate(mid, scale_factor=2,
                                           mode="bilinear",
                                           align_corners=False), e3], 1))
            d2 = self.unet.d2(torch.cat(
                [nn.functional.interpolate(d3, scale_factor=2,
                                           mode="bilinear",
                                           align_corners=False), e2], 1))
            d1 = self.unet.d1(torch.cat(
                [nn.functional.interpolate(d2, scale_factor=2,
                                           mode="bilinear",
                                           align_corners=False), e1], 1))
            return self.unet.out(d1)
    return FeatModel().cuda()


def predict_feat(torch, model, frame, prev_img, grid):
    x = make_x_hint(frame, np.zeros((432, 768, 3), np.uint8),
                    np.zeros((432, 768), bool))[:5]
    with torch.no_grad():
        xt = torch.tensor(x[None]).cuda()
        pt = torch.tensor(prev_img.transpose(2, 0, 1)[None]
                          .astype(np.float32) / 255.0).cuda()
        gt_ = torch.tensor(grid[None]).cuda()
        resid = model(xt, pt, gt_)
        inp = xt[:, :3]
        cand = (inp + resid).clamp(0, 1)
        mt = torch.tensor(frame["hole"][None, None]
                          .astype(np.float32)).cuda()
        md = torch.nn.functional.max_pool2d(mt, 3, stride=1, padding=1)
        out = inp * (1 - md) + cand * md
    img = np.clip((out[0].cpu().numpy().transpose(1, 2, 0) * 255).round(),
                  0, 255).astype(np.uint8)
    m = md[0, 0].cpu().numpy() > 0.5
    img[~m] = frame["inp"][~m]
    from geo_ego_separated import composite_ego_opaque
    return composite_ego_opaque(img)


def train_feat(torch, ids, base_model):
    def build(id_list):
        data = []
        for fid_str in id_list:
            run, idx = fid_str.rsplit("_frame_", 1)
            idx = int(idx)
            frame = F.load_frame(fid_str, "768")
            p = F.prev_of(run, idx)
            if p is None:
                prev_img = np.zeros((432, 768, 3), np.uint8)
                grid = np.zeros((108, 192, 2), np.float32)
            else:
                prev_frame = F.load_frame(F.fid(run, p), "768")
                prev_img = F.predict(torch, base_model, prev_frame,
                                     "base768")
                grid, _v = warp_grid(frame, run, p, idx)
            data.append((fid_str, frame, prev_img, grid))
        return data
    train_data = build(ids["train"])
    val_data = build(ids["val"])
    torch.manual_seed(0)
    model = build_feat_model(torch)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3,
                            weight_decay=1e-4, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    rng = np.random.default_rng(0)
    best, best_state, hist = -1, None, []
    t0 = time.time()
    for step in range(1, STEPS + 1):
        sel = rng.integers(0, len(train_data), 2)
        xs, ps, gs, ys, ms = [], [], [], [], []
        for j in sel:
            _fid, frame, prev_img, grid = train_data[j]
            xs.append(make_x_hint(
                frame, np.zeros((432, 768, 3), np.uint8),
                np.zeros((432, 768), bool))[:5])
            ps.append(prev_img.transpose(2, 0, 1)
                      .astype(np.float32) / 255.0)
            gs.append(grid)
            ys.append(frame["gt"].transpose(2, 0, 1)
                      .astype(np.float32) / 255.0)
            ms.append(frame["hole"][None].astype(np.float32))
        x = torch.tensor(np.stack(xs)).cuda()
        pv = torch.tensor(np.stack(ps)).cuda()
        gr = torch.tensor(np.stack(gs)).cuda()
        y = torch.tensor(np.stack(ys)).cuda()
        m = torch.tensor(np.stack(ms)).cuda()
        resid = model(x, pv, gr)
        inp = x[:, :3]
        cand = (inp + resid).clamp(0, 1)
        md = torch.nn.functional.max_pool2d(m, 3, stride=1, padding=1)
        out = inp * (1 - md) + cand * md
        denom = md.sum() * 3 + 1e-6
        l1 = ((out - y).abs() * md).sum() / denom
        gx = ((out[..., 1:] - out[..., :-1])
              - (y[..., 1:] - y[..., :-1])).abs()
        gy = ((out[..., 1:, :] - out[..., :-1, :])
              - (y[..., 1:, :] - y[..., :-1, :])).abs()
        edge = (gx * md[..., 1:]).sum() / (md[..., 1:].sum() * 3 + 1e-6) \
            + (gy * md[..., 1:, :]).sum() / (md[..., 1:, :].sum() * 3 + 1e-6)
        loss = l1 + 2.0 * edge
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sched.step()
        if step % 500 == 0 or step == STEPS:
            model.eval(); vals = []
            with torch.no_grad():
                for _fid, frame, prev_img, grid in val_data:
                    img = predict_feat(torch, model, frame, prev_img, grid)
                    vals.append(F.metrics(img, frame["gt"])["ssim_gt"])
            model.train()
            v = float(np.mean(vals))
            hist.append({"step": step, "loss": round(float(loss), 5),
                         "val_ssim768": round(v, 4)})
            print("feat_warp", hist[-1], flush=True)
            if v > best:
                best = v
                best_state = {k: t.detach().cpu().clone()
                              for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    torch.save(best_state, os.path.join(OUT, "feat_warp.pt"))
    return model, {"steps": STEPS, "val_best_ssim768": round(best, 4),
                   "hist": hist,
                   "train_sec": round(time.time() - t0, 1)}


def run_feat_sequence(torch, model, base_model, ids_disp):
    rows, imgs = [], []
    prev_img, prev_idx = None, None
    for n, fid_str in enumerate(ids_disp):
        run, idx = fid_str.rsplit("_frame_", 1)
        idx = int(idx)
        frame = F.load_frame(fid_str, "768")
        if prev_img is None:
            img = F.predict(torch, base_model, frame, "base768")
        else:
            grid, _v = warp_grid(frame, run, prev_idx, idx)
            img = predict_feat(torch, model, frame, prev_img, grid)
        m = F.metrics(img, frame["gt"])
        m["boundary_mae"] = round(boundary_mae(img, frame), 3)
        rows.append({"id": fid_str, "n": n, **m})
        imgs.append(img)
        prev_img, prev_idx = img, idx
    return rows, imgs


def run_feat_eval15(torch, model, base_model, ids_eval):
    rows, imgs = [], []
    for fid_str in ids_eval:
        run, idx = fid_str.rsplit("_frame_", 1)
        idx = int(idx)
        frame = F.load_frame(fid_str, "768")
        p = F.prev_of(run, idx)
        if p is None:
            img = F.predict(torch, base_model, frame, "base768")
        else:
            prev_frame = F.load_frame(F.fid(run, p), "768")
            prev_img = F.predict(torch, base_model, prev_frame, "base768")
            grid, _v = warp_grid(frame, run, p, idx)
            img = predict_feat(torch, model, frame, prev_img, grid)
        m = F.metrics(img, frame["gt"])
        m["boundary_mae"] = round(boundary_mae(img, frame), 3)
        rows.append({"id": fid_str, **m})
        imgs.append(img)
    return rows, imgs


# ---------- 동적/정적, 급회전·가속/직진 분리 평가 ----------
def ssim_map(img, gt):
    x = img.astype(np.float64) / 255.0
    y = gt.astype(np.float64) / 255.0
    def blur(a):
        k = 11
        pad = np.pad(a, ((k // 2, k // 2), (k // 2, k // 2), (0, 0)),
                     mode="edge")
        c = np.cumsum(np.cumsum(pad, 0), 1)
        c = np.pad(c, ((1, 0), (1, 0), (0, 0)))
        s = (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)
        return s
    mx, my = blur(x), blur(y)
    vx = np.maximum(blur(x * x) - mx * mx, 0)
    vy = np.maximum(blur(y * y) - my * my, 0)
    cxy = blur(x * y) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mx * my + c1) * (2 * cxy + c2)
         / ((mx * mx + my * my + c1) * (vx + vy + c2)))
    return s.mean(2)


def region_metrics(imgs, ids_disp):
    """동적(차량/보행자 시맨틱, 평가 전용 진단 마스크) vs 정적 배경."""
    dyn_ssim, sta_ssim, dyn_mad, sta_mad = [], [], [], []
    prev_img = prev_gt = prev_dyn = None
    for fid_str, img in zip(ids_disp, imgs):
        frame = F.load_frame(fid_str, "768")
        gt = frame["gt"]
        sem_path = f"/mnt/data/f-semantic-20261230/cache/{fid_str}_sem.npz"
        if os.path.exists(sem_path):
            d = np.load(sem_path)
            dyn = np.isin(d["sem_tag"],
                          [12, 13, 14, 15, 16, 17, 18, 19, 21]) \
                & d["sem_valid"]
        else:
            dyn = np.zeros((432, 768), bool)
        sm = ssim_map(img, gt)
        if dyn.sum() > 50:
            dyn_ssim.append(float(sm[dyn].mean()))
        sta_ssim.append(float(sm[~dyn].mean()))
        if prev_img is not None:
            dm = np.abs(img.astype(np.float32)
                        - prev_img.astype(np.float32)).mean(2)
            dg = np.abs(gt.astype(np.float32)
                        - prev_gt.astype(np.float32)).mean(2)
            both_dyn = dyn | prev_dyn
            if both_dyn.sum() > 50 and dg[both_dyn].mean() > 0.1:
                dyn_mad.append(float(dm[both_dyn].mean()
                                     / dg[both_dyn].mean()))
            if dg[~both_dyn].mean() > 0.1:
                sta_mad.append(float(dm[~both_dyn].mean()
                                     / dg[~both_dyn].mean()))
        prev_img, prev_gt, prev_dyn = img, gt, dyn
    return {
        "dynamic_ssim": round(float(np.mean(dyn_ssim)), 4)
        if dyn_ssim else None,
        "static_ssim": round(float(np.mean(sta_ssim)), 4),
        "dynamic_motion_ratio": round(float(np.mean(dyn_mad)), 4)
        if dyn_mad else None,
        "static_motion_ratio": round(float(np.mean(sta_mad)), 4)
        if sta_mad else None,
        "note": "dynamic mask from semantic GT, evaluation only",
    }


def segment_metrics(rows, ids_disp):
    """급회전/가속 구간 vs 직진 구간 분리 (자차 자세·속도 변화)."""
    scores = []
    prev = None
    for fid_str in ids_disp:
        run, idx = fid_str.rsplit("_frame_", 1)
        idx = int(idx)
        pos, basis, meta = F.pose_of(run, idx)
        vel = meta.get("ego_velocity") or meta.get("ego", {}).get("velocity", {})
        speed = float(np.hypot(vel.get("x", 0), vel.get("y", 0)))
        yaw = float(np.arctan2(basis[1, 0], basis[0, 0]))
        if prev is None:
            scores.append(0.0)
        else:
            dyaw = abs((yaw - prev[0] + np.pi) % (2 * np.pi) - np.pi)
            dvel = abs(speed - prev[1])
            scores.append(dyaw * 10.0 + dvel)
        prev = (yaw, speed)
    scores = np.array(scores)
    thr = float(np.median(scores[1:])) if len(scores) > 1 else 0.0
    ssims = np.array([r["ssim_gt"] for r in rows])
    turn = scores >= thr
    turn[0] = False
    return {
        "turn_accel_ssim": round(float(ssims[turn].mean()), 4)
        if turn.sum() else None,
        "turn_accel_n": int(turn.sum()),
        "straight_ssim": round(float(ssims[~turn].mean()), 4),
        "straight_n": int((~turn).sum()),
        "threshold": round(thr, 5),
    }



def predict_iter(torch, model, frame, hint, hint_valid, steps):
    """생성 스텝 축: 같은 모델을 구멍 안에서 반복 적용(요인 분리)."""
    cur = frame["inp"].copy()
    img = cur
    for _ in range(steps):
        f2 = dict(frame)
        f2["inp"] = cur
        if model is None:
            img = F.predict(torch, BASE_MODEL_REF[0], f2, "base768")
        else:
            img = predict_hint(torch, model, f2, hint, hint_valid)
        cur = img
    return img


BASE_MODEL_REF = [None]


def run_steps_sequence(torch, arm, model, base_model, ids_disp, steps):
    BASE_MODEL_REF[0] = base_model
    rows, imgs = [], []
    prev_img, prev_frame, prev_idx = None, None, None
    t0 = time.time()
    for n, fid_str in enumerate(ids_disp):
        run, idx = fid_str.rsplit("_frame_", 1)
        idx = int(idx)
        frame = F.load_frame(fid_str, "768")
        if arm.endswith("_control") or prev_img is None:
            hint = np.zeros((432, 768, 3), np.uint8)
            hv = np.zeros((432, 768), bool)
            img = predict_iter(torch, None, frame, hint, hv, steps)
        else:
            hint, hv = warp_image(prev_img, prev_frame, run,
                                  prev_idx, idx)
            img = predict_iter(torch, model, frame, hint, hv, steps)
        m = F.metrics(img, frame["gt"])
        m["boundary_mae"] = round(boundary_mae(img, frame), 3)
        rows.append({"id": fid_str, "n": n, **m})
        imgs.append(img)
        prev_img, prev_frame, prev_idx = img, frame, idx
    ms = (time.time() - t0) / max(len(ids_disp), 1) * 1000.0
    return rows, imgs, round(ms, 1)


def run_steps_eval15(torch, arm, model, base_model, ids_eval, steps):
    BASE_MODEL_REF[0] = base_model
    rows, imgs = [], []
    for fid_str in ids_eval:
        run, idx = fid_str.rsplit("_frame_", 1)
        idx = int(idx)
        frame = F.load_frame(fid_str, "768")
        if arm.endswith("_control"):
            hint = np.zeros((432, 768, 3), np.uint8)
            hv = np.zeros((432, 768), bool)
            img = predict_iter(torch, None, frame, hint, hv, steps)
        else:
            p = F.prev_of(run, idx)
            if p is None:
                hint = np.zeros((432, 768, 3), np.uint8)
                hv = np.zeros((432, 768), bool)
            else:
                prev_frame = F.load_frame(F.fid(run, p), "768")
                prev_img = F.predict(torch, base_model, prev_frame,
                                     "base768")
                hint, hv = warp_image(prev_img, prev_frame, run, p, idx)
            img = predict_iter(torch, model, frame, hint, hv, steps)
        m = F.metrics(img, frame["gt"])
        m["boundary_mae"] = round(boundary_mae(img, frame), 3)
        rows.append({"id": fid_str, **m})
        imgs.append(img)
    return rows, imgs



def run_noise_sequence(torch, model, base_model, ids_disp, alpha):
    """노이즈 혼합 비율 축: 워핑 힌트에 노이즈를 섞어 덧칠."""
    rng = np.random.default_rng(0)
    rows, imgs = [], []
    prev_img, prev_frame, prev_idx = None, None, None
    for n, fid_str in enumerate(ids_disp):
        run, idx = fid_str.rsplit("_frame_", 1)
        idx = int(idx)
        frame = F.load_frame(fid_str, "768")
        if prev_img is None:
            img = F.predict(torch, base_model, frame, "base768")
        else:
            hint, hv = warp_image(prev_img, prev_frame, run,
                                  prev_idx, idx)
            noise = rng.integers(0, 256, hint.shape, dtype=np.uint8)
            hint = np.clip((1 - alpha) * hint.astype(np.float32)
                           + alpha * noise.astype(np.float32),
                           0, 255).astype(np.uint8)
            img = predict_hint(torch, model, frame, hint, hv)
        m = F.metrics(img, frame["gt"])
        m["boundary_mae"] = round(boundary_mae(img, frame), 3)
        rows.append({"id": fid_str, "n": n, **m})
        imgs.append(img)
        prev_img, prev_frame, prev_idx = img, frame, idx
    return rows, imgs


def run_noise_eval15(torch, model, base_model, ids_eval, alpha):
    rng = np.random.default_rng(0)
    rows, imgs = [], []
    for fid_str in ids_eval:
        run, idx = fid_str.rsplit("_frame_", 1)
        idx = int(idx)
        frame = F.load_frame(fid_str, "768")
        p = F.prev_of(run, idx)
        if p is None:
            img = F.predict(torch, base_model, frame, "base768")
        else:
            prev_frame = F.load_frame(F.fid(run, p), "768")
            prev_img = F.predict(torch, base_model, prev_frame, "base768")
            hint, hv = warp_image(prev_img, prev_frame, run, p, idx)
            noise = rng.integers(0, 256, hint.shape, dtype=np.uint8)
            hint = np.clip((1 - alpha) * hint.astype(np.float32)
                           + alpha * noise.astype(np.float32),
                           0, 255).astype(np.uint8)
            img = predict_hint(torch, model, frame, hint, hv)
        m = F.metrics(img, frame["gt"])
        m["boundary_mae"] = round(boundary_mae(img, frame), 3)
        rows.append({"id": fid_str, **m})
        imgs.append(img)
    return rows, imgs



# ---------- SD1.5+LCM 후보 팔 ----------
SD15_DIR = os.path.expanduser("~/carla-work/sd15-lcm")
def load_sd15_lcm(torch):
    """SD1.5(CreativeML OpenRAIL-M) + LCM-LoRA(openrail++).
    상용 가능하나 사용 제한 조건이 있어 상용-클린 본선과는 분리해
    개인 연구 후보로만 평가한다. SD3 라이선스 게이트와는 별개."""
    from diffusers import (StableDiffusionInpaintPipeline,
                           LCMScheduler)
    os.environ.setdefault(
        "SSL_CERT_FILE",
        os.path.expanduser("~/carla-work/ca-bundle-lge.pem"))
    base = os.path.join(SD15_DIR, "stable-diffusion-v1-5")
    lora = os.path.join(SD15_DIR, "lcm-lora-sdv1-5")
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        base if os.path.isdir(base) else "sd-legacy/stable-diffusion-v1-5",
        torch_dtype=torch.float16, safety_checker=None)
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(
        lora if os.path.isdir(lora)
        else "latent-consistency/lcm-lora-sdv1-5")
    pipe.fuse_lora()
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_sdxl_inpaint(torch):
    from diffusers import StableDiffusionXLInpaintPipeline
    model=os.path.expanduser("~/carla-work/sdxl-base-1.0")
    pipe=StableDiffusionXLInpaintPipeline.from_pretrained(model, torch_dtype=torch.float16, variant="fp16")
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    return pipe

def sd15_predict(torch, pipe, frame, hint, hint_valid, steps=4):
    init = frame["inp"].copy()
    m = dilate(frame["hole"], 1) & hint_valid
    init[m] = hint[m]
    init_img = Image.fromarray(init).resize((512, 288))
    mask_img = Image.fromarray(
        (dilate(frame["hole"], 1) * 255).astype(np.uint8)).resize(
            (512, 288), Image.NEAREST)
    gen = torch.Generator("cuda").manual_seed(0)
    out = pipe(prompt="third person view of a car driving on a city "
                      "street, seen from behind and above, photorealistic",
               image=init_img, mask_image=mask_img,
               num_inference_steps=steps, guidance_scale=1.0,
               strength=0.9, generator=gen).images[0]
    gen_img = np.asarray(out.resize((768, 432))).astype(np.uint8)
    img = frame["inp"].copy()
    mm = dilate(frame["hole"], 1)
    img[mm] = gen_img[mm]
    from geo_ego_separated import composite_ego_opaque
    return composite_ego_opaque(img)


def run_sd15_sequence(torch, pipe, base_model, ids_disp):
    rows, imgs = [], []
    prev_img, prev_frame, prev_idx = None, None, None
    t0 = time.time()
    for n, fid_str in enumerate(ids_disp):
        run, idx = fid_str.rsplit("_frame_", 1)
        idx = int(idx)
        frame = F.load_frame(fid_str, "768")
        if prev_img is None:
            hint = frame["inp"]
            hv = np.ones((432, 768), bool)
        else:
            hint, hv = warp_image(prev_img, prev_frame, run,
                                  prev_idx, idx)
        img = sd15_predict(torch, pipe, frame, hint, hv)
        m = F.metrics(img, frame["gt"])
        m["boundary_mae"] = round(boundary_mae(img, frame), 3)
        rows.append({"id": fid_str, "n": n, **m})
        imgs.append(img)
        prev_img, prev_frame, prev_idx = img, frame, idx
    ms = (time.time() - t0) / max(len(ids_disp), 1) * 1000.0
    return rows, imgs, round(ms, 1)


def run_sd15_eval15(torch, pipe, base_model, ids_eval):
    rows, imgs = [], []
    for fid_str in ids_eval:
        run, idx = fid_str.rsplit("_frame_", 1)
        idx = int(idx)
        frame = F.load_frame(fid_str, "768")
        p = F.prev_of(run, idx)
        if p is None:
            hint, hv = frame["inp"], np.ones((432, 768), bool)
        else:
            prev_frame = F.load_frame(F.fid(run, p), "768")
            prev_img = F.predict(torch, base_model, prev_frame, "base768")
            hint, hv = warp_image(prev_img, prev_frame, run, p, idx)
        img = sd15_predict(torch, pipe, frame, hint, hv)
        m = F.metrics(img, frame["gt"])
        m["boundary_mae"] = round(boundary_mae(img, frame), 3)
        rows.append({"id": fid_str, **m})
        imgs.append(img)
    return rows, imgs



# ---------- 전용 인코더 융합 어댑터 팔 (큐 마지막) ----------
def _enc_block(torch, cin, cout=32):
    nn = torch.nn
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=2, padding=1),
        nn.GroupNorm(8, cout), nn.SiLU(),
        nn.Conv2d(cout, cout, 3, stride=2, padding=1),
        nn.GroupNorm(8, cout), nn.SiLU())


def build_adapter_model(torch, groups):
    """입력 종류별 전용 인코더 -> 중간층 융합.
    groups: {이름: 채널수}. 각 그룹을 전용 인코더로 108x192 특징으로
    변환한 뒤 합쳐 UNet e1 특징에 더한다."""
    nn = torch.nn
    base_unet = F.build_unet(torch, 5)
    class AdapterModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.unet = base_unet
            self.encoders = nn.ModuleDict(
                {name: _enc_block(torch, ch)
                 for name, ch in groups.items()})
            self.fuse = nn.Conv2d(32 * (len(groups) + 1), 32, 1)
            self.motion_mlp = nn.Sequential(
                nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 32))
        def forward(self, x, group_inputs, motion=None):
            e1 = self.unet.e1(x)  # 32x432x768
            e1_small = nn.functional.interpolate(
                e1, size=(108, 192), mode="bilinear",
                align_corners=False)
            feats = [e1_small]
            for name, enc in self.encoders.items():
                feats.append(enc(group_inputs[name]))
            fused = self.fuse(torch.cat(feats, 1))
            if motion is not None:
                fused = fused + self.motion_mlp(motion)[:, :, None, None]
            if getattr(self, "layer_inject", True):
                e1 = e1 + nn.functional.interpolate(
                    fused, size=(432, 768), mode="bilinear",
                    align_corners=False)
            e2 = self.unet.e2(self.unet.pool(e1))
            e3 = self.unet.e3(self.unet.pool(e2))
            mid = self.unet.mid(self.unet.pool(e3))
            d3 = self.unet.d3(torch.cat(
                [nn.functional.interpolate(mid, scale_factor=2,
                                           mode="bilinear",
                                           align_corners=False), e3], 1))
            d2 = self.unet.d2(torch.cat(
                [nn.functional.interpolate(d3, scale_factor=2,
                                           mode="bilinear",
                                           align_corners=False), e2], 1))
            d1 = self.unet.d1(torch.cat(
                [nn.functional.interpolate(d2, scale_factor=2,
                                           mode="bilinear",
                                           align_corners=False), e1], 1))
            return self.unet.out(d1)
    return AdapterModel().cuda()


def adapter_predict(torch, model, frame, group_inputs, motion=None):
    x = make_x_hint(frame, np.zeros((432, 768, 3), np.uint8),
                    np.zeros((432, 768), bool))[:5]
    if os.environ.get("HOLE_NOINTERP") == "1":
        x[:3] *= (1.0 - frame["hole"][None].astype(np.float32))
    with torch.no_grad():
        xt = torch.tensor(x[None]).cuda()
        gi = {k: torch.tensor(v[None]).cuda()
              for k, v in group_inputs.items()}
        mt_ = torch.tensor(motion[None]).cuda() \
            if motion is not None else None
        resid = model(xt, gi, mt_)
        inp = xt[:, :3]
        cand = (inp + resid).clamp(0, 1)
        mt = torch.tensor(frame["hole"][None, None]
                          .astype(np.float32)).cuda()
        md = torch.nn.functional.max_pool2d(mt, 3, stride=1, padding=1)
        out = inp * (1 - md) + cand * md
    img = np.clip((out[0].cpu().numpy().transpose(1, 2, 0) * 255).round(),
                  0, 255).astype(np.uint8)
    m = md[0, 0].cpu().numpy() > 0.5
    img[~m] = frame["inp"][~m]
    from geo_ego_separated import composite_ego_opaque
    return composite_ego_opaque(img)


def f_adapter_groups(fid_str, frame):
    """F 어댑터 입력 그룹. 인스턴스/액터 박스는 기존 수집에 없어
    시맨틱 차량 마스크를 액터 대리 입력으로 쓰고 명시한다."""
    run, idx = fid_str.rsplit("_frame_", 1)
    idx = int(idx)
    groups = {}
    groups["geometry"] = np.concatenate([
        frame["inp"].transpose(2, 0, 1).astype(np.float32) / 255.0,
        frame["hole"][None].astype(np.float32),
        np.clip(frame["alpha"].astype(np.float32), 0, 1)[None]], 0)
    zbuf = frame["zbuf"].astype(np.float32)
    depth_ch = np.where(np.isfinite(zbuf),
                        np.clip(zbuf / 40.0, 0, 1), 0)[None]
    groups["depth"] = depth_ch.astype(np.float32)
    sem_path = f"/mnt/data/f-semantic-20261230/cache/{fid_str}_sem.npz"
    if os.path.exists(sem_path):
        d = np.load(sem_path)
        tag, valid = d["sem_tag"], d["sem_valid"]
        sem = np.stack([
            np.isin(tag, [1, 24]) & valid,
            np.isin(tag, [2, 10, 25]) & valid,
            np.isin(tag, [12, 13, 14, 15, 16, 17, 18, 19, 21]) & valid,
            np.isin(tag, [3, 4, 5, 6, 7, 8, 9, 26, 28, 29]) & valid,
            valid]).astype(np.float32)
        actor = (np.isin(tag, [12, 13, 14, 15, 16, 17, 18, 19, 21])
                 & valid)[None].astype(np.float32)
    else:
        sem = np.zeros((5, 432, 768), np.float32)
        actor = np.zeros((1, 432, 768), np.float32)
    groups["semantic"] = sem
    groups["actor_proxy"] = actor
    # 지도/웨이포인트: 아틀라스 지도 + 미래 궤적 래스터 대리
    atlas = frame["atlas768"].transpose(2, 0, 1).astype(np.float32) / 255.0
    groups["map"] = np.concatenate(
        [atlas, frame["atlas768_valid"][None].astype(np.float32)], 0)
    return groups


def train_adapter(torch, arm, ids, base_model):
    if arm == "f_adapter":
        group_ch = {"geometry": 5, "depth": 1, "semantic": 5,
                    "actor_proxy": 1, "map": 4}
    else:
        group_ch = {"geometry": 5, "prev_hint": 4}
    def build(id_list):
        data = []
        for fid_str in id_list:
            run, idx = fid_str.rsplit("_frame_", 1)
            idx = int(idx)
            frame = F.load_frame(fid_str, "768")
            if arm == "f_adapter":
                groups = f_adapter_groups(fid_str, frame)
                motion = None
            else:
                p = F.prev_of(run, idx)
                if p is None:
                    hint = np.zeros((432, 768, 3), np.uint8)
                    hv = np.zeros((432, 768), bool)
                    motion = np.zeros(4, np.float32)
                else:
                    prev_frame = F.load_frame(F.fid(run, p), "768")
                    prev_img = F.predict(torch, base_model, prev_frame,
                                         "base768")
                    hint, hv = warp_image(prev_img, prev_frame, run,
                                          p, idx)
                    pos_p, basis_p, _ = F.pose_of(run, p)
                    pos_c, basis_c, _ = F.pose_of(run, idx)
                    delta = (pos_c - pos_p) @ basis_p
                    dyaw = float(np.arctan2(basis_c[1, 0], basis_c[0, 0])
                                 - np.arctan2(basis_p[1, 0],
                                              basis_p[0, 0]))
                    motion = np.array([delta[0] / 10.0, delta[1] / 10.0,
                                       np.sin(dyaw), np.cos(dyaw)],
                                      np.float32)
                groups = {
                    "geometry": np.concatenate([
                        frame["inp"].transpose(2, 0, 1)
                        .astype(np.float32) / 255.0,
                        frame["hole"][None].astype(np.float32),
                        np.clip(frame["alpha"].astype(np.float32),
                                0, 1)[None]], 0),
                    "prev_hint": np.concatenate([
                        hint.transpose(2, 0, 1).astype(np.float32) / 255.0,
                        hv[None].astype(np.float32)], 0),
                }
            data.append((fid_str, frame, groups, motion))
        return data
    train_data = build(ids["train"])
    val_data = build(ids["val"])
    torch.manual_seed(0)
    model = build_adapter_model(torch, group_ch)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3,
                            weight_decay=1e-4, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    rng = np.random.default_rng(0)
    best, best_state, hist = -1, None, []
    t0 = time.time()
    for step in range(1, STEPS + 1):
        sel = rng.integers(0, len(train_data), 2)
        losses = []
        opt.zero_grad(set_to_none=True)
        for j in sel:
            _fid, frame, groups, motion = train_data[j]
            x = make_x_hint(frame, np.zeros((432, 768, 3), np.uint8),
                            np.zeros((432, 768), bool))[:5]
            xt = torch.tensor(x[None]).cuda()
            gi = {k: torch.tensor(v[None]).cuda()
                  for k, v in groups.items()}
            mt_ = torch.tensor(motion[None]).cuda() \
                if motion is not None else None
            resid = model(xt, gi, mt_)
            inp = xt[:, :3]
            cand = (inp + resid).clamp(0, 1)
            mt = torch.tensor(frame["hole"][None, None]
                              .astype(np.float32)).cuda()
            md = torch.nn.functional.max_pool2d(mt, 3, stride=1,
                                                padding=1)
            out = inp * (1 - md) + cand * md
            y = torch.tensor(frame["gt"].transpose(2, 0, 1)[None]
                             .astype(np.float32) / 255.0).cuda()
            denom = md.sum() * 3 + 1e-6
            l1 = ((out - y).abs() * md).sum() / denom
            gx = ((out[..., 1:] - out[..., :-1])
                  - (y[..., 1:] - y[..., :-1])).abs()
            gy = ((out[..., 1:, :] - out[..., :-1, :])
                  - (y[..., 1:, :] - y[..., :-1, :])).abs()
            edge = (gx * md[..., 1:]).sum() / (md[..., 1:].sum() * 3 + 1e-6) \
                + (gy * md[..., 1:, :]).sum() / (md[..., 1:, :].sum() * 3 + 1e-6)
            loss = (l1 + 2.0 * edge) / len(sel)
            loss.backward()
            losses.append(float(loss))
        opt.step(); sched.step()
        if step % 500 == 0 or step == STEPS:
            model.eval(); vals = []
            with torch.no_grad():
                for _fid, frame, groups, motion in val_data:
                    img = adapter_predict(torch, model, frame, groups,
                                          motion)
                    vals.append(F.metrics(img, frame["gt"])["ssim_gt"])
            model.train()
            v = float(np.mean(vals))
            hist.append({"step": step,
                         "loss": round(float(np.mean(losses)), 5),
                         "val_ssim768": round(v, 4)})
            print(arm, hist[-1], flush=True)
            if v > best:
                best = v
                best_state = {k: t.detach().cpu().clone()
                              for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    torch.save(best_state, os.path.join(OUT, f"{arm}.pt"))
    return model, {"steps": STEPS, "val_best_ssim768": round(best, 4),
                   "hist": hist, "groups": group_ch,
                   "train_sec": round(time.time() - t0, 1)}


def adapter_eval(torch, arm, model, base_model, ids_eval, ids_disp):
    """대표15 + 표시50(연속) + 입력 제거/셔플 대조군(표시50)."""
    def groups_for(fid_str, frame, prev_img, prev_frame, prev_idx):
        run, idx = fid_str.rsplit("_frame_", 1)
        idx = int(idx)
        if arm == "f_adapter":
            return f_adapter_groups(fid_str, frame), None
        if prev_img is None:
            hint = np.zeros((432, 768, 3), np.uint8)
            hv = np.zeros((432, 768), bool)
            motion = np.zeros(4, np.float32)
        else:
            hint, hv = warp_image(prev_img, prev_frame, run,
                                  prev_idx, idx)
            pos_p, basis_p, _ = F.pose_of(run, prev_idx)
            pos_c, basis_c, _ = F.pose_of(run, idx)
            delta = (pos_c - pos_p) @ basis_p
            dyaw = float(np.arctan2(basis_c[1, 0], basis_c[0, 0])
                         - np.arctan2(basis_p[1, 0], basis_p[0, 0]))
            motion = np.array([delta[0] / 10.0, delta[1] / 10.0,
                               np.sin(dyaw), np.cos(dyaw)], np.float32)
        groups = {
            "geometry": np.concatenate([
                frame["inp"].transpose(2, 0, 1).astype(np.float32) / 255.0,
                frame["hole"][None].astype(np.float32),
                np.clip(frame["alpha"].astype(np.float32), 0, 1)[None]], 0),
            "prev_hint": np.concatenate([
                hint.transpose(2, 0, 1).astype(np.float32) / 255.0,
                hv[None].astype(np.float32)], 0),
        }
        return groups, motion
    erows, eimgs = [], []
    for fid_str in ids_eval:
        run, idx = fid_str.rsplit("_frame_", 1)
        idx = int(idx)
        frame = F.load_frame(fid_str, "768")
        p = F.prev_of(run, idx)
        if p is None or arm == "f_adapter":
            groups, motion = groups_for(fid_str, frame, None, None, None)
        else:
            prev_frame = F.load_frame(F.fid(run, p), "768")
            prev_img = F.predict(torch, base_model, prev_frame, "base768")
            groups, motion = groups_for(fid_str, frame, prev_img,
                                        prev_frame, p)
        img = adapter_predict(torch, model, frame, groups, motion)
        m = F.metrics(img, frame["gt"])
        m["boundary_mae"] = round(boundary_mae(img, frame), 3)
        erows.append({"id": fid_str, **m}); eimgs.append(img)
    def sequence(zero_group=None, shuffle_group=None):
        rows, imgs = [], []
        prev_img = prev_frame = prev_idx = None
        cached = []
        for fid_str in ids_disp:
            frame = F.load_frame(fid_str, "768")
            groups, motion = groups_for(fid_str, frame, prev_img,
                                        prev_frame, prev_idx)
            cached.append((fid_str, frame, groups, motion))
            # 셔플용 사전 계산은 아래에서 그룹만 교체
            prev_img = adapter_predict(torch, model, frame, groups, motion)
            prev_frame = frame
            prev_idx = int(fid_str.rsplit("_frame_", 1)[1])
        if zero_group or shuffle_group:
            rows, imgs = [], []
            for n, (fid_str, frame, groups, motion) in enumerate(cached):
                g2 = dict(groups)
                if zero_group:
                    g2[zero_group] = np.zeros_like(groups[zero_group])
                if shuffle_group:
                    src = cached[(n + 25) % len(cached)][2][shuffle_group]
                    g2[shuffle_group] = src
                img = adapter_predict(torch, model, frame, g2, motion)
                m = F.metrics(img, frame["gt"])
                m["boundary_mae"] = round(boundary_mae(img, frame), 3)
                rows.append({"id": fid_str, "n": n, **m})
                imgs.append(img)
            return rows, imgs
        rows, imgs = [], []
        prev_img = prev_frame = prev_idx = None
        for n, fid_str in enumerate(ids_disp):
            frame = F.load_frame(fid_str, "768")
            groups, motion = groups_for(fid_str, frame, prev_img,
                                        prev_frame, prev_idx)
            img = adapter_predict(torch, model, frame, groups, motion)
            m = F.metrics(img, frame["gt"])
            m["boundary_mae"] = round(boundary_mae(img, frame), 3)
            rows.append({"id": fid_str, "n": n, **m})
            imgs.append(img)
            prev_img, prev_frame = img, frame
            prev_idx = int(fid_str.rsplit("_frame_", 1)[1])
        return rows, imgs
    drows, dimgs = sequence()
    controls = {}
    group_names = list(f_adapter_groups(ids_disp[0],
                                        F.load_frame(ids_disp[0],
                                                     "768")).keys()) \
        if arm == "f_adapter" else ["prev_hint"]
    for gname in group_names:
        if gname == "geometry":
            continue
        zrows, _ = sequence(zero_group=gname)
        srows, _ = sequence(shuffle_group=gname)
        controls[gname] = {
            "zero_disp50_ssim": summarize(zrows)["ssim"],
            "shuffle_disp50_ssim": summarize(srows)["ssim"],
        }
    return erows, eimgs, drows, dimgs, controls


def main():
    os.makedirs(OUT, exist_ok=True)
    import torch
    sets = F.frame_sets()
    ids = {k: [F.fid(r, i) for r, i in v] for k, v in sets.items()}
    base_model = load_model(
        torch, 5, "/mnt/data/f-list-20261230/out/base768.pt")
    summary = {"definition": "F2 autoregressive warped previous "
                             "generated screen hint",
               "design_notes": [
                   "pixel reuse = warp_hint; latent/feature reuse = "
                   "feat_warp; compared separately",
                   "noise mixing ratio is a separate axis "
                   "(noise01/03/05_warp)",
                   "generation step count is a separate axis "
                   "(step2/step4 x warp/control factorial)",
                   "MeanFlow: reference architecture only, default "
                   "OFF in prior record; candidate for few-step "
                   "generation arm, not adopted in F2",
                   "video claims (few-step, overpainting, 36fps, "
                   "encoder 18Hz) are creator estimates, not Tesla "
                   "internal evidence; step count, pixel/latent "
                   "reuse, noise ratio, warping undisclosed",
                   "no 3DGS evidence found in the reviewed video",
                   "per-input-type encoders before fusion is the "
                   "default design principle; do not force RGB, "
                   "depth, semantic, waypoint, lidar, actor boxes "
                   "into one condition encoder",
               ],
               "arms": {}}
    for _prior in ("summary_before_pause.json", "summary.json"):
        _path = os.path.join(OUT, _prior)
        if os.path.exists(_path):
            try:
                _old = json.load(open(_path))
                for _arm, _val in _old.get("arms", {}).items():
                    summary["arms"].setdefault(_arm, _val)
            except Exception as _e:
                print(f"SUMMARY_MERGE_SKIP {_prior} {_e}", flush=True)
    def save():
        json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"),
                  ensure_ascii=False, indent=1)

    models = {"control": None}
    skip = set(os.environ.get("F2_SKIP", "").split(",")) - {""}
    _warp_path = os.path.join(OUT, "warp_hint.pt")
    if os.path.exists(_warp_path):
        models["warp_hint"] = load_model(torch, 9, _warp_path)
    # 대조군 먼저
    for arm in ("control", "warp_hint", "prev_hint",
                "feat_warp", "reset10", "reset30",
                "step2_warp", "step4_warp",
                "step2_control", "step4_control",
                "noise01_warp", "noise03_warp", "noise05_warp",
                "sd15_lcm", "sdxl_inpaint", "f_adapter", "f2_adapter"):
        if arm in skip:
            print(f"ARM_SKIP {arm}", flush=True)
            continue
        if arm in ("f_adapter", "f2_adapter"):
            model, info = train_adapter(torch, arm, ids, base_model)
            models[arm] = model
            summary["arms"][arm] = {"train": info}
        elif arm == "feat_warp":
            model, info = train_feat(torch, ids, base_model)
            models[arm] = model
            summary["arms"][arm] = {"train": info}
        elif arm in ("warp_hint", "prev_hint"):
            model, info = train_hint(torch, arm, ids, base_model)
            models[arm] = model
            summary["arms"][arm] = {"train": info}
        elif arm == "sdxl_inpaint":
            models[arm] = load_sdxl_inpaint(torch)
            summary["arms"][arm] = {"train": "SDXL base inpainting, same warp hint composite/steps/strength/guidance/resolution as sd15_lcm"}
        elif arm == "sd15_lcm":
            models[arm] = load_sd15_lcm(torch)
            summary["arms"][arm] = {
                "train": "SD1.5+LCM inpainting candidate, "
                         "warp hint composite"}
        elif arm.startswith("noise"):
            models[arm] = models["warp_hint"]
            summary["arms"][arm] = {
                "train": "warp_hint model, noise-mixed hint only",
                "noise_alpha": int(arm[5:7]) / 10.0}
        elif arm.startswith("step"):
            models[arm] = models["warp_hint"] \
                if arm.endswith("_warp") else None
            summary["arms"][arm] = {
                "train": "same model, iterative steps only",
                "steps": int(arm[4])}
        elif arm in ("reset10", "reset30"):
            models[arm] = models["warp_hint"]
            summary["arms"][arm] = {"train": "warp_hint model reused"}
        else:
            models[arm] = None
            summary["arms"][arm] = {"train": "base768 existing"}
        model = models[arm]
        eval_arm = "warp_hint" if arm in ("reset10", "reset30") else arm
        if arm in ("f_adapter", "f2_adapter"):
            erows, eimgs, drows, dimgs, controls = adapter_eval(
                torch, arm, model, base_model, ids["eval15"], ids["disp50"])
            cov = []
            summary["arms"][arm]["controls"] = controls
        elif arm in ("sd15_lcm", "sdxl_inpaint"):
            erows, eimgs = run_sd15_eval15(
                torch, model, base_model, ids["eval15"])
            drows, dimgs, infer_ms = run_sd15_sequence(
                torch, model, base_model, ids["disp50"])
            cov = []
            summary["arms"][arm]["infer_ms_per_frame"] = infer_ms
        elif arm.startswith("noise"):
            alpha = int(arm[5:7]) / 10.0
            erows, eimgs = run_noise_eval15(
                torch, model, base_model, ids["eval15"], alpha)
            drows, dimgs = run_noise_sequence(
                torch, model, base_model, ids["disp50"], alpha)
            cov = []
        elif arm.startswith("step"):
            steps = int(arm[4])
            erows, eimgs = run_steps_eval15(
                torch, arm, model, base_model, ids["eval15"], steps)
            drows, dimgs, infer_ms = run_steps_sequence(
                torch, arm, model, base_model, ids["disp50"], steps)
            cov = []
            summary["arms"][arm]["infer_ms_per_frame"] = infer_ms
        elif arm == "feat_warp":
            erows, eimgs = run_feat_eval15(torch, model, base_model,
                                           ids["eval15"])
            drows, dimgs = run_feat_sequence(torch, model, base_model,
                                             ids["disp50"])
            cov = []
        else:
            erows, eimgs = run_eval15(torch, eval_arm, model,
                                      base_model, ids["eval15"])
            reset = {"reset10": 10, "reset30": 30}.get(arm)
            drows, dimgs, cov = run_sequence(
                torch, eval_arm, model, base_model, ids["disp50"],
                reset=reset)
        contact, video = media(arm, eimgs, ids["eval15"], dimgs,
                               ids["disp50"])
        summary["arms"][arm].update({
            "eval15": summarize(erows),
            "disp50": summarize(drows),
            "disp50_bg_motion": bg_motion(dimgs, ids["disp50"]),
            "disp50_regions": region_metrics(dimgs, ids["disp50"]),
            "disp50_segments": segment_metrics(drows, ids["disp50"]),
            "hint_hole_cov_mean": round(float(np.mean(cov)), 4)
            if cov else None,
            "contact": contact, "video": video,
            "disp50_ssim_series": [r["ssim_gt"] for r in drows],
        })
        save()
        print(f"ARM_DONE {arm} eval15={summary['arms'][arm]['eval15']} "
              f"disp50={summary['arms'][arm]['disp50']} "
              f"motion={summary['arms'][arm]['disp50_bg_motion']}",
              flush=True)
    print("DONE f2", flush=True)


if __name__ == "__main__":
    main()
