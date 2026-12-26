#!/usr/bin/env python3
"""(깊이센서) 메인 디퓨전 없이 학습 복원 (2026-12-26).

헤드 본체 color025_edge4(SSIM 0.6240) 뒤에 작은 UNet 복원 모듈.
입력: 헤드 최종 화면 RGB + 마스크 + 알파(신뢰도). 출력 잔차,
합성은 마스크(1px 팽창) 안에서만, 밖은 바이트 동일.
학습: 헤드 학습 풀 546장 중 4장 간격 137장 쌍(헤드 렌더->GT),
검증은 헤드 held-out 29장. 손실 = 마스크 L1 + 마스크 엣지 그래디언트.
팔: hole(구멍만) / holelow(구멍+저신뢰). 디퓨전/SDXL 사용 없음.
평가: 대표15+표시50, f-depth-cache 마스크, 헤드와 쌍 비교.
게이트: ΔSSIM>=+0.01, 엣지 유지>=80%(헤드 대비), 커버리지>=0.85.
"""
import json, os, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
PAIRS = "/mnt/data/f-head-repair-pairs"
OUT = "/mnt/data/f-head-learned-repair-out"
CACHE = "/mnt/data/f-depth-cache"
HEAD_IMG = "/mnt/data/geo-head-color2-out/img"
HEAD_W = "/mnt/data/geo-head-color2-out/color025_edge4.pt"


def gen_pairs():
    os.makedirs(PAIRS, exist_ok=True)
    done = {f[:-4] for f in os.listdir(PAIRS) if f.endswith(".npz")}
    import torch
    import geo_depth_head as H
    import geo_depth_head_div as DIV
    from geo_depth_head_color2 import HeadC, head_gaussians_c
    from geo_depth_common import finish_eval
    from geo_3dgs_render import render_gsplat
    from geo_ego_separated import ego_pixel_mask
    from geo_reproject import dilate
    from geo_gaussian_head2 import DinoFeaturizer
    train_list, val_list, per_run = DIV.train_frames()
    sel = [("train", f) for f in train_list[::4]] + \
          [("val", f) for f in val_list]
    todo = [(s, r, i) for s, (r, i) in sel
            if f"{s}_{r}_frame_{i:06d}" not in done]
    print("pairs total", len(sel), "todo", len(todo), per_run, flush=True)
    if not todo:
        return
    dino = DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    if dino.ok:
        dino.fit_pca_from_runs(
            "b-depth-data/town10_sunset",
            [i for r, i in train_list[:20] if r == "town10_sunset"])
    head = HeadC(torch, 32, offset_amp=0.15, color=True, color_amp=0.25)
    head.net.load_state_dict(torch.load(HEAD_W)); head.net.eval()
    ego_m = ego_pixel_mask()
    for n in range(0, len(todo), 20):
        chunk = todo[n:n + 20]
        items = H.collect([(r, i) for _, r, i in chunk], dino, "pairs")
        for (split, run, idx), item in zip(chunk, items):
            g = head_gaussians_c(item, "offset", head, torch)
            raw, _h, zbuf, alpha = render_gsplat(
                g, alpha_threshold=0.05, normalize=True)
            final, _m, _c = finish_eval(raw, alpha < 0.05, item["gt"])
            hole = (alpha < 0.05) & ~ego_m
            z = np.nan_to_num(np.where(np.isfinite(zbuf), zbuf, np.nan))
            edge = (np.abs(np.gradient(z, axis=1)) +
                    np.abs(np.gradient(z, axis=0))) > 1.5
            low1 = (((alpha >= 0.05) & (alpha < 0.5)) |
                    dilate(edge, 1)) & ~hole & ~ego_m
            np.savez_compressed(
                os.path.join(PAIRS, f"{split}_{run}_frame_{idx:06d}.npz"),
                inp=final, gt=item["gt"], alpha=alpha.astype(np.float16),
                hole=hole, low1=low1)
        print("pairs done", min(n + 20, len(todo)), "/", len(todo),
              flush=True)
        del items
        torch.cuda.empty_cache()


def load_pairs(split):
    out = []
    for f in sorted(os.listdir(PAIRS)):
        if f.startswith(split + "_") and f.endswith(".npz"):
            d = np.load(os.path.join(PAIRS, f))
            out.append({k: d[k] for k in d.files} | {"id": f[:-4]})
    return out


def build_unet(torch, base=32):
    nn = torch.nn
    def blk(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout),
            nn.SiLU(), nn.Conv2d(cout, cout, 3, padding=1),
            nn.GroupNorm(8, cout), nn.SiLU())
    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1, self.e2 = blk(5, base), blk(base, base * 2)
            self.e3, self.mid = blk(base * 2, base * 4), blk(base * 4, base * 4)
            self.d3 = blk(base * 8, base * 2)
            self.d2 = blk(base * 4, base)
            self.d1 = blk(base * 2, base)
            self.out = nn.Conv2d(base, 3, 3, padding=1)
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
            self.pool = nn.MaxPool2d(2)
            self.up = nn.Upsample(scale_factor=2, mode="bilinear",
                                  align_corners=False)
        def forward(self, x):
            e1 = self.e1(x); e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2)); m = self.mid(self.pool(e3))
            d3 = self.d3(torch.cat([self.up(m), e3], 1))
            d2 = self.d2(torch.cat([self.up(d3), e2], 1))
            d1 = self.d1(torch.cat([self.up(d2), e1], 1))
            return torch.tanh(self.out(d1)) * 0.5
    return UNet().cuda()


def dilate_t(torch, m):
    return torch.nn.functional.max_pool2d(m, 3, stride=1, padding=1)


def to_tensor(torch, pairs, arm, size=(512, 288)):
    xs, ys, ms = [], [], []
    for p in pairs:
        mask = p["hole"] if arm == "hole" else (p["hole"] | p["low1"])
        inp = np.asarray(Image.fromarray(p["inp"]).resize(size, Image.LANCZOS))
        gt = np.asarray(Image.fromarray(p["gt"]).resize(size, Image.LANCZOS))
        alpha = np.asarray(Image.fromarray(
            (np.clip(p["alpha"].astype(np.float32), 0, 1) * 255)
            .astype(np.uint8)).resize(size, Image.BILINEAR),
            dtype=np.float32) / 255.0
        m = np.asarray(Image.fromarray((mask * 255).astype(np.uint8))
                       .resize(size, Image.NEAREST), dtype=np.float32) / 255.0
        x = np.concatenate([inp.transpose(2, 0, 1).astype(np.float32) / 255.0,
                            m[None], alpha[None]], 0)
        xs.append(x); ys.append(gt.transpose(2, 0, 1).astype(np.float32) / 255.0)
        ms.append(m[None])
    return (torch.tensor(np.stack(xs)), torch.tensor(np.stack(ys)),
            torch.tensor(np.stack(ms)))


def composite(torch, model, x, m):
    inp = x[:, :3]
    cand = (inp + model(x)).clamp(0, 1)
    md = dilate_t(torch, m)
    return inp * (1 - md) + cand * md, md


def val_ssim(torch, model, vx, vy, vm):
    from sdxl_lora_train import image_metrics
    model.eval(); vals = []
    with torch.no_grad():
        for i in range(0, len(vx), 8):
            x = vx[i:i + 8].cuda(); m = vm[i:i + 8].cuda()
            out, _ = composite(torch, model, x, m)
            for j in range(len(x)):
                img = (out[j].cpu().numpy().transpose(1, 2, 0) * 255)
                gt = (vy[i + j].numpy().transpose(1, 2, 0) * 255)
                vals.append(image_metrics(img.astype(np.uint8),
                                          gt.astype(np.uint8),
                                          gt.astype(np.uint8))["ssim_gt"])
    model.train()
    return float(np.mean(vals))


def train_arm(torch, arm, train_pairs, val_pairs, steps=4000):
    torch.manual_seed(0)
    tx, ty, tm = to_tensor(torch, train_pairs, arm)
    vx, vy, vm = to_tensor(torch, val_pairs, arm)
    print(arm, "train", len(tx), "val", len(vx),
          "mask_frac", round(float(tm.mean()), 4), flush=True)
    base_val = val_ssim(torch, build_unet(torch), vx, vy, vm)
    print(arm, "val head(identity)", round(base_val, 4), flush=True)
    model = build_unet(torch)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rng = np.random.default_rng(0)
    best, best_state, hist = -1, None, []
    for step in range(1, steps + 1):
        idx = rng.integers(0, len(tx), 4)
        x, y, m = tx[idx].cuda(), ty[idx].cuda(), tm[idx].cuda()
        if rng.random() < 0.5:
            x, y, m = x.flip(-1), y.flip(-1), m.flip(-1)
        out, md = composite(torch, model, x, m)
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
            v = val_ssim(torch, model, vx, vy, vm)
            hist.append({"step": step, "loss": round(float(loss), 5),
                         "val_ssim": round(v, 4)})
            print(arm, hist[-1], flush=True)
            if v > best:
                best = v
                best_state = {k: t.detach().cpu().clone()
                              for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(OUT, f"repair_{arm}.pt"))
    return model, {"val_head": round(base_val, 4), "val_best": round(best, 4),
                   "hist": hist}


def predict(torch, model, head_img, mask, alpha):
    x = np.concatenate([
        head_img.transpose(2, 0, 1).astype(np.float32) / 255.0,
        mask[None].astype(np.float32),
        np.clip(alpha.astype(np.float32), 0, 1)[None]], 0)
    with torch.no_grad():
        xt = torch.tensor(x[None]).cuda()
        mt = torch.tensor(mask[None, None].astype(np.float32)).cuda()
        out, md = composite(torch, model, xt, mt)
    img = (out[0].cpu().numpy().transpose(1, 2, 0) * 255).round()
    img = np.clip(img, 0, 255).astype(np.uint8)
    m = md[0, 0].cpu().numpy() > 0.5
    img[~m] = head_img[~m]  # 마스크 밖 바이트 동일 보장
    assert np.array_equal(img[~m], head_img[~m])
    return img


def evaluate(torch, models):
    from geo_ego_separated import composite_ego_opaque
    from geo_reproject import dilate
    from sdxl_lora_train import image_metrics
    ids = sorted(f[:-4] for f in os.listdir(CACHE) if f.endswith(".npz"))
    splits = {"eval15": [i for i in ids if "town10_disp" not in i],
              "disp50": [i for i in ids if "town10_disp" in i]}
    result = {}
    for split, sids in splits.items():
        rows = []
        for pid in sids:
            d = np.load(os.path.join(CACHE, pid + ".npz"))
            gt, hole, low1, alpha = d["gt"], d["hole"], d["low1"], d["alpha"]
            head = np.asarray(Image.open(os.path.join(
                HEAD_IMG, pid + "_color025_edge4.png")).convert("RGB"))
            row = {"id": pid, "run": pid.rsplit("_frame_", 1)[0], "arms": {}}
            met = image_metrics(head, gt, gt); met.pop("ssim_bev")
            row["arms"]["head"] = met
            for arm, mask in (("hole", hole), ("holelow", hole | low1)):
                img = predict(torch, models[arm], head, mask, alpha)
                final = composite_ego_opaque(img)
                met = image_metrics(final, gt, gt); met.pop("ssim_bev")
                met["mask_frac"] = round(float(dilate(mask, 1).mean()), 4)
                row["arms"][f"repair_{arm}"] = met
                Image.fromarray(final).save(os.path.join(
                    OUT, f"{pid}_repair_{arm}.png"))
                m = dilate(mask, 1)
                oimg = head.copy(); oimg[m] = gt[m]
                met = image_metrics(composite_ego_opaque(oimg), gt, gt)
                met.pop("ssim_bev")
                row["arms"][f"oracle_{arm}"] = met
            rows.append(row)
            print(split, pid,
                  {k: v["ssim_gt"] for k, v in row["arms"].items()},
                  flush=True)
        agg = {}
        for name in rows[0]["arms"]:
            agg[name] = {m: round(float(np.mean(
                [r["arms"][name][m] for r in rows])), 4)
                for m in ("ssim_gt", "psnr_gt", "edge_f1_gt", "hist_corr_gt")}
            agg[name]["wins_vs_head"] = int(sum(
                1 for r in rows
                if r["arms"][name]["ssim_gt"] > r["arms"]["head"]["ssim_gt"]))
            agg[name]["delta_vs_head"] = round(
                agg[name]["ssim_gt"] - agg["head"]["ssim_gt"], 4)
            agg[name]["edge_retention_vs_head"] = round(
                agg[name]["edge_f1_gt"] / agg["head"]["edge_f1_gt"], 4)
        result[split] = {"agg": agg, "rows": rows}
    return result


def label(img, text):
    out = Image.fromarray(img).copy()
    d = ImageDraw.Draw(out)
    d.rectangle([0, 0, 8 + 7 * len(text), 20], fill=(0, 0, 0))
    d.text((4, 4), text, fill=(255, 255, 0))
    return np.asarray(out)


def make_media(primary):
    rep = ["town15_clear_frame_000010", "town15_clear_frame_000124",
           "town10_rain_frame_000064", "town10_rain_frame_000121",
           "town12_clear_frame_000034", "town12_cloudy_frame_000199"]
    rows = []
    for pid in rep:
        gt = np.asarray(Image.open(os.path.join(
            HEAD_IMG, pid + "_gt.png")).convert("RGB")
            .resize((512, 288), Image.LANCZOS))
        head = np.asarray(Image.open(os.path.join(
            HEAD_IMG, pid + "_color025_edge4.png")).convert("RGB")
            .resize((512, 288), Image.LANCZOS))
        rep_img = np.asarray(Image.open(os.path.join(
            OUT, f"{pid}_{primary}.png")).convert("RGB")
            .resize((512, 288), Image.LANCZOS))
        rows.append(np.hstack([label(gt, f"{pid} GT"),
                               label(head, "head 0.6240"),
                               label(rep_img, primary)]))
    sheet = os.path.join(OUT, "contact_sheet.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    frames = os.path.join(OUT, "frames")
    os.makedirs(frames, exist_ok=True)
    for n, idx in enumerate(range(30, 80)):
        pid = f"town10_disp_frame_{idx:06d}"
        gt = np.asarray(Image.open(os.path.join(
            HEAD_IMG, pid + "_gt.png")).convert("RGB")
            .resize((512, 288), Image.LANCZOS))
        im = np.asarray(Image.open(os.path.join(
            OUT, f"{pid}_{primary}.png")).convert("RGB")
            .resize((512, 288), Image.LANCZOS))
        Image.fromarray(np.hstack([label(gt, f"GT {pid}"),
                                   label(im, f"{primary} {pid}")])).save(
            os.path.join(frames, f"{n:03d}.png"))
    video = os.path.join(OUT, f"gt_vs_{primary}.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(frames, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18", video],
                   check=True, capture_output=True)
    return sheet, video


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    gen_pairs()
    print("pairs sec", round(time.time() - t0, 1), flush=True)
    import torch
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    train_pairs, val_pairs = load_pairs("train"), load_pairs("val")
    print("loaded train", len(train_pairs), "val", len(val_pairs), flush=True)
    models, train_info = {}, {}
    for arm in ("hole", "holelow"):
        t0 = time.time()
        models[arm], train_info[arm] = train_arm(
            torch, arm, train_pairs, val_pairs)
        train_info[arm]["train_sec"] = round(time.time() - t0, 1)
        # 추론 속도 실측 (768x432, 워밍업 후 20회)
        p = val_pairs[0]
        mask = p["hole"] if arm == "hole" else (p["hole"] | p["low1"])
        predict(torch, models[arm], p["inp"], mask, p["alpha"])
        t0 = time.time()
        for _ in range(20):
            predict(torch, models[arm], p["inp"], mask, p["alpha"])
        train_info[arm]["infer_ms"] = round((time.time() - t0) / 20 * 1000, 1)
        print(arm, train_info[arm], flush=True)
    result = evaluate(torch, models)
    agg = result["eval15"]["agg"]
    primary = max(("repair_hole", "repair_holelow"),
                  key=lambda a: agg[a]["ssim_gt"])
    gate = {a: bool(agg[a]["delta_vs_head"] >= 0.01 and
                    agg[a]["edge_retention_vs_head"] >= 0.80)
            for a in ("repair_hole", "repair_holelow")}
    sheet, video = make_media(primary)
    summary = {"primary": primary, "gate_vs_head": gate,
               "coverage_head": 0.921, "train": train_info,
               "eval15": result["eval15"], "disp50": result["disp50"],
               "media": [sheet, video]}
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print("PRIMARY", primary, "gate", gate, flush=True)
    print(json.dumps({s: result[s]["agg"] for s in result}, indent=1))
    print("DONE f-head-learned-repair", flush=True)


if __name__ == "__main__":
    main()
