#!/usr/bin/env python3
"""O2 Q5 learning correction + learned condition input (sub2, 2026-12-30).

Lee 14:12 KST: merge Q4 fix (condition as learned input channels, not lines
drawn on the picture, which leaked colour) into Q5 instead of a new Q.
Arm cond: residual UNet, input RGB + repair mask + hole + lod + edge + dist.
Arm ctrl: same UNet, RGB + repair mask only. cond-ctrl = condition gain.
Train: o2best clear 2-zone cache 600 (disjoint runs/zones from eval).
Eval: representative15 + display50 cache, never trained on.
Primary composite feather48_a30 preregistered; gate +0.01 vs input 0.6746,
edge retention >=80%, display50 no drop. Clear-only training is a stated
weakness for rain generalization.
"""
import json, os, subprocess, sys, time
import numpy as np
import cv2
from PIL import Image, ImageDraw

ROOT = "/mnt/hdd/suhlee/o2-flux-queue-20261230"
OUT = os.path.join(ROOT, "q5_learned_condition")
TRAIN_CACHE = "/mnt/hdd/suhlee/o2-best-clear2-30s-20261230/cache"
EVAL_CACHE = "/mnt/hdd/suhlee/o-sdxl-repair-20261228/cache"
os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
for p in ["/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",
          os.path.expanduser("~/carla-work"), os.path.join(ROOT, "code")]:
    sys.path.insert(0, p)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
STEPS = int(os.environ.get("Q5_STEPS", "4000"))
BS = 8
CROP = 256


def vram_free_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader"],
        text=True)
    return int(out.split()[0])


def guard():
    # wait (not exit) while another job fills VRAM; stop only our work
    waited = 0
    while vram_free_mib() < 6144:
        print("GUARD_WAIT free<6144MiB", waited, flush=True)
        time.sleep(60)
        waited += 60
        if waited > 3600:
            print("GUARD_STOP timeout", flush=True)
            raise SystemExit(124)


def features(d, cond):
    base, hole, lod = d["base_pre"], d["hole"].astype(bool), d["lod"]
    mask = cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    chans = [base[..., i].astype(np.float32) / 127.5 - 1 for i in range(3)]
    chans.append(mask.astype(np.float32))
    if cond:
        gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
        edge = cv2.Canny(gray, 60, 160).astype(np.float32) / 255.0
        dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        chans += [hole.astype(np.float32),
                  np.clip(lod / 3.0, 0, 1).astype(np.float32),
                  edge, np.clip(dist / 48.0, 0, 1).astype(np.float32)]
    x = np.stack(chans).astype(np.float32)
    y = (d["gt"].astype(np.float32) - base.astype(np.float32)) / 127.5
    y = np.moveaxis(y, -1, 0).astype(np.float32)
    return x, y, mask


def load_train(cond):
    files = sorted(f for f in os.listdir(TRAIN_CACHE) if f.endswith(".npz"))
    data = []
    for fn in files:
        d = np.load(os.path.join(TRAIN_CACHE, fn))
        data.append(features(d, cond))
    print("train", len(data), "cond", cond, flush=True)
    return data


def build_model(torch, in_ch, base=32):
    nn = torch.nn

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b),
                             nn.SiLU(), nn.Conv2d(b, b, 3, padding=1),
                             nn.GroupNorm(8, b), nn.SiLU())

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1 = block(in_ch, base)
            self.e2 = block(base, base * 2)
            self.e3 = block(base * 2, base * 4)
            self.e4 = block(base * 4, base * 8)
            self.pool = nn.MaxPool2d(2)
            self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
            self.d3 = block(base * 8, base * 4)
            self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
            self.d2 = block(base * 4, base * 2)
            self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
            self.d1 = block(base * 2, base)
            self.out = nn.Conv2d(base, 3, 1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def forward(self, x):
            e1 = self.e1(x)
            e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2))
            e4 = self.e4(self.pool(e3))
            d3 = self.d3(torch.cat([self.up3(e4), e3], 1))
            d2 = self.d2(torch.cat([self.up2(d3), e2], 1))
            d1 = self.d1(torch.cat([self.up1(d2), e1], 1))
            return self.out(d1)

    return UNet().cuda()


def train_arm(torch, cond, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = load_train(cond)
    model = build_model(torch, data[0][0].shape[0])
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    t0 = time.time()
    hist = []
    for step in range(1, STEPS + 1):
        if step % 200 == 1:
            guard()
        xs, ys, ws = [], [], []
        for _ in range(BS):
            x, y, mask = data[int(rng.integers(0, len(data)))]
            top = int(rng.integers(0, x.shape[1] - CROP + 1))
            left = int(rng.integers(0, x.shape[2] - CROP + 1))
            xc = x[:, top:top + CROP, left:left + CROP]
            yc = y[:, top:top + CROP, left:left + CROP]
            mc = mask[top:top + CROP, left:left + CROP]
            if rng.random() < 0.5:
                xc, yc, mc = xc[:, :, ::-1], yc[:, :, ::-1], mc[:, ::-1]
            xs.append(np.ascontiguousarray(xc))
            ys.append(np.ascontiguousarray(yc))
            ws.append(1.0 + 3.0 * mc.astype(np.float32))
        xb = torch.as_tensor(np.stack(xs), device="cuda")
        yb = torch.as_tensor(np.stack(ys), device="cuda")
        wb = torch.as_tensor(np.stack(ws), device="cuda")[:, None]
        pred = model(xb)
        loss = (wb * (pred - yb).abs()).mean() + \
            0.5 * (wb * (pred - yb) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == STEPS:
            row = {"step": step, "loss": round(float(loss.detach()), 5),
                   "sec": round(time.time() - t0, 1)}
            hist.append(row)
            print("cond" if cond else "ctrl", seed, row, flush=True)
    tag = f"{'cond' if cond else 'ctrl'}_s{seed}"
    torch.save({"state": model.state_dict(), "cond": cond, "seed": seed,
                "hist": hist}, os.path.join(OUT, f"{tag}.pt"))
    return model, tag, hist


def predict(torch, model, d, cond):
    x, _, mask = features(d, cond)
    # pad H 432 -> 448 for 3 poolings, crop back
    xp = np.pad(x, ((0, 0), (0, 16), (0, 0)), mode="edge")
    with torch.no_grad():
        r = model(torch.as_tensor(xp[None], device="cuda"))[0]
    r = r[:, :432].cpu().numpy()
    resid = np.moveaxis(r, 0, -1) * 127.5
    pre = np.clip(d["base_pre"].astype(np.float32) + resid, 0, 255)
    return pre.astype(np.uint8), mask


def label(im, t):
    im = im.copy()
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 8 + 7 * len(t), 18], fill=(0, 0, 0))
    dr.text((4, 3), t, fill=(255, 255, 0))
    return im


def evaluate(torch, models):
    from geo_depth_o_boundary_color import EVAL15, DISP, apply_ego, metrics
    from q1_freq_blend import SCENES
    summary = {"arms": {}, "input": {}}
    jobs = {"eval15": EVAL15, "disp50": DISP}
    best_frames = {}
    for set_name, job_list in jobs.items():
        rows_in = []
        rows = {}
        for run, idx in job_list:
            pid = f"{run}_frame_{idx:06d}"
            d = np.load(os.path.join(EVAL_CACHE, pid + ".npz"))
            hole, gt, base = d["hole"].astype(bool), d["gt"], d["base_pre"]
            inp = apply_ego(base)
            mi = metrics(inp, gt, hole)
            rows_in.append(mi)
            for tag, (model, cond) in models.items():
                pre, mask = predict(torch, model, d, cond)
                raw = apply_ego(pre)
                dm = cv2.distanceTransform(mask.astype(np.uint8),
                                           cv2.DIST_L2, 5)
                comps = {"fixed": mask.astype(np.float32),
                         "blend25": mask.astype(np.float32) * 0.25,
                         "feather48_a30": np.clip(dm / 48, 0, 1) * 0.30,
                         "core_a25": hole.astype(np.float32) * 0.25}
                for cname, a in comps.items():
                    img = np.clip(np.round(
                        inp.astype(np.float32) +
                        a[..., None] * (raw.astype(np.float32) -
                                        inp.astype(np.float32))),
                        0, 255).astype(np.uint8)
                    m = metrics(img, gt, hole)
                    rows.setdefault((tag, cname), []).append(m)
                    if set_name == "disp50" and cname == "feather48_a30":
                        best_frames.setdefault(tag, []).append((pid, gt, img))
                    if pid in SCENES and cname == "feather48_a30":
                        Image.fromarray(img).save(os.path.join(
                            OUT, "frames", f"{pid}_{tag}.png"))
            print(set_name, pid, flush=True)
        summary["input"][set_name] = {
            k: round(float(np.mean([r[k] for r in rows_in])), 4)
            for k in ("ssim_gt", "psnr_gt", "edge_f1_gt")}
        for (tag, cname), rs in rows.items():
            summary["arms"].setdefault(tag, {}).setdefault(set_name, {})[
                cname] = {k: round(float(np.mean([r[k] for r in rs])), 4)
                          for k in ("ssim_gt", "psnr_gt", "edge_f1_gt")}
        print(set_name, "input", summary["input"][set_name], flush=True)
        for tag in models:
            print(set_name, tag,
                  summary["arms"][tag][set_name]["feather48_a30"],
                  flush=True)
    # seed averages for primary composite
    for arm in ("cond", "ctrl", "lane"):
        if f"{arm}_s0" not in summary["arms"]:
            continue
        for set_name in jobs:
            vals = [summary["arms"][f"{arm}_s{s}"][set_name]
                    ["feather48_a30"]["ssim_gt"] for s in (0, 1)]
            summary.setdefault("seed_avg_primary", {}).setdefault(
                arm, {})[set_name] = round(float(np.mean(vals)), 4)
    # media: contact (SCENES) + disp50 video for first model primary
    media_tags = list(models)[:2]
    rows_img = []
    for pid in SCENES:
        d = np.load(os.path.join(EVAL_CACHE, pid + ".npz"))
        panels = [label(Image.fromarray(d["gt"]), "GT"),
                  label(Image.fromarray(apply_ego(d["base_pre"])), "input O")]
        for t in media_tags:
            panels.append(label(Image.open(os.path.join(
                OUT, "frames", f"{pid}_{t}.png")), t))
        row = Image.new("RGB", (sum(p.width for p in panels),
                                panels[0].height))
        x = 0
        for p in panels:
            row.paste(p, (x, 0))
            x += p.width
        rows_img.append(row)
    contact = Image.new("RGB", (rows_img[0].width,
                                sum(r.height for r in rows_img)))
    y = 0
    for r in rows_img:
        contact.paste(r, (0, y))
        y += r.height
    contact.resize((contact.width // 2, contact.height // 2)).save(
        os.path.join(OUT, "media_q5_contact.jpg"), quality=88)
    for i, (pid, gt, img) in enumerate(best_frames[media_tags[0]]):
        pair = Image.new("RGB", (gt.shape[1] * 2, gt.shape[0]))
        pair.paste(label(Image.fromarray(gt), "GT"), (0, 0))
        pair.paste(label(Image.fromarray(img), media_tags[0]),
                   (gt.shape[1], 0))
        pair.resize((1024, 288)).save(
            os.path.join(OUT, "frames", f"pair_q5_{i:03d}.png"))
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "10", "-pattern_type", "glob",
         "-i", os.path.join(OUT, "frames", "pair_q5_*.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "10",
         "-movflags", "+faststart",
         os.path.join(OUT, "media_q5_video.mp4")],
        check=False, capture_output=True)
    return summary


def main():
    import torch
    guard()
    t0 = time.time()
    models = {}
    hists = {}
    for cond in (True, False):
        for seed in (0, 1):
            tag = f"{'cond' if cond else 'ctrl'}_s{seed}"
            ckpt = os.path.join(OUT, f"{tag}.pt")
            if os.environ.get("Q5_RESUME") == "1" and os.path.isfile(ckpt):
                model = build_model(torch, 8 if cond else 4)
                saved = torch.load(ckpt, map_location="cuda")
                model.load_state_dict(saved["state"])
                hist = saved.get("hist", [])
                print("resume", tag, flush=True)
            else:
                model, tag, hist = train_arm(torch, cond, seed)
            model.eval()
            models[tag] = (model, cond)
            hists[tag] = hist
    summary = evaluate(torch, models)
    summary["hist"] = hists
    summary["steps"] = STEPS
    summary["elapsed_s"] = round(time.time() - t0, 1)
    summary["train"] = "o2best clear 2-zone 600, disjoint from eval"
    json.dump(summary, open(os.path.join(OUT, "summary_q5.json"), "w"),
              ensure_ascii=False, indent=1)
    print("Q5_DONE", json.dumps(summary["seed_avg_primary"]), flush=True)


if __name__ == "__main__":
    main()
