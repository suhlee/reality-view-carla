#!/usr/bin/env python3
"""T안 3단계 보강 하나씩 (2026-12-30 11:51-11:52 Lee 지시).

2단계 보강 전부 뒤에 순서대로:
  1 mask_unet       가리기 학습: 관측 영역을 무작위 직사각형으로 가리고
                    채우게 학습한 회귀 UNet (3단계 UNet 0.6803 보강)
  2 resid_diff_mask 잔차/부분 확산 + 조건 가리기 드롭아웃: 조화 채움에
                    노이즈를 얹은 지점(t0=200/400)에서 출발해 복원
                    (전역 확산 0.6542의 병목 대응)
  3 targetq_unet    정답 품질: 정답 관측 개수>=3만 감독, 비 표본 가중
                    0.5, 관측 유지 가중 축소 (중앙값 누적 재수집 없이
                    가능한 정답 정제 대리 팔임을 명시)
  4 dataexp_unet    데이터 확대: 홀드아웃 런까지 학습에 포함(평가 런은
                    여전히 분리) + 회전 증강
조건/평가/게이트는 3단계와 동일: 어안4 RGB+깊이만, 시맨틱 GT 금지,
아틀라스768, 대표15/맑음9/비6/표시50, base_harmonic 0.6863 대비
+0.01, 엣지 유지 80%, 표시50 하락 없음. VRAM 가드 여유<6,144MiB.
"""
import argparse, copy, json, math, os, subprocess, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
import cv2
import t_stage2_flux as T2
import t_stage1 as S
import t_stage3_unet as U
import t_stage3_diffusion as D

RES = 768
CFG = {}


def guard(torch):
    free, _ = torch.cuda.mem_get_info()
    if free < 6144 * 1024 * 1024:
        raise RuntimeError(f"VRAM guard free {free//2**20}MiB")


def load_cache():
    prep_dir = os.path.join(CFG["stage3_out"], "train_prep")
    cache, train_ids, hold_ids = {}, [], []
    for fn in sorted(os.listdir(prep_dir)):
        if not fn.endswith(".npz"):
            continue
        pid = fn[:-4]
        d = dict(np.load(os.path.join(prep_dir, fn)))
        (train_ids if str(d["split"]) == "train" else hold_ids).append(pid)
        x, harm = U.make_input(d["col_a"], d["obs_a"], d["cnt_a"],
                               bool(d["rain"]))
        cache[pid] = dict(x=x, harm=harm, col_t=d["col_t"],
                          obs_t=d["obs_t"], cnt_t=d["cnt_t"],
                          obs_a=d["obs_a"], rain=bool(d["rain"]))
    return cache, train_ids, hold_ids


def hide_rects(rng, shape, n_rect=(3, 7), size=(48, 256)):
    m = np.zeros(shape, bool)
    for _ in range(int(rng.integers(n_rect[0], n_rect[1] + 1))):
        h = int(rng.integers(size[0], size[1] + 1))
        w = int(rng.integers(size[0], size[1] + 1))
        y = int(rng.integers(0, RES - h + 1))
        x = int(rng.integers(0, RES - w + 1))
        m[y:y + h, x:x + w] = True
    return m


def train_unet(tag, cache, train_ids, hold_ids, steps=3000, bs=4, lr=2e-4,
               masking=False, targetq=False, rotate_aug=False, seed=0):
    import torch
    outp = os.path.join(CFG["out"], f"{tag}.pt")
    if os.path.isfile(outp):
        print(tag, "exists skip", flush=True)
        model = U.build_model(torch).to("cuda")
        model.load_state_dict(torch.load(outp, map_location="cuda")["model"])
        return model, {"resumed": True}
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = U.build_model(torch).to("cuda")
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    hist, t0 = [], time.time()

    def batch(ids):
        xs, ys, ws = [], [], []
        for pid in ids:
            c = cache[pid]
            x = c["x"].copy()
            yt = c["col_t"] / 255.0
            obs_t = c["obs_t"] & (c["cnt_t"] >= (3 if targetq else 1))
            w = np.zeros((RES, RES), np.float32)
            w[obs_t & ~c["obs_a"]] = 1.0
            w[obs_t & c["obs_a"]] = 0.05 if targetq else 0.15
            w[T2.EGO_M & obs_t] = 1.0
            if targetq and c["rain"]:
                w *= 0.5
            if masking:
                hide = hide_rects(rng, (RES, RES)) & c["obs_a"]
                # 가린 곳: 입력 색을 회색, 관측/개수 채널 0으로
                x[hide, :3] = 0.5
                x[hide, 3] = 0.0
                x[hide, 4] = 0.0
                w[hide & obs_t] = 1.0
            if rotate_aug:
                k = int(rng.integers(0, 4))
                if k:
                    x = np.rot90(x, k).copy(); yt = np.rot90(yt, k)
                    w = np.rot90(w, k)
                    # 좌표 채널(7=X,8=Y) 회전 반영
                    Xc, Yc = x[..., 7].copy(), x[..., 8].copy()
                    if k == 1:
                        x[..., 7], x[..., 8] = -Yc, Xc
                    elif k == 2:
                        x[..., 7], x[..., 8] = -Xc, -Yc
                    else:
                        x[..., 7], x[..., 8] = Yc, -Xc
            if rng.random() < 0.5:
                x, yt, w = x[:, ::-1].copy(), yt[:, ::-1], w[:, ::-1]
                x[..., 8] *= -1
            if rng.random() < 0.5:
                x, yt, w = x[::-1].copy(), yt[::-1], w[::-1]
                x[..., 7] *= -1
            xs.append(np.ascontiguousarray(x.transpose(2, 0, 1)))
            ys.append(np.ascontiguousarray(yt.transpose(2, 0, 1)))
            ws.append(np.ascontiguousarray(w[None]))
        return (torch.as_tensor(np.stack(xs), device="cuda"),
                torch.as_tensor(np.stack(ys), device="cuda"),
                torch.as_tensor(np.stack(ws), device="cuda"))

    model.train()
    for step in range(1, steps + 1):
        ids = [train_ids[i] for i in rng.integers(0, len(train_ids), bs)]
        x, y, w = batch(ids)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x)
            l1 = ((pred.float() - y).abs() * w).sum() / (w.sum() * 3)
            gx = (pred.float()[..., 1:] - pred.float()[..., :-1]
                  - (y[..., 1:] - y[..., :-1])).abs()
            gy = (pred.float()[..., 1:, :] - pred.float()[..., :-1, :]
                  - (y[..., 1:, :] - y[..., :-1, :])).abs()
            wx = torch.minimum(w[..., 1:], w[..., :-1])
            wy = torch.minimum(w[..., 1:, :], w[..., :-1, :])
            grad = (gx * wx).sum() / (wx.sum() * 3 + 1e-6) \
                + (gy * wy).sum() / (wy.sum() * 3 + 1e-6)
            loss = l1 + 0.5 * grad
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(0.999).add_(pm.detach(), alpha=0.001)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        if step % 250 == 0 or step == steps:
            guard(torch)
            row = {"step": step, "loss": round(float(loss.detach()), 5),
                   "sec": round(time.time() - t0, 1)}
            hist.append(row); print(tag, row, flush=True)
    torch.save({"model": ema.state_dict(), "hist": hist,
                "n_train": len(train_ids)}, outp)
    return ema, {"hist": hist, "n_train": len(train_ids)}


def predict_unet(model, prep):
    import torch
    U.CFG.update({"out": CFG["stage3_out"]})
    return U.predict_atlas(model, torch, prep)


def train_resid_diff(cache, train_ids, steps=8000, bs=8, lr=1e-4, crop=512):
    """부분 확산: 조건 가리기 드롭아웃으로 학습, 샘플링은 조화 채움+노이즈
    t0에서 출발 (전역 노이즈 출발 아님)."""
    import torch
    outp = os.path.join(CFG["out"], "resid_diff_mask.pt")
    ab = D.alpha_bars(torch).to("cuda")
    model = D.build_model(torch).to("cuda")
    if os.path.isfile(outp):
        print("resid_diff_mask exists skip", flush=True)
        model.load_state_dict(torch.load(outp, map_location="cuda")["model"])
        return model, ab, {"resumed": True}
    torch.manual_seed(0); np.random.seed(0)
    rng = np.random.default_rng(0)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    hist, t0 = [], time.time()
    model.train()
    for step in range(1, steps + 1):
        xs, ys, ws = [], [], []
        for _ in range(bs):
            pid = train_ids[int(rng.integers(0, len(train_ids)))]
            c = cache[pid]
            x = c["x"].copy(); x[..., :3] = x[..., :3] * 2 - 1
            obs_t = c["obs_t"] & (c["cnt_t"] >= 1)
            y = np.where(obs_t[..., None], c["col_t"], c["harm"]) / 255.0
            y = (y * 2 - 1).astype(np.float32)
            w = np.full((RES, RES), 0.05, np.float32)
            w[obs_t & c["obs_a"]] = 0.15
            w[obs_t & ~c["obs_a"]] = 1.0
            w[T2.EGO_M & obs_t] = 1.0
            # 조건 가리기 드롭아웃: 50% 표본에서 조건 일부를 가림
            if rng.random() < 0.5:
                hide = hide_rects(rng, (RES, RES))
                x[hide, :3] = 0.0
                x[hide, 3] = 0.0
                x[hide, 4] = 0.0
            y0 = int(rng.integers(0, RES - crop + 1))
            x0 = int(rng.integers(0, RES - crop + 1))
            x = x[y0:y0 + crop, x0:x0 + crop]
            y = y[y0:y0 + crop, x0:x0 + crop]
            w = w[y0:y0 + crop, x0:x0 + crop]
            if rng.random() < 0.5:
                x, y, w = x[:, ::-1].copy(), y[:, ::-1], w[:, ::-1]
                x[..., 8] *= -1
            xs.append(np.ascontiguousarray(x.transpose(2, 0, 1)))
            ys.append(np.ascontiguousarray(y.transpose(2, 0, 1)))
            ws.append(np.ascontiguousarray(w[None]))
        cond = torch.as_tensor(np.stack(xs), device="cuda")
        y = torch.as_tensor(np.stack(ys), device="cuda")
        w = torch.as_tensor(np.stack(ws), device="cuda")
        t_idx = torch.randint(0, D.T_DIFF, (bs,), device="cuda")
        a = ab[t_idx][:, None, None, None]
        eps = torch.randn_like(y)
        x_t = a.sqrt() * y + (1 - a).sqrt() * eps
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(torch.cat([x_t, cond], 1), t_idx).float()
        snr = a / (1 - a)
        w_snr = torch.minimum(snr, torch.full_like(snr, 5.0)) / snr
        loss = (w_snr * w * ((pred - eps) ** 2).mean(1, keepdim=True)
                ).sum() / w.sum()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(0.999).add_(pm.detach(), alpha=0.001)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        if step % 500 == 0 or step == steps:
            guard(torch)
            row = {"step": step, "loss": round(float(loss.detach()), 5),
                   "sec": round(time.time() - t0, 1)}
            hist.append(row); print("resid_diff_mask", row, flush=True)
    torch.save({"model": ema.state_dict(), "hist": hist}, outp)
    return ema, ab, {"hist": hist}


def sample_partial(model, ab, prep, t0=300, steps=20, seed=0):
    """조화 채움에 t0 노이즈를 얹어 DDIM 복원. 관측 고정 셀 유지."""
    import torch
    cond, harm = D.cond_of(prep)
    known, fixed = D.known_of(prep)
    dev = "cuda"
    cond_t = torch.as_tensor(cond[None], device=dev)
    harm_t = torch.as_tensor(
        (harm / 255.0 * 2 - 1).transpose(2, 0, 1)[None],
        device=dev, dtype=torch.float32)
    known_t = torch.as_tensor(
        (known / 255.0 * 2 - 1).transpose(2, 0, 1)[None],
        device=dev, dtype=torch.float32)
    km = torch.as_tensor(fixed[None, None], device=dev)
    g = torch.Generator(device=dev).manual_seed(seed)
    noise0 = torch.randn(1, 3, RES, RES, device=dev, generator=g)
    a0 = ab[t0]
    x = a0.sqrt() * harm_t + (1 - a0).sqrt() * noise0
    ts = np.linspace(t0, 0, steps).round().astype(int)
    model.eval()
    with torch.no_grad():
        for i, t in enumerate(ts):
            t_idx = torch.full((1,), int(t), device=dev, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                eps = model(torch.cat([x, cond_t], 1), t_idx).float()
            a_t = ab[t]
            x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)
            if i == len(ts) - 1:
                x = x0
            else:
                a_next = ab[ts[i + 1]]
                x = a_next.sqrt() * x0 + (1 - a_next).sqrt() * eps
                x = torch.where(km, a_next.sqrt() * known_t +
                                (1 - a_next).sqrt() * noise0, x)
        x = torch.where(km, known_t, x)
    return ((x[0].cpu().numpy().transpose(1, 2, 0) + 1) / 2 * 255.0), harm


def evaluate_preds(tag, pred_fn):
    """pred_fn(prep)->(pred_atlas, harm). 합성 변형 전부 평가."""
    T2.CFG.update({"out": CFG["stage2_out"]})
    jobs = S.EVAL15 + S.DISP
    rows, finals_all = [], {}
    infer = []
    for run, idx in jobs:
        pid = f"{run}_frame_{idx:06d}"
        prep = dict(np.load(os.path.join(CFG["stage2_out"], "prep",
                                         pid + ".npz")))
        gt = S.load_gt(run, idx)
        t0 = time.perf_counter()
        pred, harm = pred_fn(prep)
        infer.append(time.perf_counter() - t0)
        base_final = T2.apply_ego_fast(prep["base"].copy())
        arms = {"base_harmonic": S.metrics(base_final, gt, prep["hole"])}
        finals = {"base_harmonic": base_final}
        for name, atlas in U.composite(prep, pred, harm).items():
            nm = name.replace("unet_", f"{tag}_")
            img = S.apply_atlas(prep["base"], atlas, prep["gx"],
                                prep["gy"], prep["gvalid"])
            final = T2.apply_ego_fast(img)
            arms[nm] = S.metrics(final, gt, prep["hole"])
            finals[nm] = final
            if name == "unet_fixed":
                near = prep["gvalid"] & (np.hypot(prep["gx"], prep["gy"])
                                         <= 10.0)
                fn = T2.apply_ego_fast(S.apply_atlas(
                    prep["base"], atlas, prep["gx"], prep["gy"], near))
                arms[nm + "_near10"] = S.metrics(fn, gt, prep["hole"])
                fb = base_final if bool(prep["rain"]) else final
                arms[nm + "_rainfb"] = S.metrics(fb, gt, prep["hole"])
                finals[nm + "_rainfb"] = fb
        if pid in S.REP or run == "town10_disp":
            finals_all[pid] = (gt, finals)
        rows.append({"id": pid, "run": run, "index": idx,
                     "rain": bool(prep["rain"]), "arms": arms})
        print("eval", tag, pid,
              {k: v["ssim_gt"] for k, v in arms.items()
               if k.endswith(("_fixed", "_rainfb")) or
               k == "base_harmonic"}, flush=True)
    agg = T2.aggregate(rows)
    cand = {a: m for a, m in agg["eval15"]["arms"].items()
            if a != "base_harmonic"}
    best = max(cand, key=lambda a: cand[a]["ssim_gt"])
    media = make_media(tag, best, finals_all)
    return rows, agg, best, media, float(np.mean(infer))


def make_media(tag, best, finals_all):
    rows = []
    for pid in S.REP:
        gt, finals = finals_all[pid]
        cells = []
        for suffix, lab in (("gt", "GT"), ("base_harmonic", "base"),
                            (best, best)):
            im = gt if suffix == "gt" else finals[suffix]
            im = np.asarray(Image.fromarray(im).resize((512, 288),
                                                       Image.LANCZOS))
            cells.append(S.label(im, f"{pid} {lab}"))
        rows.append(np.hstack(cells))
    contact = os.path.join(CFG["out"], f"contact_{tag}.jpg")
    Image.fromarray(np.vstack(rows)).save(contact, quality=88)
    fdir = os.path.join(CFG["out"], f"frames_{tag}")
    os.makedirs(fdir, exist_ok=True)
    gt_seq, im_seq = [], []
    for n, (run, idx) in enumerate(S.DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt, finals = finals_all[pid]
        im = finals[best]
        gt_seq.append(gt.astype(np.float32))
        im_seq.append(im.astype(np.float32))
        pair = np.hstack([
            S.label(np.asarray(Image.fromarray(gt).resize((512, 288))), "GT"),
            S.label(np.asarray(Image.fromarray(im).resize((512, 288))), best)])
        Image.fromarray(pair).save(os.path.join(fdir, f"{n:03d}.png"))
    video = os.path.join(CFG["out"], f"gt_vs_{tag}.mp4")
    subprocess.run([CFG.get("ffmpeg") or "ffmpeg", "-y", "-framerate", "10",
                    "-i", os.path.join(fdir, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", video],
                   check=False, capture_output=True)

    def motion(seq):
        return float(np.mean([np.abs(seq[i + 1] - seq[i]).mean()
                              for i in range(len(seq) - 1)]))
    return {"contact": contact, "video": video, "best": best,
            "bg_motion_ratio": round(motion(im_seq) /
                                     max(motion(gt_seq), 1e-9), 4)}


def run_arm(tag, pred_fn, extra):
    rows, agg, best, media, infer = evaluate_preds(tag, pred_fn)
    summary = {"arm": tag, "best_eval15": best, "media": media,
               "infer_sec": round(infer, 3), "agg": agg, "rows": rows,
               **extra}
    path = os.path.join(CFG["out"], f"summary_{tag}.json")
    with open(path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    for k, v in agg.items():
        print(k, "base", v["arms"]["base_harmonic"]["ssim_gt"],
              "best", best, v["arms"].get(best, {}).get("ssim_gt"),
              flush=True)
    print("ARM DONE", tag, best, path, flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage2-out", required=True)
    ap.add_argument("--stage3-out", required=True)
    ap.add_argument("--ffmpeg", default="")
    ap.add_argument("--arm", default="all",
                    choices=("mask_unet", "resid_diff", "targetq",
                             "dataexp", "all"))
    args = ap.parse_args()
    CFG.update({"data": os.path.abspath(args.data),
                "code": os.path.abspath(args.code),
                "out": os.path.abspath(args.out),
                "stage2_out": os.path.abspath(args.stage2_out),
                "stage3_out": os.path.abspath(args.stage3_out),
                "ffmpeg": args.ffmpeg, "g_img": ""})
    S.CFG.update(CFG); T2.CFG.update(CFG)
    U.CFG.update({"out": CFG["stage3_out"],
                  "stage2_out": CFG["stage2_out"],
                  "data": CFG["data"], "code": CFG["code"]})
    os.makedirs(CFG["out"], exist_ok=True)
    cache, train_ids, hold_ids = load_cache()
    print("cache train", len(train_ids), "holdout", len(hold_ids),
          flush=True)
    summaries = {}
    if args.arm in ("mask_unet", "all"):
        model, info = train_unet("mask_unet", cache, train_ids, hold_ids,
                                 masking=True)
        summaries["mask_unet"] = run_arm(
            "mask_unet", lambda p: predict_unet(model, p), info)
        del model
        import torch; torch.cuda.empty_cache()
    if args.arm in ("resid_diff", "all"):
        model, ab, info = train_resid_diff(cache, train_ids)
        for t0 in (200, 400):
            tag = f"resid_diff_t{t0}"
            summaries[tag] = run_arm(
                tag, lambda p, t0=t0: sample_partial(model, ab, p, t0=t0),
                info)
        del model
        import torch; torch.cuda.empty_cache()
    if args.arm in ("targetq", "all"):
        model, info = train_unet("targetq_unet", cache, train_ids,
                                 hold_ids, targetq=True)
        summaries["targetq_unet"] = run_arm(
            "targetq_unet", lambda p: predict_unet(model, p), info)
        del model
        import torch; torch.cuda.empty_cache()
    if args.arm in ("dataexp", "all"):
        model, info = train_unet("dataexp_unet", cache,
                                 train_ids + hold_ids, hold_ids,
                                 rotate_aug=True)
        summaries["dataexp_unet"] = run_arm(
            "dataexp_unet", lambda p: predict_unet(model, p), info)
        del model
    with open(os.path.join(CFG["out"], "summary_stage3b.json"), "w") as f:
        json.dump({k: {"best_eval15": v["best_eval15"],
                       "agg": v["agg"], "media": v["media"]}
                   for k, v in summaries.items()}, f,
                  ensure_ascii=False, indent=1)
    print("STAGE3B ALL DONE", flush=True)


if __name__ == "__main__":
    main()
