#!/usr/bin/env python3
"""T안 3단계: 학습형 아틀라스 완성 (회귀 UNet) (2026-12-30 Lee 지시).

입력: 과거8장 누적 관측 아틀라스768(+-15m) 조화 채움 + 관측 마스크 +
log 개수 + 비 플래그 + 자차 마스크 + 좌표/거리.
정답: 같은 런 전후 프레임(위치 오프셋 -40..+40, 4간격 21장) 지면점
누적 아틀라스. 어안4 RGB+깊이센서만 사용, 시맨틱 GT·GT 화면 미사용
(자기지도). 학습 런은 평가 런(town15_clear/town10_rain/town10_clear/
town12_clear/town12_cloudy/town10_disp)과 완전 분리, 홀드아웃 런 2개
별도. 평가는 2단계 prep 캐시 재사용, base_harmonic 같은 데이터 기준,
게이트 대표15 +0.01, 엣지 유지 80%, 표시50 하락 없음.
VRAM: 시작 사용<=48,943MiB는 실행 스크립트 확인, 학습 중 여유
<6,144MiB면 자기 중단. 삭제 없음, 체크포인트 재개 가능.
"""
import argparse, json, math, os, subprocess, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
import cv2
import t_stage2_flux as T2  # CUDA_VISIBLE_DEVICES=0 먼저 (S가 ""로 덮지 않게)
import t_stage1 as S

RES = 768
TRAIN_RUNS = ["big_town10_clear_s20", "big_town10_cloudy_s40",
              "big_town12_clear_s150", "big_town12_cloudy_s200",
              "more_town10_clear_s80", "more_town10_clear_s140",
              "more_town10_cloudy_s20", "more_town10_cloudy_s100",
              "more_town12_clear_s10", "more_town12_clear_s220",
              "more_town12_cloudy_s80",
              "clear6_town15_s0", "clear6_town15_s500",
              "clear6_town12_s100", "clear6_town12_s3000",
              "clear6_town10_s14", "clear6_town10_s44",
              "row30_town15_clear", "row30_town12_clear",
              "row30_town12_cloudy", "row30_town10_rain",
              "town10_rain_tr", "town12_rain_tr",
              "town10_sunset", "town12_sunset", "town10_cloudy"]
HOLDOUT_RUNS = ["more_town12_clear_s350", "row30_town10_rain_b"]
EVAL_RUNS = {"town15_clear", "town10_rain", "town10_clear",
             "town12_clear", "town12_cloudy", "town10_disp"}
assert not (set(TRAIN_RUNS) & EVAL_RUNS)
assert not (set(HOLDOUT_RUNS) & EVAL_RUNS)
CFG = {}


def frame_indices(run):
    d = os.path.join(CFG["data"], run)
    return sorted(int(x.split("_")[1]) for x in os.listdir(d)
                  if x.startswith("frame_"))


def select_frames():
    """런당 균등 간격 프레임. 학습 10장/런, 홀드아웃 12장/런.
    전후 누적 여유가 있도록 양끝 45위치 제외."""
    jobs = []
    for run, per, split in [(r, 10, "train") for r in TRAIN_RUNS] + \
                           [(r, 12, "holdout") for r in HOLDOUT_RUNS]:
        inds = frame_indices(run)
        lo, hi = 45, len(inds) - 45
        if hi <= lo:
            lo, hi = 10, len(inds) - 10
        pos = np.linspace(lo, hi - 1, per).round().astype(int)
        for p in sorted(set(pos.tolist())):
            jobs.append((split, run, inds[p]))
    return jobs


def prep_train(job):
    split, run, idx = job
    pid = f"{run}_frame_{idx:06d}"
    path = os.path.join(CFG["out"], "train_prep", pid + ".npz")
    if os.path.isfile(path):
        return pid
    t0 = time.perf_counter()
    rain = S.rain_detect(run, idx)
    spec = S.SPECS[1 if rain else 0]
    cur = S.ground_points(run, idx, min_depth=spec["min_depth"])
    R_cur, t_cur = S.pose(run, idx)

    def rel_points(j):
        R_p, t_p = S.pose(run, j)
        rel = (R_cur.T @ R_p, R_cur.T @ (t_p - t_cur))
        return S.ground_points(run, j, rel=rel,
                               min_depth=spec["min_depth"], stride=3)

    past = [rel_points(pi) for pi in S.past_indices(run, idx, 8)]
    col_a, obs_a, _, cnt_a = S.build_atlas([cur] + past, RES)
    inds = frame_indices(run)
    p0 = inds.index(idx)
    tgt_sets = []
    for off in range(-40, 41, 4):
        p = p0 + off
        if 0 <= p < len(inds):
            tgt_sets.append(cur if off == 0 else rel_points(inds[p]))
    col_t, obs_t, _, cnt_t = S.build_atlas(tgt_sets, RES)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path, col_a=col_a, obs_a=obs_a, cnt_a=cnt_a,
        col_t=col_t, obs_t=obs_t, cnt_t=cnt_t,
        rain=np.bool_(rain), split=split)
    print("tprep", split, pid, "rain" if rain else "clear",
          "obs_in", round(float(obs_a.mean()), 3),
          "obs_tgt", round(float(obs_t.mean()), 3),
          round(time.perf_counter() - t0, 1), "s", flush=True)
    return pid


# ---------- 모델 ----------
def build_model(torch, base=32):
    nn = torch.nn

    class Block(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout),
                nn.SiLU(), nn.Conv2d(cout, cout, 3, padding=1),
                nn.GroupNorm(8, cout), nn.SiLU())

        def forward(self, x):
            return self.net(x)

    class UNet(nn.Module):
        def __init__(self, cin=9):
            super().__init__()
            ch = [base, base * 2, base * 4, base * 8]
            self.enc = nn.ModuleList()
            c = cin
            for co in ch:
                self.enc.append(Block(c, co)); c = co
            self.pool = nn.MaxPool2d(2)
            self.bot = Block(ch[-1], ch[-1] * 2)
            self.up = nn.ModuleList()
            self.dec = nn.ModuleList()
            c = ch[-1] * 2
            for co in reversed(ch):
                self.up.append(nn.ConvTranspose2d(c, co, 2, stride=2))
                self.dec.append(Block(co * 2, co)); c = co
            self.head = nn.Conv2d(ch[0], 3, 1)

        def forward(self, x):
            skips = []
            h = x
            for blk in self.enc:
                h = blk(h); skips.append(h); h = self.pool(h)
            h = self.bot(h)
            for up, dec, sk in zip(self.up, self.dec, reversed(skips)):
                h = dec(torch.cat([up(h), sk], 1))
            return x[:, :3] + self.head(h)  # 조화 입력 위 잔차

    return UNet()


def make_input(col_a, obs_a, cnt_a, rain):
    harm = T2.fast_atlas_harmonic(col_a, obs_a)
    cell = 2 * S.ATLAS_HALF / RES
    xs = -S.ATLAS_HALF + (np.arange(RES) + 0.5) * cell
    X, Y = np.meshgrid(xs, xs)
    chans = [harm / 255.0,
             obs_a[..., None].astype(np.float32),
             (np.log1p(cnt_a) / 6.0)[..., None].astype(np.float32),
             np.full((RES, RES, 1), float(rain), np.float32),
             T2.EGO_M[..., None].astype(np.float32),
             (X / 15.0)[..., None].astype(np.float32),
             (Y / 15.0)[..., None].astype(np.float32)]
    x = np.concatenate(chans, -1).astype(np.float32)
    return x, harm


def load_prep(pid):
    return dict(np.load(os.path.join(CFG["out"], "train_prep",
                                     pid + ".npz")))


def train(jobs, steps=3000, bs=4, lr=2e-4, seed=0, crop=0, ema_decay=0.0, obs_weight=0.15, tgt_min_cnt=1, grad_weight=0.5):
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda"
    free, total = torch.cuda.mem_get_info()
    print("VRAM free MiB", free // 2**20, "used",
          (total - free) // 2**20, flush=True)
    train_ids = [f"{r}_frame_{i:06d}" for s, r, i in jobs if s == "train"]
    hold_ids = [f"{r}_frame_{i:06d}" for s, r, i in jobs
                if s == "holdout"]
    cache = {}
    for pid in train_ids + hold_ids:
        d = load_prep(pid)
        x, harm = make_input(d["col_a"], d["obs_a"], d["cnt_a"],
                             bool(d["rain"]))
        cache[pid] = (x, d["col_t"] / 255.0, d["obs_t"], d["cnt_t"],
                      d["obs_a"], harm / 255.0, bool(d["rain"]))
    print("cache", len(cache), "train", len(train_ids),
          "holdout", len(hold_ids), flush=True)
    model = build_model(torch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    ckpt = os.path.join(CFG["out"], "unet_last.pt")
    start = 0
    if os.path.isfile(ckpt):
        st = torch.load(ckpt, map_location=dev)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        start = st["step"]
        print("resume step", start, flush=True)

    def batch(ids, augment=True):
        xs, ys, ws = [], [], []
        for pid in ids:
            x, yt, obs_t, cnt_t, obs_a, harm, rain = cache[pid]
            w = np.zeros((RES, RES), np.float32)
            obs_t = obs_t & (cnt_t >= tgt_min_cnt)
            # 정답 관측 셀만 감독. 입력 미관측이 본 과제(가중 1),
            # 관측 셀은 약하게(0.15) 유지 학습.
            w[obs_t & ~obs_a] = 1.0
            w[obs_t & obs_a] = obs_weight
            w[T2.EGO_M & obs_t] = 1.0
            if augment and crop:
                y0 = np.random.randint(0, RES - crop + 1)
                x0 = np.random.randint(0, RES - crop + 1)
                x = x[y0:y0+crop, x0:x0+crop]
                yt = yt[y0:y0+crop, x0:x0+crop]
                w = w[y0:y0+crop, x0:x0+crop]
            if augment:
                if np.random.rand() < 0.5:
                    x, yt, w = x[:, ::-1].copy(), yt[:, ::-1], w[:, ::-1]
                    x[..., 8] *= -1  # Y 좌표 채널 부호
                if np.random.rand() < 0.5:
                    x, yt, w = x[::-1].copy(), yt[::-1], w[::-1]
                    x[..., 7] *= -1  # X 좌표 채널 부호
            xs.append(np.ascontiguousarray(x.transpose(2, 0, 1)))
            ys.append(np.ascontiguousarray(yt.transpose(2, 0, 1)))
            ws.append(np.ascontiguousarray(w[None]))
        return (torch.as_tensor(np.stack(xs), device=dev),
                torch.as_tensor(np.stack(ys), device=dev),
                torch.as_tensor(np.stack(ws), device=dev))

    def holdout_eval():
        nonlocal model
        orig = model
        if ema is not None: model = ema
        model.eval(); losses = {}
        with torch.no_grad():
            for tag, ids in (("holdout", hold_ids),):
                num = den = hnum = 0.0
                for k in range(0, len(ids), bs):
                    chunk = ids[k:k + bs]
                    x, y, w = batch(chunk, augment=False)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred = model(x).float()
                    m = (w > 0.5).float()  # 입력 미관측+정답 관측만
                    num += float(((pred - y).abs() * m).sum())
                    den += float(m.sum()) * 3
                    harm = x[:, :3]
                    hnum += float(((harm - y).abs() * m).sum())
                losses[tag] = {"unet_l1_unobs": round(num / max(den, 1), 5),
                               "harmonic_l1_unobs":
                                   round(hnum / max(den, 1), 5)}
        model = orig
        model.train()
        return losses

    ema = None
    if ema_decay:
        import copy
        ema = copy.deepcopy(model).eval()
        for p in ema.parameters(): p.requires_grad_(False)
    rng = np.random.default_rng(seed)
    hist = []
    t0 = time.time()
    for step in range(start + 1, steps + 1):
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
            loss = l1 + grad_weight * grad
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if ema is not None:
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm.detach(), alpha=1-ema_decay)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
        if step % 100 == 0 or step == steps:
            free, _ = torch.cuda.mem_get_info()
            if free < 6144 * 1024 * 1024:
                raise RuntimeError(f"VRAM guard free {free//2**20}MiB")
            he = holdout_eval() if step % 500 == 0 or step == steps else {}
            row = {"step": step, "loss": round(float(loss), 5),
                   "l1": round(float(l1), 5), "grad": round(float(grad), 5),
                   "lr": sched.get_last_lr()[0],
                   "sec": round(time.time() - t0, 1), **he}
            hist.append(row); print(row, flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "step": step, "hist": hist}, ckpt)
    if ema is not None:
        model = ema
    torch.save({"model": model.state_dict(), "step": steps,
                "hist": hist},
               os.path.join(CFG["out"], "unet_final.pt"))
    return model, hist


# ---------- 평가 (2단계 prep 캐시 재사용) ----------
def predict_atlas(model, torch, prep):
    x, harm = make_input(prep["col_a"], prep["obs_a"], prep["cnt_a"],
                         bool(prep["rain"]))
    with torch.no_grad():
        xt = torch.as_tensor(x.transpose(2, 0, 1)[None], device="cuda")
        # 좌우 플립 TTA 평균
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p1 = model(xt).float()
            p2 = torch.flip(model(torch.flip(xt, [3])).float(), [3])
        pred = ((p1 + p2) / 2)[0].cpu().numpy().transpose(1, 2, 0)
    return np.clip(pred * 255.0, 0, 255), harm


def composite(prep, pred, harm):
    obs, cnt, rain = prep["obs_a"], prep["cnt_a"], bool(prep["rain"])
    col = prep["col_a"]
    fixed_conf = obs & (cnt >= 3) & (~rain) & (~T2.EGO_M)
    fixed_all = obs & (~T2.EGO_M)
    out = {}
    for name, fixed in (("unet_fixed", fixed_conf),
                        ("unet_allfixed", fixed_all)):
        f = fixed[..., None].astype(np.float32)
        out[name] = f * col + (1 - f) * pred
    f = fixed_conf[..., None].astype(np.float32)
    for a, tag in ((0.25, "unet_blend25"), (0.5, "unet_blend50")):
        blend = harm + a * (pred - harm)
        out[tag] = f * col + (1 - f) * blend
    out["unet_raw"] = pred
    return out


def evaluate(model):
    import torch
    model.eval()
    T2.CFG.update(CFG)
    jobs = S.EVAL15 + S.DISP
    rows, finals_all = [], {}
    infer_sec = []
    for run, idx in jobs:
        pid = f"{run}_frame_{idx:06d}"
        prep = dict(np.load(os.path.join(CFG["stage2_out"], "prep",
                                         pid + ".npz")))
        gt = S.load_gt(run, idx)
        t0 = time.perf_counter()
        pred, harm = predict_atlas(model, torch, prep)
        infer_sec.append(time.perf_counter() - t0)
        arms, finals = {}, {}
        base_final = T2.apply_ego_fast(prep["base"].copy())
        arms["base_harmonic"] = S.metrics(base_final, gt, prep["hole"])
        finals["base_harmonic"] = base_final
        for name, atlas in composite(prep, pred, harm).items():
            img = S.apply_atlas(prep["base"], atlas, prep["gx"],
                                prep["gy"], prep["gvalid"])
            final = T2.apply_ego_fast(img)
            arms[name] = S.metrics(final, gt, prep["hole"])
            finals[name] = final
            if name == "unet_fixed":
                near = prep["gvalid"] & (np.hypot(prep["gx"], prep["gy"])
                                         <= 10.0)
                img_n = S.apply_atlas(prep["base"], atlas, prep["gx"],
                                      prep["gy"], near)
                fn = T2.apply_ego_fast(img_n)
                arms[name + "_near10"] = S.metrics(fn, gt, prep["hole"])
                finals[name + "_near10"] = fn
                # 비 폴백: 비 프레임은 base 유지
                fb = base_final if bool(prep["rain"]) else final
                arms["unet_fixed_rainfb"] = S.metrics(fb, gt, prep["hole"])
                finals["unet_fixed_rainfb"] = fb
        if pid in S.REP or run == "town10_disp":
            finals_all[pid] = (gt, finals)
        rows.append({"id": pid, "run": run, "index": idx,
                     "rain": bool(prep["rain"]), "arms": arms})
        print("eval", pid, {k: v["ssim_gt"] for k, v in arms.items()},
              flush=True)
    agg = T2.aggregate(rows)
    cand = {a: m for a, m in agg["eval15"]["arms"].items()
            if a.startswith("unet_")}
    best = max(cand, key=lambda a: cand[a]["ssim_gt"])
    media = make_media(best, finals_all)
    return rows, agg, best, media, float(np.mean(infer_sec))


def make_media(best, finals_all):
    img_dir = os.path.join(CFG["out"], "img")
    os.makedirs(img_dir, exist_ok=True)
    rows = []
    for pid in S.REP:
        gt, finals = finals_all[pid]
        cells = []
        for im, tag in ((gt, "GT"), (finals["base_harmonic"], "base"),
                        (finals[best], best)):
            im = np.asarray(Image.fromarray(im).resize((512, 288),
                                                       Image.LANCZOS))
            cells.append(S.label(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(CFG["out"], f"contact_{best}.jpg"), quality=88)
    fdir = os.path.join(CFG["out"], "frames_best")
    os.makedirs(fdir, exist_ok=True)
    gt_seq, im_seq = [], []
    for n, (run, idx) in enumerate(S.DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt, finals = finals_all[pid]
        im = finals[best]
        gt_seq.append(gt.astype(np.float32))
        im_seq.append(im.astype(np.float32))
        pair = np.hstack([S.label(np.asarray(Image.fromarray(gt)
                                             .resize((512, 288))), "GT"),
                          S.label(np.asarray(Image.fromarray(im)
                                             .resize((512, 288))), best)])
        Image.fromarray(pair).save(os.path.join(fdir, f"{n:03d}.png"))
    ffmpeg = CFG.get("ffmpeg") or "ffmpeg"
    try:
        subprocess.run([ffmpeg, "-y", "-framerate", "10", "-i",
                        os.path.join(fdir, "%03d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "18",
                        "-movflags", "+faststart",
                        os.path.join(CFG["out"], f"gt_vs_{best}.mp4")],
                       check=False, capture_output=True)
    except FileNotFoundError:
        print("ffmpeg 없음, frames_best만 저장", flush=True)

    def motion(seq):
        return float(np.mean([np.abs(seq[i + 1] - seq[i]).mean()
                              for i in range(len(seq) - 1)]))
    return {"bg_motion_ratio": round(motion(im_seq) /
                                     max(motion(gt_seq), 1e-9), 4)}


def _init(cfg):
    CFG.update(cfg); S.CFG.update(cfg); cv2.setNumThreads(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage2-out", required=True)
    ap.add_argument("--ffmpeg", default="")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--crop", type=int, default=0)
    ap.add_argument("--ema", type=float, default=0.0)
    ap.add_argument("--obs-weight", type=float, default=0.15)
    ap.add_argument("--tgt-min-cnt", type=int, default=1)
    ap.add_argument("--grad-weight", type=float, default=0.5)
    ap.add_argument("--eval-only", action="store_true",
                    help="학습 준비 생략, --data는 2단계 prep과 같은 수집본")
    args = ap.parse_args()
    cfg = {"data": os.path.abspath(args.data),
           "code": os.path.abspath(args.code),
           "out": os.path.abspath(args.out),
           "stage2_out": os.path.abspath(args.stage2_out),
           "ffmpeg": args.ffmpeg, "g_img": ""}
    _init(cfg)
    os.makedirs(cfg["out"], exist_ok=True)
    t0 = time.time()
    jobs = []
    if not args.eval_only:
        jobs = select_frames()
        print("jobs", len(jobs), "train",
              sum(1 for j in jobs if j[0] == "train"), "holdout",
              sum(1 for j in jobs if j[0] == "holdout"), flush=True)
        import multiprocessing as mp
        with mp.Pool(args.workers, initializer=_init,
                     initargs=(cfg,)) as pool:
            pool.map(prep_train, jobs)
        print("train prep done", round(time.time() - t0, 1), "s",
              flush=True)
    import torch
    if args.skip_train:
        model = build_model(torch).cuda()
        st = torch.load(os.path.join(cfg["out"], "unet_final.pt"),
                        map_location="cuda")
        model.load_state_dict(st["model"]); hist = st.get("hist", [])
    else:
        model, hist = train(jobs, steps=args.steps, bs=args.bs, lr=args.lr, crop=args.crop, ema_decay=args.ema, obs_weight=args.obs_weight, tgt_min_cnt=args.tgt_min_cnt, grad_weight=args.grad_weight)
    rows, agg, best, media, infer = evaluate(model)
    summary = {"experiment": "T stage3 learned atlas UNet regression",
               "condition": "fisheye4 RGB+depth only, no semantic GT, "
                            "atlas768 +-15m, ego Model3 rear8m up5m, "
                            "eval 768x432, train/eval runs disjoint",
               "train_runs": TRAIN_RUNS, "holdout_runs": HOLDOUT_RUNS,
               "steps": args.steps, "infer_sec_per_frame": round(infer, 4),
               "best_eval15": best, "media": media, "hist": hist,
               "agg": agg, "rows": rows,
               "total_sec": round(time.time() - t0, 1)}
    path = os.path.join(cfg["out"], "summary_stage3.json")
    with open(path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    for k, v in agg.items():
        print(k, "n", v["n"], flush=True)
        for a, m in v["arms"].items():
            print(" ", a, m["ssim_gt"], "d", m["delta_vs_base_harmonic"],
                  "edge", m["edge_f1_gt"], "ret", m["edge_ret"],
                  "psnr", m["psnr_gt"], flush=True)
    print("BEST", best, "DONE", path, flush=True)


if __name__ == "__main__":
    main()
