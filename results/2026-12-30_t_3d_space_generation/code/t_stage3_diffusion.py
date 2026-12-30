#!/usr/bin/env python3
"""T안 3단계 후반: 작은 조건부 확산 모델 아틀라스 완성.

Lee 승인 2026-12-30 09:17 KST. FLUX를 학습하지 않는다. 3단계 회귀
UNet과 같은 학습 캐시(260 train/24 holdout, 평가 런 분리), 같은
9채널 조건(조화 채움+관측 마스크+개수+비+자차+좌표), 같은 자기지도
정답 아틀라스를 쓴다. 차이는 채움 방식뿐이다: 회귀 UNet이 빈칸 색을
한 번에 평균적으로 예측한 반면, 이 모델은 정답 아틀라스에 노이즈를
섞어 노이즈를 예측하도록 학습하고 DDIM 20단계로 노이즈에서 아틀라스를
복원한다. 어안4 RGB+깊이센서만 사용, 시맨틱 GT·GT 화면 학습 미사용.

정답 아틀라스가 관측되지 않은 셀은 조화 채움으로 메운 의사정답으로
두고 손실 가중을 낮춘다(검은 셀 학습 방지). 주 판정은 사전 등록:
diff_fixed_rainfb(seed0, DDIM20) 대표15가 base_harmonic 대비
+0.01 이상, 엣지 유지 80% 이상, 표시50 하락 없음. seed 앙상블과
DDIM50은 대표15 진단 팔이다. 체크포인트 선택은 홀드아웃 미관측
L1만으로 한다(평가15로 고르지 않음).
"""
import argparse, copy, json, math, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
import cv2
import t_stage2_flux as T2
import t_stage1 as S
import t_stage3_unet as U

RES = 768
CFG = {}
T_DIFF = 1000


def alpha_bars(torch):
    # cosine schedule (Nichol & Dhariwal), t=0..T-1
    steps = torch.arange(T_DIFF + 1, dtype=torch.float64)
    f = torch.cos(((steps / T_DIFF) + 0.008) / 1.008 * math.pi / 2) ** 2
    ab = (f / f[0])[1:]
    return ab.clamp(0.0001, 0.9999).float()


def build_model(torch, base=32, cin=12):
    nn = torch.nn

    class Block(nn.Module):
        def __init__(self, c_in, c_out, temb=512):
            super().__init__()
            g = 8
            while c_in % g:
                g //= 2
            self.norm1 = nn.GroupNorm(g, c_in)
            self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
            self.time = nn.Linear(temb, c_out)
            self.norm2 = nn.GroupNorm(8, c_out)
            self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
            self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

        def forward(self, x, t):
            h = self.conv1(torch.nn.functional.silu(self.norm1(x)))
            h = h + self.time(torch.nn.functional.silu(t))[:, :, None, None]
            h = self.conv2(torch.nn.functional.silu(self.norm2(h)))
            return h + self.skip(x)

    class DiffUNet(nn.Module):
        def __init__(self):
            super().__init__()
            ch = [base, base * 2, base * 4, base * 8]
            self.time_mlp = nn.Sequential(nn.Linear(128, 512), nn.SiLU(),
                                          nn.Linear(512, 512))
            self.enc = nn.ModuleList()
            c = cin
            for co in ch:
                self.enc.append(Block(c, co)); c = co
            self.down = nn.ModuleList(
                [nn.Conv2d(co, co, 3, stride=2, padding=1) for co in ch])
            self.bot = Block(ch[-1], ch[-1] * 2)
            self.up = nn.ModuleList()
            self.dec = nn.ModuleList()
            c = ch[-1] * 2
            for co in reversed(ch):
                self.up.append(nn.Conv2d(c, co, 3, padding=1))
                self.dec.append(Block(co * 2, co)); c = co
            self.head = nn.Conv2d(ch[0], 3, 1)

        def forward(self, x, t_idx):
            half = 64
            freqs = torch.exp(-math.log(10000) * torch.arange(
                half, device=x.device, dtype=torch.float32) / half)
            args = t_idx.float()[:, None] * freqs[None]
            temb = self.time_mlp(torch.cat([args.sin(), args.cos()], 1))
            skips, h = [], x
            for blk, down in zip(self.enc, self.down):
                h = blk(h, temb); skips.append(h); h = down(h)
            h = self.bot(h, temb)
            for up, dec, sk in zip(self.up, self.dec, reversed(skips)):
                h = torch.nn.functional.interpolate(h, scale_factor=2,
                                                    mode="nearest")
                h = dec(torch.cat([up(h), sk], 1), temb)
            return self.head(h)

    return DiffUNet()


def load_cache():
    # 학습 캐시 파일명+split 필드가 정본이다. 학습 수집본
    # (rgb1920-depth1920)과 평가 GT 수집본(b-depth-data-1080)이
    # 달라 select_frames를 다시 돌리면 안 된다(3단계에서 확인).
    prep_dir = os.path.join(U.CFG["out"], "train_prep")
    pids = sorted(f[:-4] for f in os.listdir(prep_dir)
                  if f.endswith(".npz"))
    cache, train_ids, hold_ids = {}, [], []
    for pid in pids:
        d = U.load_prep(pid)
        (train_ids if str(d["split"]) == "train" else hold_ids).append(pid)
        x, harm = U.make_input(d["col_a"], d["obs_a"], d["cnt_a"],
                               bool(d["rain"]))
        x = x.copy(); x[..., :3] = x[..., :3] * 2 - 1
        obs_t = d["obs_t"] & (d["cnt_t"] >= 1)
        # 의사정답: 정답 관측 셀은 누적 색, 나머지는 조화 채움
        y = np.where(obs_t[..., None], d["col_t"], harm) / 255.0
        y = (y * 2 - 1).astype(np.float32)
        w = np.full((RES, RES), 0.05, np.float32)      # 정답 미관측
        w[obs_t & d["obs_a"]] = 0.15                    # 입력 관측 유지
        w[obs_t & ~d["obs_a"]] = 1.0                    # 본 과제
        w[T2.EGO_M & obs_t] = 1.0
        cache[pid] = (x, y, w, obs_t, d["obs_a"], bool(d["rain"]))
    return cache, train_ids, hold_ids


def make_batch(cache, ids, crop, augment=True):
    xs, ys, ws = [], [], []
    for pid in ids:
        x, y, w = cache[pid][0], cache[pid][1], cache[pid][2]
        if augment and crop:
            y0 = np.random.randint(0, RES - crop + 1)
            x0 = np.random.randint(0, RES - crop + 1)
            x = x[y0:y0 + crop, x0:x0 + crop]
            y = y[y0:y0 + crop, x0:x0 + crop]
            w = w[y0:y0 + crop, x0:x0 + crop]
        if augment:
            if np.random.rand() < 0.5:
                x, y, w = x[:, ::-1].copy(), y[:, ::-1], w[:, ::-1]
                x[..., 8] *= -1
            if np.random.rand() < 0.5:
                x, y, w = x[::-1].copy(), y[::-1], w[::-1]
                x[..., 7] *= -1
        xs.append(np.ascontiguousarray(x.transpose(2, 0, 1)))
        ys.append(np.ascontiguousarray(y.transpose(2, 0, 1)))
        ws.append(np.ascontiguousarray(w[None]))
    return xs, ys, ws


def sample(model, torch, ab, cond, known, known_mask, seeds=(0,),
           steps=20):
    """DDIM eta=0. cond (9,H,W) numpy, known (H,W,3) 0..255,
    known_mask (H,W) bool. 반환 seeds별 아틀라스 (len,H,W,3) 0..255."""
    dev = "cuda"
    cond_t = torch.as_tensor(cond[None], device=dev).repeat(len(seeds), 1, 1, 1)
    known_t = torch.as_tensor(
        (known / 255.0 * 2 - 1).transpose(2, 0, 1)[None],
        device=dev, dtype=torch.float32).repeat(len(seeds), 1, 1, 1)
    km = torch.as_tensor(np.asarray(known_mask, dtype=bool)[None, None],
                         device=dev).repeat(
        len(seeds), 1, 1, 1)
    gens = [torch.Generator(device=dev).manual_seed(int(s)) for s in seeds]
    noise0 = torch.stack([torch.randn(3, RES, RES, device=dev,
                                       generator=g) for g in gens])
    x = noise0.clone()
    ts = np.linspace(T_DIFF - 1, 0, steps).round().astype(int)
    model.eval()
    with torch.no_grad():
        for i, t in enumerate(ts):
            t_idx = torch.full((len(seeds),), int(t), device=dev,
                               dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                eps = model(torch.cat([x, cond_t], 1), t_idx).float()
            a_t = ab[t]
            x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)
            if i == len(ts) - 1:
                x = x0
            else:
                a_next = ab[ts[i + 1]]
                x = a_next.sqrt() * x0 + (1 - a_next).sqrt() * eps
                # 관측 셀은 같은 노이즈로 다시 섞어 경계 고정
                x = torch.where(km, a_next.sqrt() * known_t +
                                (1 - a_next).sqrt() * noise0, x)
        x = torch.where(km, known_t, x)
    return ((x.cpu().numpy().transpose(0, 2, 3, 1) + 1) / 2 * 255.0)


def cond_of(prep):
    x, harm = U.make_input(prep["col_a"], prep["obs_a"], prep["cnt_a"],
                           bool(prep["rain"]))
    x = x.copy(); x[..., :3] = x[..., :3] * 2 - 1
    return x.transpose(2, 0, 1), harm


def known_of(prep):
    fixed = prep["obs_a"] & (prep["cnt_a"] >= 3) & (not bool(prep["rain"])) \
        & (~T2.EGO_M)
    return prep["col_a"], fixed


def holdout_l1(model, torch, ab, cache, hold_ids):
    num = den = hnum = 0.0
    for pid in hold_ids:
        x, y, w, obs_t, obs_a, rain = cache[pid]
        d = U.load_prep(pid)
        prep = {"col_a": d["col_a"], "obs_a": d["obs_a"],
                "cnt_a": d["cnt_a"], "rain": d["rain"]}
        known, fixed = known_of(prep)
        pred = sample(model, torch, ab, x.transpose(2, 0, 1), known,
                      fixed, seeds=(0,), steps=20)[0] / 255.0
        harm = (x[..., :3] + 1) / 2
        yt = (y + 1) / 2
        m = obs_t & ~obs_a
        num += float(np.abs(pred - yt)[m].sum())
        hnum += float(np.abs(harm - yt)[m].sum())
        den += float(m.sum()) * 3
    return {"diff_l1_unobs": round(num / max(den, 1), 5),
            "harmonic_l1_unobs": round(hnum / max(den, 1), 5)}


def train(cache, train_ids, hold_ids, steps, bs, lr, crop):
    import torch
    torch.manual_seed(0); np.random.seed(0)
    dev = "cuda"
    free, total = torch.cuda.mem_get_info()
    print("VRAM free MiB", free // 2**20, "used",
          (total - free) // 2**20, flush=True)
    if (total - free) > 48943 * 2**20:
        raise RuntimeError("start rule: VRAM used > 48,943MiB")
    ab = alpha_bars(torch).to(dev)
    model = build_model(torch).to(dev)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rng = np.random.default_rng(0)
    hist, ckpts = [], {}
    t0 = time.time()
    for step in range(1, steps + 1):
        ids = [train_ids[i] for i in rng.integers(0, len(train_ids), bs)]
        xs, ys, ws = make_batch(cache, ids, crop)
        cond = torch.as_tensor(np.stack(xs), device=dev)
        y = torch.as_tensor(np.stack(ys), device=dev)
        w = torch.as_tensor(np.stack(ws), device=dev)
        t_idx = torch.randint(0, T_DIFF, (bs,), device=dev)
        a = ab[t_idx][:, None, None, None]
        eps = torch.randn_like(y)
        x_t = a.sqrt() * y + (1 - a).sqrt() * eps
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(torch.cat([x_t, cond], 1), t_idx).float()
        # Min-SNR(gamma=5) 가중
        snr = a / (1 - a)
        w_snr = (torch.minimum(snr, torch.full_like(snr, 5.0)) / snr)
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
        if step % 100 == 0 or step == steps:
            free, _ = torch.cuda.mem_get_info()
            if free < 6144 * 1024 * 1024:
                raise RuntimeError(f"VRAM guard free {free//2**20}MiB")
            row = {"step": step, "loss": round(float(loss.detach()), 5),
                   "lr": sched.get_last_lr()[0],
                   "sec": round(time.time() - t0, 1)}
            hist.append(row); print(row, flush=True)
        if step % 4000 == 0 or step == steps:
            path = os.path.join(CFG["out"], f"diff_ema_{step}.pt")
            torch.save({"model": ema.state_dict(), "step": step}, path)
            he = holdout_l1(ema, torch, ab, cache, hold_ids)
            ckpts[step] = {"path": path, **he}
            print("ckpt", step, he, flush=True)
            model.train()
    torch.save({"model": ema.state_dict(), "step": steps, "hist": hist,
                "ckpts": ckpts},
               os.path.join(CFG["out"], "diff_final.pt"))
    best_step = min(ckpts, key=lambda s: ckpts[s]["diff_l1_unobs"])
    print("best ckpt by holdout", best_step, ckpts[best_step], flush=True)
    st = torch.load(ckpts[best_step]["path"], map_location=dev)
    ema.load_state_dict(st["model"])
    return ema, ab, hist, ckpts, best_step


def arms_from_atlas(prep, pred, harm):
    out = {}
    for name, atlas in U.composite(prep, pred, harm).items():
        out[name.replace("unet_", "diff_")] = atlas
    return out


def evaluate(model, ab):
    import torch
    T2.CFG.update(CFG)
    jobs = S.EVAL15 + S.DISP
    rows, finals_all = [], {}
    infer = []
    extra = {"ens4_fixed_rainfb": [], "ddim50_fixed_rainfb": []}
    for run, idx in jobs:
        pid = f"{run}_frame_{idx:06d}"
        prep = dict(np.load(os.path.join(CFG["stage2_out"], "prep",
                                         pid + ".npz")))
        gt = S.load_gt(run, idx)
        cond, harm = cond_of(prep)
        known, fixed = known_of(prep)
        t0 = time.perf_counter()
        pred = sample(model, torch, ab, cond, known, fixed,
                      seeds=(0,), steps=20)[0]
        infer.append(time.perf_counter() - t0)
        arms, finals = {}, {}
        base_final = T2.apply_ego_fast(prep["base"].copy())
        arms["base_harmonic"] = S.metrics(base_final, gt, prep["hole"])
        finals["base_harmonic"] = base_final
        for name, atlas in arms_from_atlas(prep, pred, harm).items():
            img = S.apply_atlas(prep["base"], atlas, prep["gx"],
                                prep["gy"], prep["gvalid"])
            final = T2.apply_ego_fast(img)
            arms[name] = S.metrics(final, gt, prep["hole"])
            finals[name] = final
            if name == "diff_fixed":
                near = prep["gvalid"] & (np.hypot(prep["gx"], prep["gy"])
                                         <= 10.0)
                fn = T2.apply_ego_fast(S.apply_atlas(
                    prep["base"], atlas, prep["gx"], prep["gy"], near))
                arms["diff_fixed_near10"] = S.metrics(fn, gt, prep["hole"])
                finals["diff_fixed_near10"] = fn
                fb = base_final if bool(prep["rain"]) else final
                arms["diff_fixed_rainfb"] = S.metrics(fb, gt, prep["hole"])
                finals["diff_fixed_rainfb"] = fb
        if (run, idx) in S.EVAL15:
            # 진단: seed4 앙상블, DDIM50 (대표15만)
            preds = sample(model, torch, ab, cond, known, fixed,
                           seeds=(0, 1, 2, 3), steps=20)
            for tag, p in (("ens4_fixed_rainfb", preds.mean(0)),
                           ("ddim50_fixed_rainfb",
                            sample(model, torch, ab, cond, known, fixed,
                                   seeds=(0,), steps=50)[0])):
                atlas = arms_from_atlas(prep, p, harm)["diff_fixed"]
                final = T2.apply_ego_fast(S.apply_atlas(
                    prep["base"], atlas, prep["gx"], prep["gy"],
                    prep["gvalid"]))
                fb = base_final if bool(prep["rain"]) else final
                extra[tag].append(S.metrics(fb, gt, prep["hole"]))
        if pid in S.REP or run == "town10_disp":
            finals_all[pid] = (gt, finals)
        rows.append({"id": pid, "run": run, "index": idx,
                     "rain": bool(prep["rain"]), "arms": arms})
        print("eval", pid, {k: v["ssim_gt"] for k, v in arms.items()},
              flush=True)
    agg = T2.aggregate(rows)
    extra_agg = {}
    for tag, ms in extra.items():
        extra_agg[tag] = {
            k: round(float(np.mean([m[k] for m in ms])), 4)
            for k in ("ssim_gt", "edge_f1_gt", "psnr_gt")}
    # 미디어: 주 판정 팔
    U.CFG["out"] = CFG["out"]
    media = U.make_media("diff_fixed_rainfb", finals_all)
    return rows, agg, extra_agg, media, float(np.mean(infer))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage3-out", required=True)
    ap.add_argument("--stage2-out", required=True)
    ap.add_argument("--ffmpeg", default="")
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()
    cfg = {"data": os.path.abspath(args.data),
           "code": os.path.abspath(args.code),
           "out": os.path.abspath(args.out),
           "stage2_out": os.path.abspath(args.stage2_out),
           "ffmpeg": args.ffmpeg, "g_img": ""}
    CFG.update(cfg)
    # U.load_prep는 stage3 train_prep를 읽는다
    U.CFG.update(cfg); U.CFG["out"] = os.path.abspath(args.stage3_out)
    S.CFG.update(cfg); cv2.setNumThreads(1)
    os.makedirs(cfg["out"], exist_ok=True)
    t0 = time.time()
    cache, train_ids, hold_ids = load_cache()
    print("cache", len(cache), "train", len(train_ids),
          "holdout", len(hold_ids), flush=True)
    assert len(train_ids) == 260 and len(hold_ids) == 24
    print("cache done", round(time.time() - t0, 1), "s", flush=True)
    model, ab, hist, ckpts, best_step = train(
        cache, train_ids, hold_ids, args.steps, args.bs, args.lr,
        args.crop)
    if args.skip_eval:
        print("SMOKE DONE", round(time.time() - t0, 1), "s", flush=True)
        return
    rows, agg, extra_agg, media, infer = evaluate(model, ab)
    summary = {
        "experiment": "T stage3-late small conditional diffusion atlas",
        "condition": "fisheye4 RGB+depth only, no semantic GT, atlas768 "
                     "+-15m, ego Model3 rear8m up5m, eval 768x432, "
                     "train/eval runs disjoint, FLUX not trained/used",
        "primary_arm": "diff_fixed_rainfb seed0 DDIM20",
        "gate": "eval15 delta>=+0.01, edge_ret>=0.8, disp50 no drop",
        "steps": args.steps, "bs": args.bs, "lr": args.lr,
        "crop": args.crop, "best_ckpt_step_by_holdout": best_step,
        "ckpts": {str(k): v for k, v in ckpts.items()},
        "infer_sec_per_frame_ddim20": round(infer, 3),
        "extra_eval15": extra_agg, "media": media, "hist": hist,
        "agg": agg, "rows": rows,
        "total_sec": round(time.time() - t0, 1)}
    path = os.path.join(cfg["out"], "summary_stage3_diffusion.json")
    with open(path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    for k, v in agg.items():
        print(k, "n", v["n"], flush=True)
        for a, m in v["arms"].items():
            print(" ", a, m["ssim_gt"], "d", m["delta_vs_base_harmonic"],
                  "edge", m["edge_f1_gt"], "ret", m["edge_ret"],
                  "psnr", m["psnr_gt"], flush=True)
    print("extra_eval15", extra_agg, flush=True)
    print("DONE", path, flush=True)


if __name__ == "__main__":
    main()
