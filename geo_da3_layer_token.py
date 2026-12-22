#!/usr/bin/env python3
"""메인 트랙: DA3 전용 Fisheye3R 방식 층별 토큰 (2026-12-22 Lee 지시).

질문: 가상 핀홀 펼치기(16뷰) 없이 어안 4대를 DA3(깊이 추정 모델)에
직접 넣을 때, Fisheye3R(어안 적응 토큰 방식)처럼 층마다 학습 토큰
묶음을 붙이면 베이스(펼치기+점구름 0.5753)를 넘는가.

이전 실험(로그 146)과의 차이 (입출력 맞춤 심층 고려):
- 이전: DA3 카메라 토큰 슬롯 1개(768개 숫자)를 교체. 원래 카메라
  조건 자리를 덮어쓰고, 4층(alt_start)부터만 신호가 들어갔다.
- 이번: Fisheye3R 원본 방식 재현. 선택한 층마다 토큰 n개를 입력
  뒤에 붙이고 그 층이 끝나면 버린다. 원래 토큰(CLS/카메라 토큰)은
  그대로 둔다. 초기값은 Fisheye3R 원본대로 1e-6 수준의 거의 0이다. 단 층
  정규화(LayerNorm)가 작은 토큰을 키워 시작점 출력이 흔들리는
  것을 초기 섭동 검사로 측정해 기록한다.
- DA3 구조: ViT-B 12층, 차원 768, 0~3층 카메라별(local) 주의,
  4층부터 local/global 교대(global은 4대 전체가 한 번에 주의).
  local 층에서는 카메라마다 토큰이 붙고, global 층에서는 장면
  전체에 한 묶음이 붙는다. Fisheye3R의 frame/global 구조와 같다.
- RoPE(회전 위치 임베딩) 위치 인자는 토큰 개수만큼 0으로 채운다
  (Fisheye3R 원본이 per-token 인자를 0으로 채우는 것과 동일).
- 입력: 어안 4장 동시(644x364), DA3 네이티브 다중 뷰 방식.
  출력: 깊이를 광선 거리로 해석(어안 가장자리 theta>90에서 광축
  깊이 규약이 깨지기 때문), 지면 앵커 프레임 공통 배율, 신뢰도
  (depth_conf)도 버리지 않고 최고 조건에서 상위 유지율 스윕.
- 변형(같은 1000스텝·같은 데이터 순서·같은 손실):
  late4_n64   : 마지막 4층(8~11)에만 토큰 64개 (Fisheye3R의
                encoder_calib_layers=[20..23]에 대응)
  all12_n64   : 12층 전부 토큰 64개 (Fisheye3R 배포 토큰 수)
  all12_n16   : 12층 전부 토큰 16개 (토큰 수 절제)
  all12_n64_percam: 카메라별 토큰 (리그 정체성 정보 추가 여부)
  all12_n64_lr1e4 : 학습률 절제 (사전 탐침 200스텝에서 lr3e-4가
                1e-3/3e-3보다 깊이 오차가 낮아 본선 lr=3e-4)
- 학습 town15+town12 140장 정답 깊이, 깊이 평가 town10_rain,
  화면 평가 town10_day 표시 50프레임 분리. 자차 분리 합성.
  게이트 베이스+0.01, 엣지 유지 80% 이상(표시/키프레임 둘 다),
  커버리지 0.85 이상, 사진 병행, 속도 측정.
토큰 파일은 서버에만, GitHub 제외.
"""
import argparse, json, os, random, statistics, subprocess, sys, time
from functools import partial
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
import geo_da3_fisheye_token as base
from geo_da3_fisheye_token import (BASE, COV_FLOOR, H_IN, INDICES, KEYS,
                                   NEEDED, RUN, W_IN, collect, depth_loss,
                                   evaluate, load_frame)
from da3_depth import CAMERAS
from geo_flicker import label_frame
from geo_video import _load_gt, _load_meta

EMBED = 768
N_LAYERS = 12


class LayerTokens:
    """Fisheye3R 방식: 층마다 토큰을 붙였다가 그 층 뒤에서 버린다."""

    def __init__(self, blocks, layers, n_tokens, percam, torch, seed=0):
        self.torch = torch
        self.layers = layers
        self.n = n_tokens
        self.percam = percam
        self.enabled = True
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.params = {}
        for i in layers:
            shape = (4, n_tokens, EMBED) if percam else (1, n_tokens, EMBED)
            p = torch.nn.Parameter(
                1e-6 * torch.randn(shape, generator=g, device="cuda"))
            self.params[i] = p
        self._orig = {}
        for i in layers:
            blk = blocks[i]
            self._orig[i] = blk.forward
            blk.forward = partial(self._forward, i, blk.forward)

    def parameters(self):
        return list(self.params.values())

    def _tokens_for(self, i, rows):
        p = self.params[i]
        if not self.percam:
            return p.expand(rows, -1, -1)
        if rows == 4:            # local 층: 행=카메라
            return p
        # global 층: 행=장면 1개, 카메라별 토큰을 모두 붙인다
        return p.reshape(1, 4 * self.n, EMBED)

    def _forward(self, i, forward, x, pos=None, attn_mask=None):
        if not self.enabled:
            return forward(x, pos=pos, attn_mask=attn_mask)
        tok = self._tokens_for(i, x.shape[0]).to(x.dtype)
        n = tok.shape[1]
        h = self.torch.cat([x, tok], dim=1)
        if pos is not None:
            pos = self.torch.cat(
                [pos, pos.new_zeros(pos.shape[0], n, *pos.shape[2:])], dim=1)
        out = forward(h, pos=pos, attn_mask=attn_mask)
        return out[:, :-n].contiguous()

    def restore(self, blocks):
        for i, fwd in self._orig.items():
            blocks[i].forward = fwd

    def norms(self):
        return {str(i): round(float(p.detach().norm(dim=-1).mean()), 4)
                for i, p in sorted(self.params.items())}


class LayerNet(base.Da3Token):
    def __init__(self):
        super().__init__()
        self.blocks = self.net.backbone.pretrained.blocks
        assert len(self.blocks) == N_LAYERS, len(self.blocks)
        self.layer_tokens = None

    def forward_layer(self, x):
        """backbone+깊이 헤드 직접 호출 (카메라 추정/하늘 처리 제외,
        이전 토큰 실험의 토큰 조건과 같은 경로)."""
        feats, _ = self.net.backbone(x)
        out = self.net._process_depth_head(feats, H_IN, W_IN)
        return out["depth"][0], out["depth_conf"][0]


def eval_depth_layer(net, frames):
    """base.eval_depth와 같은 지표, 층 토큰 경로용."""
    torch = net.torch
    net.net.eval(); rows = []
    with torch.no_grad():
        for fd in frames:
            x, gt = load_frame(fd, torch, with_gt=True)
            pred, _ = net.forward_layer(x)
            p, g = pred.cpu().numpy(), gt.cpu().numpy()
            valid = (g > 0.5) & (g < 50) & np.isfinite(p) & (p > 0)
            d = np.log(p[valid]) - np.log(g[valid]); d = d - np.median(d)
            row = {"log_mae": float(np.abs(d).mean())}
            for lo, hi, name in [(0, 60, "c60"), (60, 85, "c85"),
                                 (85, 95, "c95"), (95, 180, "edge")]:
                m = valid & (np.degrees(base.THETA)[None] >= lo) & \
                    (np.degrees(base.THETA)[None] < hi)
                if m.sum() > 100:
                    dd = np.log(p[m]) - np.log(g[m])
                    dd = dd - np.median(np.log(p[valid]) - np.log(g[valid]))
                    row[name] = float(np.abs(dd).mean())
            rows.append(row)
    net.net.train()
    return {k: round(statistics.mean([r[k] for r in rows if k in r]), 4)
            for k in rows[0]}


def predict_screen_layer(net):
    """base.predict_screen과 같은 캐시/속도 측정, 층 토큰 경로용."""
    torch = net.torch
    cache, ms = {}, []
    net.net.eval()
    with torch.no_grad():
        for idx in NEEDED:
            fd = os.path.join(ROOT, RUN, f"frame_{idx:06d}")
            x, _ = load_frame(fd, torch)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            pred, conf = net.forward_layer(x)
            torch.cuda.synchronize()
            ms.append((time.perf_counter() - t0) * 1000)
            d = np.stack([np.asarray(Image.fromarray(
                pred[i].cpu().numpy()).resize((base.TW, base.TH),
                                              Image.BILINEAR))
                for i in range(4)]).astype(np.float32)
            c = np.stack([np.asarray(Image.fromarray(
                conf[i].cpu().numpy()).resize((base.TW, base.TH),
                                              Image.BILINEAR))
                for i in range(4)]).astype(np.float32)
            scale = base.ground_scale(d)
            cache[idx] = {"depth": d * scale, "conf": c, "scale": scale}
    return cache, round(statistics.median(ms), 1)


def train_layer_tokens(net, layers, n_tokens, percam, steps, lr,
                       train_frames, seed=0):
    torch = net.torch
    torch.manual_seed(seed); random.seed(seed)
    lt = LayerTokens(net.blocks, layers, n_tokens, percam, torch, seed)
    net.layer_tokens = lt
    params = lt.parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    order = train_frames[:]; random.shuffle(order)
    losses, t0 = [], time.time()
    checkpoints = {}
    net.net.train()
    for step in range(1, steps + 1):
        fd = order[(step - 1) % len(order)]
        x, gt = load_frame(fd, torch, with_gt=True)
        pred, _ = net.forward_layer(x)
        loss = depth_loss(pred, gt, torch, 0.0)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); losses.append(float(loss))
        if step in (200, 500):
            checkpoints[step] = {i: p.detach().cpu().clone()
                                 for i, p in lt.params.items()}
        if step % 100 == 0:
            print("layers", layers, "n", n_tokens, "percam", percam,
                  "lr", lr, "step", step, "loss",
                  round(statistics.mean(losses[-100:]), 4),
                  "peakMiB", torch.cuda.max_memory_allocated() // 1048576,
                  "s", round(time.time() - t0), flush=True)
    info = {"loss_first100": round(statistics.mean(losses[:100]), 4),
            "loss_last100": round(statistics.mean(losses[-100:]), 4),
            "train_s": round(time.time() - t0, 1),
            "token_params": int(sum(p.numel() for p in params)),
            "token_norm_mean_by_layer": lt.norms()}
    return lt, info, checkpoints


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--variants", default="late4_n64,all12_n64,all12_n16,"
                                          "all12_n64_percam,all12_n64_lr1e4")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    print("splat warmup", base.warmup_splat_kernel(), flush=True)
    for idx in NEEDED:
        base.META[idx] = base.load_meta(
            os.path.join(ROOT, RUN, f"frame_{idx:06d}"))
        for cam in CAMERAS:
            base.RGB[(idx, cam)] = np.asarray(Image.open(os.path.join(
                ROOT, RUN, f"frame_{idx:06d}", f"{cam}.png")).convert("RGB")
                .resize((base.TW, base.TH), Image.BILINEAR))
    gts = [_load_gt(ROOT, RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, RUN, i) for i in INDICES]

    def frames(run, lo, hi, stride):
        b = os.path.join(ROOT, "geo-nosem-data", run)
        return [os.path.join(b, f"frame_{i:06d}")
                for i in range(lo, hi, stride)
                if os.path.isdir(os.path.join(b, f"frame_{i:06d}"))]
    train_frames = frames("town15_clear", 0, 500, 5) + \
        frames("town12_clear", 0, 80, 2)
    eval_frames = frames("town10_rain", 0, 500, 25)
    print("train", len(train_frames), "eval_depth", len(eval_frames),
          flush=True)

    net = LayerNet()
    print("load_s", net.load_s, "peakMiB",
          net.torch.cuda.max_memory_allocated() // 1048576, flush=True)
    summary = {"base": BASE, "steps": args.steps, "input": [W_IN, H_IN],
               "train_frames": len(train_frames), "variants": {}}
    images = {}

    def run_variant(name, extra=None):
        cache, infer_ms = predict_screen_layer(net)
        scales = [cache[i]["scale"] for i in NEEDED]
        kp, cms = collect(cache, 1.0, "a04")
        m, imgs = evaluate(name, kp, cms, infer_ms, gts, metas,
                           "scale30_tol15", 0.5)
        m["depth_eval"] = eval_depth_layer(net, eval_frames)
        m["scale_median"] = round(float(np.median(scales)), 4)
        m["scale_iqr"] = round(float(np.percentile(scales, 75)
                                     - np.percentile(scales, 25)), 4)
        if extra:
            m.update(extra)
        summary["variants"][name] = m
        images[name] = imgs
        with open(os.path.join(args.out, "summary.json"), "w") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        return cache, m

    # 대조군: 토큰 없음 직접 입력 (같은 backbone+head 경로)
    run_variant("direct_none")

    # 초기 섭동 검사: 거의 0인 토큰도 층 정규화가 키워 출력을 흔든다
    torch = net.torch
    x0, _ = load_frame(eval_frames[0], torch)
    with torch.no_grad():
        net.net.eval()
        d_off, _ = net.forward_layer(x0)
        lt0 = LayerTokens(net.blocks, list(range(12)), 64, False, torch)
        d_on, _ = net.forward_layer(x0)
        lt0.restore(net.blocks)
    rel = float(((d_on - d_off).abs() /
                 d_off.abs().clamp_min(1e-3)).median())
    summary["init_perturbation_median_rel_depth_diff"] = rel
    print("init perturbation median rel depth diff", rel, flush=True)

    specs = {
        "late4_n64": dict(layers=[8, 9, 10, 11], n_tokens=64,
                          percam=False, lr=3e-4),
        "all12_n64": dict(layers=list(range(12)), n_tokens=64,
                          percam=False, lr=3e-4),
        "all12_n16": dict(layers=list(range(12)), n_tokens=16,
                          percam=False, lr=3e-4),
        "all12_n64_percam": dict(layers=list(range(12)), n_tokens=64,
                                 percam=True, lr=3e-4),
        "all12_n64_lr1e4": dict(layers=list(range(12)), n_tokens=64,
                                percam=False, lr=1e-4),
    }
    best_cache, best_name = None, None
    for name in args.variants.split(","):
        spec = specs[name]
        lt, info, ckpts = train_layer_tokens(
            net, steps=args.steps, train_frames=train_frames, **spec)
        torch.save({str(i): p.detach().cpu()
                    for i, p in lt.params.items()},
                   os.path.join(args.out, f"tokens_{name}.pt"))
        for st, state in ckpts.items():
            torch.save({str(i): v for i, v in state.items()},
                       os.path.join(args.out, f"tokens_{name}_s{st}.pt"))
        cache, m = run_variant(name, {**spec, **info})
        # 중간 체크포인트 깊이 오차 (과적합 확인, 화면 선택에는 안 씀)
        by_step = {}
        for st, state in sorted(ckpts.items()):
            with torch.no_grad():
                for i, p in lt.params.items():
                    p.copy_(state[i].cuda())
            by_step[str(st)] = eval_depth_layer(net, eval_frames)
        by_step[str(args.steps)] = m["depth_eval"]
        m["depth_eval_by_step"] = by_step
        summary["variants"][name] = m
        with open(os.path.join(args.out, "summary.json"), "w") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        print(name, "depth_by_step", by_step, flush=True)
        lt.restore(net.blocks)
        net.layer_tokens = None
        if best_name is None or m["ssim_mean"] > \
                summary["variants"][best_name]["ssim_mean"]:
            best_cache, best_name = cache, name

    # 최고 조건 렌더·누적·평활·신뢰도 튜닝 (이전 실험과 같은 격자)
    infer_ms = summary["variants"][best_name]["infer_ms"]
    for conf_keep, splat, accum, alpha in [
            (1.0, "scale40_tol30", "a04", 0.5),
            (1.0, "scale50_tol40", "a04", 0.5),
            (1.0, "scale60_tol50", "a08", 0.35),
            (1.0, "scale30_tol15", "cur", 0.5),
            (1.0, "scale30_tol15", "a08", 0.5),
            (1.0, "scale30_tol15", "a04", 0.35),
            (1.0, "scale40_tol30", "a08", 0.35),
            (0.65, "scale30_tol15", "a04", 0.5),
            (0.5, "scale40_tol30", "a08", 0.35),
            (0.8, "scale30_tol15", "a04", 0.5)]:
        name = f"{best_name}_conf{conf_keep}_{splat}_{accum}_ema{alpha}"
        kp, cms = collect(best_cache, conf_keep, accum)
        m, imgs = evaluate(name, kp, cms, infer_ms, gts, metas,
                           splat, alpha)
        summary["variants"][name] = m
        images[name] = imgs
        with open(os.path.join(args.out, "summary.json"), "w") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)

    summary["best"] = max(summary["variants"],
                          key=lambda k: summary["variants"][k]["ssim_mean"])
    summary["best_trained"] = best_name
    summary["peak_vram_mib"] = int(
        net.torch.cuda.max_memory_allocated() // 1048576)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps({k: v["ssim_mean"] for k, v in
                                 summary["variants"].items()}), flush=True)
    mid = len(INDICES) // 2
    rows = []
    for name in ["direct_none", best_name, summary["best"]]:
        if name in images and name not in [r[0] for r in rows]:
            m = summary["variants"][name]
            rows.append((name, label_frame(
                gts[mid], images[name][mid],
                f"main da3-layer-token {name} SSIM {m['ssim_mean']} "
                f"edge {m['edge_f1']} cov {m['coverage_mean']}",
                smoothing="ego_separated")))
    Image.fromarray(np.vstack([r[1] for r in rows])).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    for name in {best_name, summary["best"]}:
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main da3-layer-token {name} frame {INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                        os.path.join(seg, "frame_%04d.png"), "-c:v",
                        "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                        os.path.join(args.out, f"gt_vs_{name}.mp4")],
                       check=True, capture_output=True)
    print("DONE best", summary["best"], flush=True)


if __name__ == "__main__":
    main()
