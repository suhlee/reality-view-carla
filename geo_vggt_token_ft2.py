#!/usr/bin/env python3
"""서브 트랙: 4번 VGGT 토큰 확장 학습 (2026-12-22 Lee 지시).

기존 미세조정 토큰(ft1000, town15+12 140프레임 1000스텝)에서 이어
더 많은 프레임·스텝으로 학습한다. 변형:
- plain: 배율 불변 로그 깊이 손실만 (기존과 동일)
- smooth: 깊이 기울기(경계) 손실 추가 — 반점 노이즈 완화 목적.
  예측 로그 깊이 기울기가 정답 기울기와 어긋나는 만큼 벌점.
학습 구간과 평가 구간 분리: 학습 town15/town12, 깊이 평가는
학습에 안 쓴 town12 뒤쪽 프레임, 화면 평가는 town10_day 구간.
토큰 파일은 서버에만, GitHub 금지(비상업 격리).
"""
import argparse, json, os, random, statistics, sys, time
import numpy as np
from PIL import Image
from da3_depth import CAMERAS
from da3_multiview import decode_carla_depth


def load_views(frame_dir, w, h, torch):
    views, gts = [], []
    for name in CAMERAS:
        img = Image.open(os.path.join(frame_dir, f"{name}.png")).convert("RGB")
        arr = np.asarray(img.resize((w, h), Image.BILINEAR)).astype(np.float32) / 255.0
        views.append({"img": torch.from_numpy(arr.transpose(2, 0, 1))[None].cuda(),
                      "data_norm_type": ["identity"],
                      "camera_model": ["OPENCV_FISHEYE"]})
        gt = decode_carla_depth(np.asarray(Image.open(
            os.path.join(frame_dir, f"{name}_depth.png")).convert("RGB")))
        gt = np.asarray(Image.fromarray(gt.astype(np.float32)).resize((w, h), Image.NEAREST))
        gts.append(torch.from_numpy(gt).cuda())
    return views, torch.stack(gts)


def loss_fn(preds, gt, torch, smooth_w=0.0):
    pred = torch.stack([p["depth_along_ray"][0, :, :, 0].float() for p in preds])
    valid = (gt > 0.5) & (gt < 50) & torch.isfinite(pred) & (pred > 0)
    idx = valid.flatten().nonzero()[:, 0]
    if len(idx) > 60000:
        idx = idx[torch.randperm(len(idx), device=idx.device)[:60000]]
    d = torch.log(pred.flatten()[idx]) - torch.log(gt.flatten()[idx])
    d = d - d.median()
    loss = d.abs().mean()
    if smooth_w > 0:
        lp = torch.log(pred.clamp(min=1e-3))
        lg = torch.log(gt.clamp(min=1e-3))
        # 배율 차이는 기울기에서 사라진다
        gx = (lp[:, :, 1:] - lp[:, :, :-1]) - (lg[:, :, 1:] - lg[:, :, :-1])
        gy = (lp[:, 1:, :] - lp[:, :-1, :]) - (lg[:, 1:, :] - lg[:, :-1, :])
        vx = valid[:, :, 1:] & valid[:, :, :-1]
        vy = valid[:, 1:, :] & valid[:, :-1, :]
        # 정답 경계가 큰 곳(물체 경계)은 제외해 윤곽을 뭉개지 않는다
        vx = vx & ((lg[:, :, 1:] - lg[:, :, :-1]).abs() < 0.3)
        vy = vy & ((lg[:, 1:, :] - lg[:, :-1, :]).abs() < 0.3)
        sl = gx[vx].abs().mean() + gy[vy].abs().mean()
        loss = loss + smooth_w * sl
    return loss, float(valid.float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser("~/carla-work/sub-train-data"))
    ap.add_argument("--fisheye3r-dir", default=os.path.expanduser("~/carla-work/vggt-fisheye3r-exp/fisheye3r"))
    ap.add_argument("--model-dir", default=os.path.expanduser("~/carla-work/vggt-fisheye3r-exp/model/vggt"))
    ap.add_argument("--init-token", default=os.path.expanduser(
        "~/carla-work/vggt-token-ft1000/calibration_tokens_vggt_ft.pth"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--smooth-w", type=float, default=0.0)
    ap.add_argument("--width", type=int, default=392)
    ap.add_argument("--height", type=int, default=224)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, args.fisheye3r_dir)
    import torch
    from inference import load_model
    model, cfg = load_model("vggt", args.model_dir, torch.device("cuda"))
    del model.model.point_head; del model.model.track_head
    torch.cuda.empty_cache()
    model.dtype = torch.float32
    if args.init_token and os.path.isfile(args.init_token):
        ckpt = torch.load(args.init_token, map_location="cuda", weights_only=True)
        model.calib_tokens.load_state_dict(
            {k.removeprefix("calib_tokens."): v for k, v in ckpt.items()})
        print("init token", args.init_token, flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    tokens = list(model.calib_tokens.parameters())
    for p in tokens:
        p.requires_grad_(True)
    print("token params", sum(p.numel() for p in tokens), flush=True)
    opt = torch.optim.AdamW(tokens, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    def frames(run, lo, hi, stride):
        return [os.path.join(args.data_root, run, f"frame_{i:06d}")
                for i in range(lo, hi, stride)
                if os.path.isdir(os.path.join(args.data_root, run, f"frame_{i:06d}"))]

    train = frames("town15_clear", 0, 400, 2) + frames("town12_clear", 0, 300, 2)
    evalf = frames("town12_clear", 300, 400, 5) + frames("town15_clear", 400, 500, 5)
    random.seed(0); random.shuffle(train)
    print("train", len(train), "eval", len(evalf), flush=True)
    assert train and evalf, "학습/평가 데이터 없음"

    def evaluate():
        model.eval(); ls = []
        with torch.no_grad():
            for fd in evalf:
                v, gt = load_views(fd, args.width, args.height, torch)
                preds = model(v, memory_efficient_inference=True)
                ls.append(float(loss_fn(preds, gt, torch)[0]))
        model.train(); return statistics.mean(ls)

    def save(tag):
        torch.save({f"calib_tokens.{k}": v.detach().cpu()
                    for k, v in model.calib_tokens.state_dict().items()},
                   os.path.join(args.out, f"calibration_tokens_vggt_{tag}.pth"))

    hist = [{"step": 0, "eval_log_mae": round(evaluate(), 4)}]
    print(hist[-1], flush=True)
    t0 = time.time(); losses = []
    for step in range(1, args.steps + 1):
        fd = train[(step - 1) % len(train)]
        v, gt = load_views(fd, args.width, args.height, torch)
        preds = model(v, memory_efficient_inference=True)
        loss, vf = loss_fn(preds, gt, torch, args.smooth_w)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(tokens, 1.0)
        opt.step(); sched.step(); losses.append(float(loss))
        if step % 100 == 0:
            print(step, "loss", round(statistics.mean(losses[-100:]), 4),
                  "peakMiB", torch.cuda.max_memory_allocated() // 1048576,
                  "elapsed", round(time.time() - t0), flush=True)
        if step % 500 == 0 or step == args.steps:
            hist.append({"step": step,
                         "train_loss": round(statistics.mean(losses[-100:]), 4),
                         "eval_log_mae": round(evaluate(), 4)})
            print(hist[-1], flush=True)
            save(f"ft2_{step}")
    summary = {"steps": args.steps, "lr": args.lr, "smooth_w": args.smooth_w,
               "init_token": os.path.basename(args.init_token),
               "train_frames": len(train), "eval_frames": len(evalf),
               "history": hist,
               "peak_vram_mib": int(torch.cuda.max_memory_allocated() // 1048576),
               "train_s": round(time.time() - t0, 1)}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
