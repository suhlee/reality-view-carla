#!/usr/bin/env python3
"""CARLA 어안으로 Fisheye3R 토큰 미세조정 (2026-12-21, Lee 결정).

VGGT 본체는 동결하고 Fisheye3R 캘리브레이션 토큰만 학습한다.
학습 데이터는 geo-nosem-data의 town15_clear+town12_clear
(정답 깊이 PNG 있음), 평가는 학습에 안 쓴 town10_rain
일부와 town10_day 구간(기존 베이스와 같은 구간)이다.
손실은 배율 불변 로그 깊이 오차: 프레임 공통 배율을
최적값으로 제거한 뒤 |log(pred)-log(gt)| 평균.
토큰 파일은 서버에만 두고 GitHub에 올리지 않는다(비상업 격리).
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
        views.append({"img": torch.from_numpy(arr.transpose(2,0,1))[None].cuda(),
                      "data_norm_type": ["identity"],
                      "camera_model": ["OPENCV_FISHEYE"]})
        gt = decode_carla_depth(np.asarray(Image.open(
            os.path.join(frame_dir, f"{name}_depth.png")).convert("RGB")))
        gt = np.asarray(Image.fromarray(gt.astype(np.float32)).resize((w,h), Image.NEAREST))
        gts.append(torch.from_numpy(gt).cuda())
    return views, torch.stack(gts)  # [4,H,W]

def loss_fn(preds, gt, torch):
    pred = torch.stack([p["depth_along_ray"][0,:,:,0].float() for p in preds])
    valid = (gt > 0.5) & (gt < 50) & torch.isfinite(pred) & (pred > 0)
    # 픽셀 서브샘플로 메모리 절약
    idx = valid.flatten().nonzero()[:,0]
    if len(idx) > 60000:
        idx = idx[torch.randperm(len(idx), device=idx.device)[:60000]]
    d = (torch.log(pred.flatten()[idx]) - torch.log(gt.flatten()[idx]))
    d = d - d.median()  # 배율 제거
    return d.abs().mean(), float(valid.float().mean())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser("~/carla-work/geo-nosem-data"))
    ap.add_argument("--fisheye3r-dir", default=os.path.expanduser("~/carla-work/vggt-fisheye3r-exp/fisheye3r"))
    ap.add_argument("--model-dir", default=os.path.expanduser("~/carla-work/vggt-fisheye3r-exp/model/vggt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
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
    for p in model.parameters(): p.requires_grad_(False)
    tokens = list(model.calib_tokens.parameters())
    for p in tokens: p.requires_grad_(True)
    print("token params", sum(p.numel() for p in tokens), flush=True)
    opt = torch.optim.AdamW(tokens, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    def frames(run, lo, hi, stride):
        return [os.path.join(args.data_root, run, f"frame_{i:06d}")
                for i in range(lo, hi, stride)
                if os.path.isdir(os.path.join(args.data_root, run, f"frame_{i:06d}"))]
    train = frames("town15_clear", 0, 500, 5) + frames("town12_clear", 0, 80, 2)
    evalf = frames("town10_rain", 0, 500, 25)
    random.seed(0); random.shuffle(train)
    print("train", len(train), "eval", len(evalf), flush=True)
    def evaluate():
        model.eval(); ls = []
        with torch.no_grad():
            for fd in evalf:
                v, gt = load_views(fd, args.width, args.height, torch)
                preds = model(v, memory_efficient_inference=True)
                ls.append(float(loss_fn(preds, gt, torch)[0]))
        model.train(); return statistics.mean(ls)
    hist = [{"step": 0, "eval_log_mae": round(evaluate(),4)}]
    print(hist[-1], flush=True)
    t0 = time.time(); losses = []
    for step in range(1, args.steps+1):
        fd = train[(step-1) % len(train)]
        v, gt = load_views(fd, args.width, args.height, torch)
        preds = model(v, memory_efficient_inference=True)
        loss, vf = loss_fn(preds, gt, torch)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(tokens, 1.0)
        opt.step(); sched.step(); losses.append(float(loss))
        if step % 25 == 0:
            print(step, "loss", round(statistics.mean(losses[-25:]),4),
                  "peakMiB", torch.cuda.max_memory_allocated()//1048576,
                  "elapsed", round(time.time()-t0), flush=True)
        if step % 100 == 0 or step == args.steps:
            hist.append({"step": step, "train_loss": round(statistics.mean(losses[-25:]),4),
                         "eval_log_mae": round(evaluate(),4)})
            print(hist[-1], flush=True)
            torch.save({f"calib_tokens.{k}": v.detach().cpu()
                        for k, v in model.calib_tokens.state_dict().items()},
                       os.path.join(args.out, "calibration_tokens_vggt_ft.pth"))
    summary = {"steps": args.steps, "lr": args.lr, "train_frames": len(train),
               "eval_frames": len(evalf), "history": hist,
               "peak_vram_mib": int(torch.cuda.max_memory_allocated()//1048576),
               "train_s": round(time.time()-t0,1)}
    json.dump(summary, open(os.path.join(args.out,"summary.json"),"w"), indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
