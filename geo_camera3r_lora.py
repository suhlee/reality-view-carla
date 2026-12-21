#!/usr/bin/env python3
"""Camera3R 방식 LoRA 전문가 재현 실험 (2026-12-21, Lee 결정).

Camera3R은 별도 모델이 아니라 동결된 3R 본체(VGGT/MapAnything/
π³)에 카메라 종류별 LoRA 전문가를 붙이는 적응 프레임워크다.
공식 저장소 github.com/android-xr/camera3r는 2026-12-21 현재
404(비공개)라 공식 가중치를 쓸 수 없어, 논문 방식(본체 동결+
어안 전문가 LoRA, 약 0.5% 파라미터)을 VGGT 본체에 우리
구현으로 재현해 CARLA 어안으로 학습한다. Fisheye3R 토큰은
끄고(PINHOLE 라벨) LoRA 전문가만으로 적응시킨다.
VGGT 체크포인트는 비상업용이라 격리 실험 전용, 가중치·LoRA
파일은 서버에만 두고 GitHub에 올리지 않는다.
학습/평가 분리와 손실은 토큰 미세조정과 동일하다.
"""
import argparse, json, os, random, statistics, sys, time
import numpy as np
from geo_vggt_fisheye3r import inject_lora
from geo_vggt_token_ft import load_views, loss_fn

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser("~/carla-work/geo-nosem-data"))
    ap.add_argument("--fisheye3r-dir", default=os.path.expanduser("~/carla-work/vggt-fisheye3r-exp/fisheye3r"))
    ap.add_argument("--model-dir", default=os.path.expanduser("~/carla-work/vggt-fisheye3r-exp/model/vggt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--rank", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, args.fisheye3r_dir)
    import torch
    from inference import load_model
    model, cfg = load_model("vggt", args.model_dir, torch.device("cuda"))
    del model.model.point_head; del model.model.track_head
    torch.cuda.empty_cache()
    model.dtype = torch.float32
    model.calib_tokens = None  # 토큰 없이 LoRA 전문가만
    n = inject_lora(model, rank=args.rank)
    for p in model.parameters(): p.requires_grad_(False)
    lora = [p for name, p in model.named_parameters()
            if name.endswith(".A") or name.endswith(".B")]
    for p in lora: p.requires_grad_(True)
    print("lora modules", n, "params", sum(p.numel() for p in lora), flush=True)
    opt = torch.optim.AdamW(lora, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    def frames(run, lo, hi, stride):
        return [os.path.join(args.data_root, run, f"frame_{i:06d}")
                for i in range(lo, hi, stride)
                if os.path.isdir(os.path.join(args.data_root, run, f"frame_{i:06d}"))]
    train = frames("town15_clear", 0, 500, 5) + frames("town12_clear", 0, 80, 2)
    evalf = frames("town10_rain", 0, 500, 25)
    random.seed(0); random.shuffle(train)
    print("train", len(train), "eval", len(evalf), flush=True)
    def views_pinhole(fd):
        v, gt = load_views(fd, 392, 224, torch)
        for view in v: view["camera_model"] = ["PINHOLE"]
        return v, gt
    def evaluate():
        model.eval(); ls = []
        with torch.no_grad():
            for fd in evalf:
                v, gt = views_pinhole(fd)
                preds = model(v, memory_efficient_inference=True)
                ls.append(float(loss_fn(preds, gt, torch)[0]))
        model.train(); return statistics.mean(ls)
    hist = [{"step": 0, "eval_log_mae": round(evaluate(), 4)}]
    print(hist[-1], flush=True)
    t0 = time.time(); losses = []
    for step in range(1, args.steps + 1):
        fd = train[(step - 1) % len(train)]
        v, gt = views_pinhole(fd)
        preds = model(v, memory_efficient_inference=True)
        loss, vf = loss_fn(preds, gt, torch)
        # 깊이 평활 손실: 이웃 픽셀 로그 깊이 차이 억제(반점 완화)
        pred = torch.stack([p["depth_along_ray"][0, :, :, 0].float() for p in preds])
        lp = torch.log(pred.clamp(min=1e-3))
        smooth = (lp[:, :, 1:] - lp[:, :, :-1]).abs().mean() + (lp[:, 1:] - lp[:, :-1]).abs().mean()
        total = loss + 0.05 * smooth
        opt.zero_grad(); total.backward()
        torch.nn.utils.clip_grad_norm_(lora, 1.0)
        opt.step(); sched.step(); losses.append(float(loss))
        if step % 25 == 0:
            print(step, "loss", round(statistics.mean(losses[-25:]), 4),
                  "peakMiB", torch.cuda.max_memory_allocated() // 1048576,
                  "elapsed", round(time.time() - t0), flush=True)
        if step % 250 == 0 or step == args.steps:
            hist.append({"step": step, "train_loss": round(statistics.mean(losses[-25:]), 4),
                         "eval_log_mae": round(evaluate(), 4)})
            print(hist[-1], flush=True)
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()
                        if k.endswith(".A") or k.endswith(".B")},
                       os.path.join(args.out, "camera3r_lora_vggt.pth"))
    summary = {"steps": args.steps, "lr": args.lr, "rank": args.rank,
               "lora_modules": n, "lora_params": sum(p.numel() for p in lora),
               "train_frames": len(train), "eval_frames": len(evalf),
               "history": hist,
               "peak_vram_mib": int(torch.cuda.max_memory_allocated() // 1048576),
               "train_s": round(time.time() - t0, 1)}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
