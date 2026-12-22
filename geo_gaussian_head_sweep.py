#!/usr/bin/env python3
"""메인 트랙: 가우시안 헤드 D 오프셋 진폭·규제 스윕 (2026-12-22).

D offset(진폭 0.15m, 오프셋 벌점 0.01)이 게이트 통과 0.6037.
진폭을 키우면 깊이 오차 보정이 더 되는지, 번짐으로 점수를 사는지,
벌점을 조절하면 상한이 어디인지 분리해 본다. 같은 1200스텝,
같은 학습 272장/평가 town10_day 분리, 자차 마스크 손실.
"""
import argparse, json, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)

from geo_ego_separated import ego_pixel_mask
from geo_flicker import label_frame
from geo_gaussian_ceiling import INDICES, KEYS, evaluate_sequence
from geo_gaussian_head2 import (FEAT_DIMS, TRAIN_RUNS, EVAL_RUN, DinoFeaturizer,
                                Head2, collect, make_gs, train)
from geo_video import _load_gt, _load_meta

# (이름, 오프셋 진폭 m, 오프셋 벌점)
VARIANTS = [
    ("amp010_reg001", 0.10, 0.01),
    ("amp015_reg001", 0.15, 0.01),
    ("amp025_reg001", 0.25, 0.01),
    ("amp035_reg001", 0.35, 0.01),
    ("amp015_reg0003", 0.15, 0.003),
    ("amp015_reg003", 0.15, 0.03),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--variants", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    from geo_nosem import PointCacheGpu, warmup_splat_kernel
    from geo_sdxl_combo import make_depth_src
    print("warmup", warmup_splat_kernel(), flush=True)
    print("gpu", torch.cuda.get_device_name(0), flush=True)

    class A:
        da3_model = os.path.expanduser("~/carla-work/da3-weights/DA3-BASE")
        model = "da3"; lora_file = ""
    cache = PointCacheGpu(make_depth_src("da3", A()))
    dino = DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    if dino.ok:
        dino.fit_pca_from_runs(TRAIN_RUNS[0][0], TRAIN_RUNS[0][1][:20])
    train_data = []
    for run, idx in TRAIN_RUNS:
        train_data += collect(cache, run, idx, dino)
    eval_data = collect(cache, EVAL_RUN, KEYS, dino)
    cache.clear(); torch.cuda.empty_cache()

    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    summary = {"train_frames": len(train_data), "dino_used": bool(dino.ok),
               "steps": args.steps, "variants": {}}
    images = {}

    def evaluate(name, head=None):
        renders, ms = [], []
        for item in eval_data:
            t0 = time.perf_counter()
            gs, feat = make_gs(item, "offset", dino, torch)
            if head is not None:
                with torch.no_grad():
                    head.apply(gs, feat)
            from geo_gaussian_ceiling import render_gt_view
            renders.append(render_gt_view(gs, torch))
            ms.append((time.perf_counter() - t0) * 1000)
            del gs, feat; torch.cuda.empty_cache()
        m, imgs = evaluate_sequence(name, renders, gts, metas, ms)
        m["render_median_ms"] = round(statistics.median(ms), 1)
        summary["variants"][name] = m
        images[name] = imgs
        print("eval", name, m, flush=True)
        return m

    rule = evaluate("rule")
    variants = VARIANTS
    if args.variants:
        want = set(args.variants.split(","))
        variants = [v for v in VARIANTS if v[0] in want]
    for name, amp, reg in variants:
        head = Head2(torch, FEAT_DIMS["offset"], offset=True, offset_amp=amp)
        losses = train(head, train_data, "offset", dino, args.steps, torch,
                       offset_reg=reg)
        m = evaluate(name, head)
        m["offset_amp"] = amp; m["offset_reg"] = reg
        m["delta_vs_rule"] = round(m["ssim_mean"] - rule["ssim_mean"], 4)
        m["edge_key_retention_vs_rule"] = round(
            m["edge_f1_key"] / max(rule["edge_f1_key"], 1e-9), 4)
        m["loss_first100"] = round(statistics.mean(losses[:100]), 5)
        m["loss_last100"] = round(statistics.mean(losses[-100:]), 5)
        # 오프셋 포화 진단: 평가 프레임에서 tanh 출력 분포
        sats = []
        for item in eval_data[:5]:
            gs, feat = make_gs(item, "offset", dino, torch)
            with torch.no_grad():
                d = head.net(feat)
            sats.append(torch.tanh(d[:, 2:5]).abs().mean().item())
            del gs, feat; torch.cuda.empty_cache()
        m["offset_tanh_abs_mean"] = round(statistics.mean(sats), 4)
        torch.save(head.net.state_dict(),
                   os.path.join(args.out, f"head_{name}.pt"))
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print("variant done", name, m["ssim_mean"], flush=True)

    print("SUMMARY", json.dumps(
        {k: v["ssim_mean"] for k, v in summary["variants"].items()}),
        flush=True)
    mid = len(INDICES) // 2
    rows = []
    for name, imgs in images.items():
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], imgs[mid],
            f"main head-sweep {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    best = max((k for k in images if k != "rule"),
               key=lambda k: summary["variants"][k]["ssim_mean"],
               default="rule")
    for name in ("rule", best):
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main head-sweep {name} frame {INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18",
             os.path.join(args.out, f"gt_vs_{name}.mp4")],
            check=True, capture_output=True)
    print("DONE best", best, flush=True)


if __name__ == "__main__":
    main()
