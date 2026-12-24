#!/usr/bin/env python3
"""헤드 초기화 + 여러 사진 장면별 최적화 쌓기 (2026-12-24, 메인).

여러 사진 규제 최적화 100스텝이 규칙 초기화에서 +0.005를 줬다.
본선 가우시안 헤드(위치 보정 포함) 초기화 위에 얹어도 쌓이는지
같은 구간/게이트로 잰다. 헤드는 gaussian-head2-out/head_offset.pt
(D 단계, 표시 0.6037 기록)이며 DINO PCA는 학습 구간 town15
20프레임으로 다시 맞춘다(원 실험과 동일).
"""
import argparse, json, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
_cu13 = os.path.join(ROOT, "venv-da3/lib/python3.12/site-packages/"
                           "nvidia/cu13")
if "CUDA_HOME" not in os.environ and os.path.isdir(_cu13):
    os.environ["CUDA_HOME"] = _cu13

from geo_ego_separated import composite_ego_opaque
from geo_flicker import label_frame
from geo_gaussian_ceiling import (INDICES, KEYS, KEY_POS, RUN,
                                  evaluate_sequence, render_gt_view)
from geo_gaussian_head2 import (FEAT_DIMS, TRAIN_RUNS, DinoFeaturizer,
                                Head2, collect, make_gs)
from geo_multiphoto_ceiling import ARMS, optimize_multi
from geo_video import _load_gt, _load_meta

STACK_ARMS = {
    "head": None,
    "head_past_gentle100": ARMS["past_gentle100"],
    "head_both_gentle100": ARMS["both_gentle100"],
    "head_both_gentle50": dict(ARMS["both_gentle100"], steps=50),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--head", default=os.path.expanduser(
        "~/carla-work/gaussian-head2-out/head_offset.pt"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    from geo_nosem import PointCacheGpu, warmup_splat_kernel
    from geo_sdxl_combo import make_depth_src
    print("warmup", warmup_splat_kernel(), flush=True)

    class A:
        da3_model = os.path.expanduser("~/carla-work/da3-weights/DA3-BASE")
        model = "da3"
        lora_file = ""
    cache = PointCacheGpu(make_depth_src("da3", A()))
    dino = DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    if dino.ok:
        dino.fit_pca_from_runs(TRAIN_RUNS[0][0], TRAIN_RUNS[0][1][:20])
    eval_data = collect(cache, RUN, KEYS, dino)
    cache.clear()
    torch.cuda.empty_cache()
    head = Head2(torch, FEAT_DIMS["offset"], offset=True)
    head.net.load_state_dict(torch.load(args.head, map_location="cuda"))
    head.net.eval()

    gts = [_load_gt(ROOT, RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, RUN, i) for i in INDICES]
    summary, images = {"arms": {}}, {}
    for name, arm in STACK_ARMS.items():
        renders, opt_ms = [], []
        for ki, index in enumerate(KEYS):
            gs, feat = make_gs(eval_data[ki], "offset", dino, torch)
            with torch.no_grad():
                head.apply(gs, feat)
            # 헤드 적용값을 최적화 초기값/규제 기준으로 삼는다.
            gs.means0 = gs.means.detach().clone()
            gs.log_scales0 = gs.log_scales.detach().clone()
            gs.op_logit0 = gs.op_logit.detach().clone()
            gs.col_logit0 = gs.col_logit.detach().clone()
            gs.means = torch.nn.Parameter(gs.means.detach().clone())
            gs.log_scales = torch.nn.Parameter(
                gs.log_scales.detach().clone())
            gs.op_logit = torch.nn.Parameter(
                gs.op_logit.detach().clone())
            gs.col_logit = torch.nn.Parameter(
                gs.col_logit.detach().clone())
            t0 = time.perf_counter()
            if arm is not None:
                optimize_multi(gs, index, arm, gts[KEY_POS[ki]], torch)
            opt_ms.append((time.perf_counter() - t0) * 1000)
            renders.append(render_gt_view(gs, torch))
            del gs, feat
            torch.cuda.empty_cache()
            print(name, "key", ki + 1, "/", len(KEYS),
                  "opt_ms", round(opt_ms[-1]), flush=True)
        m, imgs = evaluate_sequence(name, renders, gts, metas, opt_ms)
        m["opt_median_ms_per_key"] = round(statistics.median(opt_ms), 1)
        summary["arms"][name] = m
        images[name] = imgs
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    print("SUMMARY", json.dumps(
        {k: v["ssim_mean"] for k, v in summary["arms"].items()}),
        flush=True)
    mid = len(INDICES) // 2
    rows = [label_frame(gts[mid], imgs[mid],
                        f"head-stack {name} SSIM "
                        f"{summary['arms'][name]['ssim_mean']}",
                        smoothing="ego_separated")
            for name, imgs in images.items()]
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    for name, imgs in images.items():
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(imgs, gts)):
            Image.fromarray(label_frame(
                gt, img, f"head-stack {name} frame {INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18",
             os.path.join(args.out, f"gt_vs_{name}.mp4")],
            check=True, capture_output=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
