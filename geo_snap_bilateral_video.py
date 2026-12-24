#!/usr/bin/env python3
"""조합 재학습 헤드로 GT|결과 영상 재생성 (2026-12-24).

geo_depth_boundary_retrain.py 영상 단계가 base_best를 고정해
조합만 돌린 실행에서 실패한 것을 보완한다. 저장된 헤드
(head_post_snap_bilateral.pt 등)로 평가 수집만 다시 돌린다.
"""
import argparse, os, subprocess, sys
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
_cu13 = os.path.join(ROOT, "venv-da3/lib/python3.12/site-packages/"
                           "nvidia/cu13")
if "CUDA_HOME" not in os.environ and os.path.isdir(_cu13):
    os.environ["CUDA_HOME"] = _cu13

from geo_flicker import label_frame
from geo_gaussian_ceiling import INDICES, KEYS, evaluate_sequence, \
    render_gt_view
from geo_nosem import warmup_splat_kernel
import geo_gaussian_head2 as head2
from geo_video import _load_gt, _load_meta
from geo_dynamic_components import EVAL_RUN
from geo_cand_offset_expand import CandHead, make_gs
from geo_depth_boundary import VARIANTS
from geo_depth_boundary_retrain import collect_variant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True,
                    help="헤드가 있는 재학습 출력 폴더")
    ap.add_argument("--variants",
                    default="post_snap_bilateral,post_bilateral_snap")
    args = ap.parse_args()
    import torch
    from geo_sdxl_combo import make_depth_src
    print("warmup", warmup_splat_kernel(), flush=True)

    class A:
        da3_model = os.path.expanduser(
            "~/carla-work/da3-weights/DA3-BASE")
        model = "da3"; lora_file = ""
    da3 = make_depth_src("da3", A())
    dino = head2.DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    assert dino.ok
    dino.fit_pca_from_runs("geo-nosem-data/town15_clear",
                           list(range(0, 501, 25)))
    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    spec_head = {"flag": "none", "amp": (0.25, 0.25),
                 "reg": (0.03, 0.03)}
    for name in args.variants.split(","):
        items = collect_variant(da3, torch, dino, VARIANTS[name],
                                [(EVAL_RUN, KEYS)], is_eval=True)
        head = CandHead(torch, 32)
        head.net.load_state_dict(torch.load(
            os.path.join(args.out, f"head_{name}.pt")))
        renders = []
        for item in items:
            gs, feat, cand_t = make_gs(item, spec_head, torch)
            with torch.no_grad():
                head.apply(gs, feat, cand_t, 0.25, 0.25)
            renders.append(render_gt_view(gs, torch))
            del gs, feat, cand_t
            torch.cuda.empty_cache()
        m, imgs = evaluate_sequence(name, renders, gts, metas,
                                    [0.0] * len(renders))
        print("reproduced", name, m["ssim_mean"], flush=True)
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(imgs, gts)):
            Image.fromarray(label_frame(
                gt, img,
                f"main snap-bilateral-retrain {name} frame "
                f"{INDICES[n]}", smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18",
             os.path.join(args.out, f"gt_vs_{name}.mp4")],
            check=True, capture_output=True)
        print("video done", name, flush=True)
        del items, head
        torch.cuda.empty_cache()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
