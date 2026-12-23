#!/usr/bin/env python3
"""메인: MapAnything 펼친뷰+자세·광선 점구름 + 가우시안 헤드 재학습.

깊이 개선 2부에서 MapAnything 점구름 0.594~0.597(헤드 없음).
DA3에서 헤드가 +0.029였으므로 같은 예산(학습 580장 town15+town12,
2400스텝, 시드 1234, 규제 0.03)으로 헤드를 MapAnything 점 분포에
재학습해 본선 0.6041/0.6061 교체 가능 여부를 본다.
팔: 규칙 conf0.65/1.0, 헤드 conf0.65 진폭0.25/0.15, 헤드 conf1.0 진폭0.25.
현재 프레임만(DA3 헤드와 동일 조합), DINO 거울상 수정본 사용.
평가 town10_day 표시 50프레임, 자차 분리.
"""
import argparse, json, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
_cu13 = os.path.join(ROOT, "venv-da3/lib/python3.12/site-packages/nvidia/cu13")
if "CUDA_HOME" not in os.environ and os.path.isdir(_cu13):
    os.environ["CUDA_HOME"] = _cu13

from geo_flicker import label_frame
from geo_gaussian_ceiling import INDICES, KEYS, evaluate_sequence, render_gt_view
from geo_nosem import warmup_splat_kernel
from geo_3dgs_render import build_gaussians
from geo_gaussian_head import features as base_features
import geo_gaussian_head2 as head2
from geo_sidecar_rescue import sidecar_diag
from geo_video import _load_gt, _load_meta
from geo_dynamic_components import EVAL_RUN
from geo_cand_offset_expand import CandHead, make_gs, sample_dino, train_arm
from geo_depth_unfold_models import UnfoldNet, fuse_frame, frame_points
from geo_depth_boundary_retrain import geom_features_gpu

TRAIN_RUNS = [("geo-nosem-data/town15_clear", list(range(0, 501))),
              ("geo-nosem-data/town12_clear", list(range(0, 82)))]


CACHE_DIR = None


def collect(net, torch, dino, conf_keep, runs):
    items = []
    for run, indices in runs:
        for idx in indices:
            if not os.path.isdir(os.path.join(ROOT, run, f"frame_{idx:06d}")):
                continue
            fused = None
            cache_path = None
            if CACHE_DIR:
                cache_path = os.path.join(
                    CACHE_DIR, run.replace("/", "_") + f"_{idx:06d}.npz")
                if os.path.exists(cache_path):
                    z = np.load(cache_path)
                    fused = {c: {"depth": z[c + "_d"].astype(np.float32),
                                 "conf": z[c + "_c"].astype(np.float32),
                                 "rgb": z[c + "_r"]}
                             for c in ("front", "rear", "left", "right")}
            if fused is None:
                fused, _ = fuse_frame(net, run, idx, "all16", "rays_pose")
                if cache_path:
                    np.savez_compressed(cache_path, **{
                        f"{c}_{k}": (np.clip(fused[c][key],-60000,60000).astype(np.float16)
                                     if k != "r" else fused[c][key])
                        for c in fused
                        for k, key in (("d", "depth"), ("c", "conf"),
                                       ("r", "rgb"))})
            pts, cols = frame_points(fused, conf_keep)
            del fused
            g = build_gaussians(pts.astype(np.float32),
                                np.clip(cols, 0, 255).astype(np.uint8),
                                scale_mode="iso_dist", opacity=0.15,
                                dist_coef=0.009, max_gaussians=1500000)
            torch.cuda.empty_cache()
            maps = dino.patch_maps(run, idx)
            items.append({
                "run": run, "index": idx, "g": g,
                "gt": _load_gt(ROOT, run, idx),
                "base": base_features(g["means"], g["colors"] * 255, g["scales"]),
                "geom": geom_features_gpu(torch, g["means"]),
                "dino_fixed": sample_dino(dino, maps, g["means"], mirror=False),
                "cand": np.zeros(len(g["means"]), bool),
                "oracle": np.zeros(len(g["means"]), bool)})
            if len(items) % 100 == 0:
                print("collect", conf_keep, len(items), flush=True)
    torch.cuda.empty_cache()
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    global CACHE_DIR
    CACHE_DIR = os.path.join(args.out, "fused-cache")
    os.makedirs(CACHE_DIR, exist_ok=True)
    import torch
    print("warmup", warmup_splat_kernel(), flush=True)
    net = UnfoldNet("mapanything")
    dino = head2.DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    assert dino.ok
    dino.fit_pca_from_runs("geo-nosem-data/town15_clear", list(range(0, 501, 25)))

    if args.smoke:
        items = collect(net, torch, dino, 0.65, [(EVAL_RUN, KEYS[:2])])
        print("SMOKE items", len(items), "gaussians",
              [len(i["g"]["means"]) for i in items],
              "infer_ms", net.infer_ms, flush=True)
        torch.manual_seed(1234)
        head = CandHead(torch, 32)
        spec = {"flag": "none", "amp": (0.25, 0.25), "reg": (0.03, 0.03)}
        losses = train_arm(head, items, spec, 2, torch)
        print("SMOKE train losses", losses, flush=True)
        return

    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    summary = {"variants": {}, "steps": args.steps,
               "model": "mapanything all16 rays_pose",
               "da3_ref": {"best": 0.6041, "boundary_snap": 0.6061,
                           "rule": 0.5903, "pointcloud": 0.5753}}
    images = {}

    def save():
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    def evaluate(name, eval_items, head, amp):
        spec = {"flag": "none", "amp": (amp, amp), "reg": (0.03, 0.03)}
        renders, ms = [], []
        for item in eval_items:
            t1 = time.perf_counter()
            gs, feat, cand_t = make_gs(item, spec, torch)
            if head is not None:
                with torch.no_grad():
                    head.apply(gs, feat, cand_t, amp, amp)
            renders.append(render_gt_view(gs, torch))
            ms.append((time.perf_counter() - t1) * 1000)
            del gs, feat, cand_t
            torch.cuda.empty_cache()
        m, imgs = evaluate_sequence(name, renders, gts, metas, ms)
        m["sidecar"] = sidecar_diag(imgs, gts)
        m["render_median_ms"] = round(statistics.median(ms), 1)
        m["infer_median_ms"] = round(statistics.median(net.infer_ms), 1) \
            if net.infer_ms else None
        summary["variants"][name] = m
        images[name] = imgs
        print("eval", name, m["ssim_mean"], "edge_key", m["edge_f1_key"],
              "cov", m["coverage_mean"], "sidecar", m["sidecar"]["mae"],
              flush=True)
        save()
        return m

    for conf_keep, amps in ((0.65, (0.25, 0.15)), (1.0, (0.25,))):
        tag = f"conf{int(conf_keep*100)}"
        t0 = time.perf_counter()
        train_items = collect(net, torch, dino, conf_keep, TRAIN_RUNS)
        print(tag, "train items", len(train_items),
              "collect_s", round(time.perf_counter() - t0, 1), flush=True)
        heads = {}
        for amp in amps:
            spec = {"flag": "none", "amp": (amp, amp), "reg": (0.03, 0.03)}
            torch.manual_seed(1234)
            head = CandHead(torch, 32)
            t0 = time.perf_counter()
            losses = train_arm(head, train_items, spec, args.steps, torch)
            name = f"head_{tag}_amp{int(amp*100):02d}"
            torch.save(head.net.state_dict(),
                       os.path.join(args.out, f"{name}.pt"))
            heads[name] = (head, amp, losses, time.perf_counter() - t0)
            print(name, "trained", flush=True)
        del train_items
        torch.cuda.empty_cache()
        eval_items = collect(net, torch, dino, conf_keep, [(EVAL_RUN, KEYS)])
        evaluate(f"rule_{tag}", eval_items, None, 0.25)
        for name, (head, amp, losses, train_s) in heads.items():
            m = evaluate(name, eval_items, head, amp)
            m["train_s"] = round(train_s, 1)
            m["loss_first100"] = round(statistics.mean(losses[:100]), 5)
            m["loss_last100"] = round(statistics.mean(losses[-100:]), 5)
            save()
            del head
        del eval_items, heads
        torch.cuda.empty_cache()

    print("SUMMARY", json.dumps(
        {k: v["ssim_mean"] for k, v in summary["variants"].items()}),
        flush=True)
    mid = len(INDICES) // 2
    rows = []
    for name, imgs in images.items():
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], imgs[mid],
            f"main mapanything-head {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "compare_frame25.jpg"), quality=88)
    ranked = sorted(images, key=lambda n: -summary["variants"][n]["ssim_mean"])
    for name in ranked[:2]:
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main mapanything-head {name} frame {INDICES[n]}",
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
