#!/usr/bin/env python3
"""F안 후속 분리: 키프레임 채움 vs 중간 워핑 프레임 채움, ema 상호작용.

1차에서 learned/temporal이 크게 떨어졌는데 둘 다 중간 프레임에
학습 채움을 적용한 팔이었다. 키만/중간만 분리하고, 오라클 중간
프레임이 왜 떨어지는지 ema 전후 프레임별 SSIM으로 확인한다.
캐시(cache_eval.npz)와 학습된 채움 모델을 재사용한다.
"""
import argparse, json, os, sys
import numpy as np
from PIL import Image
ROOT = os.path.expanduser("~/carla-work"); sys.path.insert(0, ROOT)
_cu = os.path.join(ROOT, "venv-da3/lib/python3.12/site-packages/nvidia/cu13")
if "CUDA_HOME" not in os.environ and os.path.isdir(_cu):
    os.environ["CUDA_HOME"] = _cu
from geo_f_coverage_fill import (make_unet, predict_fill, forward_warp_raw,
                                 dilate, EVAL_RUN, W, H)
from geo_gaussian_ceiling import INDICES, KEYS, KEY_POS
from geo_ego_separated import ego_pixel_mask, composite_sequence_opaque, \
    composite_ego_opaque, coverage_with_ego
from geo_flicker import ema_sequence, label_frame
from geo_night_gap import sequence_metrics
from geo_splat import edge_f1
from geo_sidecar_rescue import sidecar_diag
from geo_video import _load_gt, _load_meta
from geo_inpaint import fill_holes
from geo_slerp import interpolate_pose, pose_rt
from geo_da3 import image_metrics
import subprocess


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch
    ev = {k: np.load(os.path.join(args.out, "cache_eval.npz"))[k]
          for k in np.load(os.path.join(args.out, "cache_eval.npz")).files}
    ego = ego_pixel_mask()
    alphas = ev["alpha"].astype(np.float32)
    holes = (alphas < 0.5) & ~ego[None]
    nets = {}
    for key, mode, seed in [("full0", "full", 0), ("full1", "full", 1),
                            ("raw0", "raw", 0)]:
        net = make_unet(torch, 8 if mode == "full" else 5)
        net.load_state_dict(torch.load(os.path.join(
            args.out, f"fill_{mode}_{seed}.pt"), map_location="cuda"))
        net.eval(); nets[key] = (net, mode)
    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    key_gts = [gts[n] for n in KEY_POS]
    warp = {}
    for ki, n in enumerate(KEY_POS[:-1]):
        if n + 1 in KEY_POS:
            continue
        pose = interpolate_pose(metas[n], metas[n + 2], 0.5, mode="slerp")
        wimg, wfilled = forward_warp_raw(ev["harm"][ki], ev["zbuf"][ki],
                                         metas[n], pose)
        wh = ~wfilled & ~ego
        warp[n + 1] = (wimg, wh, fill_holes(wimg, ~wfilled, "harmonic_fast"))
    temporal_key = []
    for ki, n in enumerate(KEY_POS):
        acc = np.zeros((H, W, 3), np.float64); cnt = np.zeros((H, W), np.float64)
        for kj in (ki - 1, ki + 1):
            if 0 <= kj < len(KEY_POS):
                wimg, wfilled = forward_warp_raw(
                    ev["harm"][kj], ev["zbuf"][kj], metas[KEY_POS[kj]],
                    pose_rt(metas[n]))
                acc += wimg.astype(np.float64) * wfilled[..., None]
                cnt += wfilled
        temporal_key.append((acc, cnt))

    def learned_key(ki, net_key="full0", mask=None, base=None):
        net, mode = nets[net_key]
        return predict_fill(torch, net,
                            ev["harm"][ki] if base is None else base,
                            ev["raw"][ki],
                            holes[ki] if mask is None else mask,
                            alphas[ki], mode)

    def key_img(name, ki):
        harm, gt, hole = ev["harm"][ki], key_gts[ki], holes[ki]
        if name.endswith("_warp_only") or name == "base_harmonic":
            return harm
        if name.startswith("oracle_key") or name == "oracle_all":
            out = harm.copy(); out[hole] = gt[hole]; return out
        if name == "oracle_alpha08_key":
            m = (alphas[ki] < 0.8) & ~ego
            out = harm.copy(); out[m] = gt[m]; return out
        if name.startswith("temporal"):
            acc, cnt = temporal_key[ki]
            out = harm.copy(); sel = hole & (cnt > 0)
            out[sel] = np.clip(acc[sel] / cnt[sel][:, None], 0, 255).astype(np.uint8)
            if name == "temporal_key_only":
                return out
            return learned_key(ki, mask=hole & (cnt == 0), base=out)
        if name == "learned_alpha08_key":
            return learned_key(ki, mask=(alphas[ki] < 0.8) & ~ego)
        if name == "learned_dilate3_key":
            return learned_key(ki, mask=dilate(hole, 3) & ~ego)
        if name == "learned_seed1_key":
            return learned_key(ki, "full1")
        if name == "learned_raw_key":
            return learned_key(ki, "raw0")
        return learned_key(ki)  # learned_key_only / learned_all

    def warp_img(name, n):
        wimg, wh, wharm = warp[n]
        if name in ("oracle_warp_only", "oracle_all"):
            out = wharm.copy(); out[wh] = gts[n][wh]; return out
        if name in ("learned_warp_only", "learned_all"):
            net, mode = nets["full0"]
            return predict_fill(torch, net, wharm, wimg, wh,
                                (~wh).astype(np.float32), mode)
        return wharm

    arms = ["base_harmonic", "oracle_key_only", "oracle_warp_only",
            "oracle_all", "oracle_alpha08_key", "learned_key_only",
            "learned_seed1_key", "learned_raw_key", "learned_alpha08_key",
            "learned_dilate3_key", "learned_warp_only", "learned_all",
            "temporal_key_only", "temporal_learned_key"]
    summary = {"variants": {}}
    images = {}
    for name in arms:
        seq = [None] * len(INDICES); covs = [None] * len(INDICES)
        key_imgs = []
        for ki, n in enumerate(KEY_POS):
            img = key_img(name, ki); key_imgs.append(img); seq[n] = img
            covs[n] = coverage_with_ego(float((alphas[ki] >= 0.5).mean()))
        for n, (wimg, wh, wharm) in warp.items():
            seq[n] = warp_img(name, n)
            covs[n] = coverage_with_ego(1.0 - float(wh.mean()))  # ego는 워핑에서 채워짐
        # ema 전 프레임별 SSIM (자차 합성 후) 키/중간 분리
        pre = [image_metrics(composite_ego_opaque(s), g, s)["ssim_gt"]
               for s, g in zip(seq, gts)]
        imgs = composite_sequence_opaque(ema_sequence(seq, 0.5))
        post = [image_metrics(im, g, im)["ssim_gt"]
                for im, g in zip(imgs, gts)]
        m = sequence_metrics(imgs, gts, covs, [0])
        m.pop("rows", None); m.pop("keyframe_median_ms", None)
        m["edge_f1"] = round(float(np.mean([edge_f1(im, gt)
                                            for im, gt in zip(imgs, gts)])), 4)
        m["edge_f1_key"] = round(float(np.mean(
            [edge_f1(composite_ego_opaque(im), gt)
             for im, gt in zip(key_imgs, key_gts)])), 4)
        m["sidecar"] = sidecar_diag(imgs, gts)
        m["ssim_pre_ema_key"] = round(float(np.mean([pre[n] for n in KEY_POS])), 4)
        m["ssim_pre_ema_mid"] = round(float(np.mean(
            [pre[n] for n in warp])), 4)
        m["ssim_post_ema_key"] = round(float(np.mean([post[n] for n in KEY_POS])), 4)
        m["ssim_post_ema_mid"] = round(float(np.mean(
            [post[n] for n in warp])), 4)
        summary["variants"][name] = m; images[name] = imgs
        print("eval", name, m["ssim_mean"], "pre_key", m["ssim_pre_ema_key"],
              "pre_mid", m["ssim_pre_ema_mid"], "post_key",
              m["ssim_post_ema_key"], "post_mid", m["ssim_post_ema_mid"],
              flush=True)
    # 중간 구멍 MAE: harmonic vs learned vs GT(0)
    hm, lm = [], []
    for n, (wimg, wh, wharm) in warp.items():
        d = np.abs(wharm.astype(np.float32) - gts[n].astype(np.float32)).mean(-1)
        hm.append(float(d[wh].mean()))
        filled = warp_img("learned_warp_only", n)
        d2 = np.abs(filled.astype(np.float32) - gts[n].astype(np.float32)).mean(-1)
        lm.append(float(d2[wh].mean()))
    summary["warp_hole_mae"] = {"harmonic": round(float(np.mean(hm)), 2),
                                "learned": round(float(np.mean(lm)), 2),
                                "hole_frac": round(float(np.mean(
                                    [v[1].mean() for v in warp.values()])), 4)}
    base = summary["variants"]["base_harmonic"]
    for name, m in summary["variants"].items():
        m["delta_ssim_vs_base"] = round(m["ssim_mean"] - base["ssim_mean"], 4)
    with open(os.path.join(args.out, "summary_follow.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    mid = len(INDICES) // 2
    show = ["base_harmonic", "oracle_key_only", "learned_key_only",
            "learned_all", "temporal_key_only"]
    rows = [label_frame(gts[mid], images[n][mid],
                        f"main F follow {n} SSIM "
                        f"{summary['variants'][n]['ssim_mean']}",
                        smoothing="ego_separated") for n in show]
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "compare_follow_frame25.jpg"), quality=88)
    for name in ["learned_key_only"]:
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for i, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main F follow {name} frame {INDICES[i]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{i:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                        os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "18",
                        os.path.join(args.out, f"gt_vs_{name}.mp4")],
                       check=True, capture_output=True)
    print("DONE", json.dumps(summary["warp_hole_mae"]), flush=True)


if __name__ == "__main__":
    main()
