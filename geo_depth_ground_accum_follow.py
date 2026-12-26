#!/usr/bin/env python3
"""(깊이센서) 지면 누적 후속: 비 조건부 가설 held-out 검증.

본 실험에서 누적 이득은 비 그룹에만 있었다(대표15 비
ground8 +0.027, 맑음 음수). 평가에 안 쓴 비 런
(town10_rain_tr, town12_rain_tr)과 맑음 대조(town10_cloudy)
에서 같은 팔을 재현해 조건부 누적 후보인지 본다.
팔: body/ground4/ground4_op03/ground8_op03/ground8_op01.
"""
import json, os, sys, time
import numpy as np
ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
import geo_depth_ground_accum as GA
import geo_depth_head as H
import geo_depth_head_div as DIV
from geo_depth_common import aggregate, save_summary
from geo_depth_head_color2 import HeadC
from geo_gaussian_head2 import DinoFeaturizer

GA.ARMS = {"body": (0, "ground", 1.0),
           "ground4": (4, "ground", 1.0),
           "ground4_op03": (4, "ground", 0.3),
           "ground8_op03": (8, "ground", 0.3),
           "ground8_op01": (8, "ground", 0.1)}
OUT = "/mnt/data/geo-ground-accum-follow-out"
GA.OUT = OUT
GA.IMG = os.path.join(OUT, "img")
H.IMG = GA.IMG
RUNS = ["town10_rain_tr", "town12_rain_tr", "town10_cloudy"]


def pick(run, n=8):
    inds = GA.indices(run)
    cand = [i for i in inds if len(GA.past_indices(run, i, 8)) == 8]
    step = max(1, len(cand) // n)
    return [(run, i) for i in cand[::step][:n]]


def main():
    os.makedirs(GA.IMG, exist_ok=True)
    import torch
    head = HeadC(torch, 32, offset_amp=0.15, color=True,
                 color_amp=0.25)
    head.net.load_state_dict(torch.load(GA.BODY_W)); head.net.eval()
    dino = DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    train_list, _v, _p = DIV.train_frames()
    if dino.ok:
        dino.fit_pca_from_runs(
            "b-depth-data/town10_sunset",
            [i for r, i in train_list[:20] if r == "town10_sunset"])
    frames = [f for run in RUNS for f in pick(run)]
    print("frames", frames, flush=True)
    needed = set()
    for run, idx in frames:
        needed.add((run, idx))
        for pi in GA.past_indices(run, idx, 8):
            needed.add((run, pi))
    print("collect", len(needed), flush=True)
    t0 = time.time(); cache = {}
    for n, (run, idx) in enumerate(sorted(needed)):
        cache[(run, idx)] = H.collect([(run, idx)], dino, "c")[0]
        if (n + 1) % 25 == 0:
            print("collected", n + 1, "/", len(needed),
                  round(time.time() - t0, 1), flush=True)
    summary = {"frames": frames, "collect_sec": round(
        time.time() - t0, 1)}
    for run in RUNS:
        sub = [f for f in frames if f[0] == run]
        rows = GA.evaluate(sub, cache, head, torch, save_img=True)
        summary[run] = GA.enrich(aggregate(rows), rows)
        summary[run + "_rows"] = rows
        print(run, {a: summary[run]["arms"][a]["ssim_gt"]
                    for a in summary[run]["arms"]},
              "delta", summary[run]["delta_vs_body"], flush=True)
        save_summary(OUT, {**summary, "partial": run})
    save_summary(OUT, summary)
    print("DONE follow", flush=True)


if __name__ == "__main__":
    main()
