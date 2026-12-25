#!/usr/bin/env python3
"""(깊이센서) 헤드 학습 다양화 재학습 (2026-12-25, 메인).

기존 센서 깊이 가우시안 헤드 offset(SSIM 0.6132, 게이트 통과)은
학습 런이 Town10 맑음/노을+Town12 맑음/흐림뿐이라 미학습 맵
Town15 이득이 +0.004로 얇았다. Town15는 미학습 맵 평가로 그대로
남기고, Town12 노을(교통25)/Town10 비(다른 구간)/Town13 맑음/
Town10 흐림(+보행자)/Town12 비 5런을 학습 풀에 추가해
(Town03/05/01은 CARLA 1.0에 맵이 없어 대체)
같은 구조(offset 단계만)·같은 DINO PCA 기저·같은 평가로 재학습한다.

팔: rule(규칙 3DGS) / head_old(기존 가중치 재평가) /
    head_div3_1200(다양화, 기존과 같은 1200스텝) /
    head_div3_2400(다양화, 2400스텝).
평가: 대표 15쌍(Town15 미학습 맵 6+비 6+train3) + 검증(다양화 풀
held-out) + 표시 50. 게이트 ΔSSIM+0.01·엣지80%·커버리지0.85.
시맨틱 입력 없음. 자차 합성은 기존과 동일(Model3).
"""
import argparse, json, os, statistics, sys, time
import numpy as np

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
import geo_depth_head as H
from geo_depth_common import DATA, DISP, EVAL15, aggregate, make_media, \
    save_summary
from geo_gaussian_head2 import DinoFeaturizer, Head2

OUT = "/mnt/data/geo-head-div3-out"
IMG = os.path.join(OUT, "img")
H.IMG = IMG  # evaluate()가 저장하는 이미지 경로 교체
OLD_RUNS = ["town10_sunset", "town12_clear", "town12_cloudy",
            "town10_clear"]
NEW_RUNS = ["town12_sunset", "town10_rain_tr", "town13_clear",
            "town10_cloudy", "town12_rain_tr",
            "town10_night", "town12_night", "town10_fog", "town12_fog"]
TRAIN_RUNS = OLD_RUNS + NEW_RUNS
OLD_WEIGHTS = "/mnt/data/geo-head-div-out/head_div1200.pt"


def train_frames():
    excluded = {}
    for run, idx in EVAL15 + DISP:
        excluded.setdefault(run, set()).add(idx)
    frames, per_run = [], {}
    for run in TRAIN_RUNS:
        run_dir = os.path.join(DATA, run)
        if not os.path.isdir(run_dir) or not any(
                d.startswith("frame_") for d in os.listdir(run_dir)):
            print("skip missing run", run, flush=True)
            per_run[run] = 0
            continue
        n0 = len(frames)
        for d in sorted(os.listdir(run_dir)):
            if not d.startswith("frame_"):
                continue
            idx = int(d.split("_")[1])
            if any(abs(idx - e) <= 6 for e in excluded.get(run, ())):
                continue
            frames.append((run, idx))
        per_run[run] = len(frames) - n0
    val = frames[::20]
    train = [f for i, f in enumerate(frames) if i % 20 != 0]
    return train, val, per_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(IMG, exist_ok=True)
    import torch
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    train_list, val_list, per_run = train_frames()
    print("per_run", per_run, flush=True)
    print("train frames", len(train_list), "val", len(val_list),
          flush=True)
    dino = DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    if dino.ok:
        # 기존 헤드와 같은 PCA 기저(town10_sunset 앞 20장)로 고정해
        # head_old 재평가와 쌍 비교가 성립하게 한다.
        dino.fit_pca_from_runs(
            "b-depth-data/town10_sunset",
            [i for r, i in train_list[:20] if r == "town10_sunset"])
    if args.smoke:
        data = H.collect(train_list[:2] + [("town03_clear",
                        train_list[-1][1])] if False else train_list[:3],
                        dino, "smoke")
        head = Head2(torch, 32, offset=True)
        H.train(head, data, "offset", 5, torch)
        rows = H.evaluate(data[:1], {"rule": ("data", None),
                                     "head_div": ("offset", head)}, torch)
        print("SMOKE OK", rows[0]["arms"], flush=True)
        return
    t0 = time.time()
    train_data = H.collect(train_list, dino, "train")
    val_data = H.collect(val_list, dino, "val")
    eval_data = H.collect(EVAL15, dino, "eval15")
    disp_data = H.collect(DISP, dino, "disp50")
    print("collect sec", round(time.time() - t0, 1), flush=True)

    heads = {"rule": ("data", None)}
    old = Head2(torch, 32, offset=True)
    old.net.load_state_dict(torch.load(OLD_WEIGHTS))
    old.net.eval()
    heads["head_div1200_prev"] = ("offset", old)
    summary = {"train_frames": len(train_data),
               "val_frames": len(val_data), "per_run": per_run,
               "dino_used": bool(dino.ok), "loss": {}}
    for arm, steps in (("head_div3_1200", 1200), ("head_div3_2400", 2400)):
        torch.manual_seed(0)
        head = Head2(torch, 32, offset=True)
        t0 = time.time()
        losses = H.train(head, train_data, "offset", steps, torch)
        summary["loss"][arm] = {
            "steps": steps,
            "first100": round(statistics.mean(losses[:100]), 5),
            "last100": round(statistics.mean(losses[-100:]), 5),
            "train_sec": round(time.time() - t0, 1)}
        torch.save(head.net.state_dict(),
                   os.path.join(OUT, f"{arm}.pt"))
        heads[arm] = ("offset", head)
        print("trained", arm, summary["loss"][arm], flush=True)
    for name, items, save in (("val", val_data, False),
                              ("eval15", eval_data, True),
                              ("disp50", disp_data, True)):
        rows = H.evaluate(items, heads, torch, save_img=save)
        summary[name] = aggregate(rows)
        summary[name + "_rows"] = rows
        print(name, summary[name]["arms"], "delta",
              summary[name].get("delta_vs_rule"), "gate",
              summary[name].get("gate"), flush=True)
        save_summary(OUT, {**summary, "partial": name})
    for arm in ("head_div1200_prev", "head_div3_1200", "head_div3_2400"):
        print("media", arm, make_media(OUT, arm, IMG), flush=True)
    save_summary(OUT, summary)
    print("DONE head-div", flush=True)


if __name__ == "__main__":
    main()
