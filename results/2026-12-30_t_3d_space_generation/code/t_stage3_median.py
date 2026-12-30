#!/usr/bin/env python3
"""T안 중앙값 누적 재학습 (Lee 2026-12-30 14:21 지시).

3단계 회귀 UNet과 입력·학습·평가를 같게 두고, 정답 아틀라스만
전후 21장 평균 누적에서 프레임별 아틀라스의 셀별 중앙값 누적으로
바꾼다. 동적 객체·그림자 번짐이 평균으로 섞이는 것을 줄이는 한 변수
실험이다. 시맨틱 GT·GT 화면은 쓰지 않는다.
"""
import argparse, json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import t_stage3_unet as U
import t_stage1 as S

RES = U.RES
CFG = U.CFG


def median_atlas(point_sets):
    cols, obss, cnts = [], [], []
    for ps in point_sets:
        col, obs, _h, cnt = S.build_atlas([ps], RES)
        cols.append(np.clip(col, 0, 255).astype(np.uint8))
        obss.append(obs)
        cnts.append(cnt)
    stack = np.stack(cols)          # (T,RES,RES,3) uint8
    obs_stack = np.stack(obss)
    obs_t = obs_stack.any(0)
    cnt_t = np.sum(cnts, axis=0)
    col_t = np.zeros((RES, RES, 3), np.float32)
    # 행 단위로 나눠 중앙값을 구해 메모리 피크를 줄인다.
    for y0 in range(0, RES, 96):
        y1 = min(RES, y0 + 96)
        sub = stack[:, y0:y1].astype(np.float32)
        sub[~obs_stack[:, y0:y1]] = np.nan
        with np.errstate(all="ignore"):
            med = np.nanmedian(sub, axis=0)
        col_t[y0:y1] = np.nan_to_num(med)
    return col_t, obs_t, cnt_t


def prep_train_median(job):
    split, run, idx = job
    pid = f"{run}_frame_{idx:06d}"
    path = os.path.join(CFG["out"], "train_prep", pid + ".npz")
    if os.path.isfile(path):
        return pid
    t0 = time.perf_counter()
    rain = S.rain_detect(run, idx)
    spec = S.SPECS[1 if rain else 0]
    cur = S.ground_points(run, idx, min_depth=spec["min_depth"])
    R_cur, t_cur = S.pose(run, idx)

    def rel_points(j):
        R_p, t_p = S.pose(run, j)
        rel = (R_cur.T @ R_p, R_cur.T @ (t_p - t_cur))
        return S.ground_points(run, j, rel=rel,
                               min_depth=spec["min_depth"], stride=3)

    past = [rel_points(pi) for pi in S.past_indices(run, idx, 8)]
    col_a, obs_a, _, cnt_a = S.build_atlas([cur] + past, RES)
    inds = U.frame_indices(run)
    p0 = inds.index(idx)
    tgt_sets = []
    for off in range(-40, 41, 4):
        p = p0 + off
        if 0 <= p < len(inds):
            tgt_sets.append(cur if off == 0 else rel_points(inds[p]))
    col_t, obs_t, cnt_t = median_atlas(tgt_sets)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path, col_a=col_a, obs_a=obs_a, cnt_a=cnt_a,
        col_t=col_t, obs_t=obs_t, cnt_t=cnt_t,
        rain=np.bool_(rain), split=split)
    print("tprep-median", split, pid, "rain" if rain else "clear",
          "obs_in", round(float(obs_a.mean()), 3),
          "obs_tgt", round(float(obs_t.mean()), 3),
          round(time.perf_counter() - t0, 1), "s", flush=True)
    return pid


def _init(cfg):
    U._init(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--eval-data", default="")
    ap.add_argument("--code", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage2-out", required=True)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()
    cfg = {"data": os.path.abspath(args.data),
           "code": os.path.abspath(args.code),
           "out": os.path.abspath(args.out),
           "stage2_out": os.path.abspath(args.stage2_out),
           "ffmpeg": args.ffmpeg, "g_img": ""}
    _init(cfg)
    os.makedirs(cfg["out"], exist_ok=True)
    t0 = time.time()
    jobs = U.select_frames()
    print("jobs", len(jobs), "train",
          sum(1 for j in jobs if j[0] == "train"), "holdout",
          sum(1 for j in jobs if j[0] == "holdout"), flush=True)
    import multiprocessing as mp
    with mp.Pool(args.workers, initializer=_init,
                 initargs=(cfg,)) as pool:
        pool.map(prep_train_median, jobs)
    print("median train prep done", round(time.time() - t0, 1), "s",
          flush=True)
    import torch
    if args.skip_train:
        model = U.build_model(torch).cuda()
        st = torch.load(os.path.join(cfg["out"], "unet_final.pt"),
                        map_location="cuda")
        model.load_state_dict(st["model"])
        hist = st.get("hist", [])
    else:
        model, hist = U.train(jobs, steps=args.steps, bs=4, lr=2e-4)
    if args.eval_data:
        # 학습 수집본(rgb1920)과 평가 GT 수집본(1080)이 달라 평가 직전 교체.
        cfg["data"] = os.path.abspath(args.eval_data)
        _init(cfg)
        S._pose_cache.clear()
    rows, agg, best, media, infer = U.evaluate(model)
    summary = {
        "experiment": "T stage3 median-accumulation target retrain",
        "condition": "fisheye4 RGB+depth only, no semantic GT, "
                     "atlas768 +-15m, ego Model3 rear8m up5m, "
                     "eval 768x432, train/eval runs disjoint, "
                     "target=per-cell median of 21 frame atlases",
        "train_runs": U.TRAIN_RUNS, "holdout_runs": U.HOLDOUT_RUNS,
        "steps": args.steps, "infer_sec_per_frame": round(infer, 4),
        "best_eval15": best, "media": media, "hist": hist,
        "agg": agg, "rows": rows,
        "total_sec": round(time.time() - t0, 1)}
    path = os.path.join(cfg["out"], "summary_median.json")
    with open(path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    for k, v in agg.items():
        print(k, "n", v["n"], flush=True)
        for a, m in v["arms"].items():
            print(" ", a, m["ssim_gt"], "d", m["delta_vs_base_harmonic"],
                  "edge", m["edge_f1_gt"], "ret", m["edge_ret"],
                  "psnr", m["psnr_gt"], flush=True)
    print("BEST", best, "DONE", path, flush=True)


if __name__ == "__main__":
    main()
