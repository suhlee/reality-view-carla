#!/usr/bin/env python3
"""G안 feat_view contact sheet 6행 장면별 동영상 (2026-12-29 Lee 요청).

각 행 대표 프레임을 중심으로 연속 40프레임(저장 간격 3틱, 10fps
4.0초)을 GT|기준선 s1|feat_view s1 3분할 1536x288로 렌더한다.
조건은 평가와 동일: 어안4 RGB1920+깊이1920, 깊이만, 시맨틱 GT
금지, Model3 에고, 후방8m·상방5m, 과거4+cap300k+scale0.8.
첫 행(town15 frame10)처럼 중심을 잡을 수 없으면 구간을 앞으로
당긴다. town10_rain은 전체가 47프레임이라 50프레임 중심 구간을
쓰면 두 행이 같은 영상이 되므로 40프레임으로 통일했다.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
from PIL import Image

G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)
import geo_depth_g_headfeat_data as A
import geo_depth_g_depth1920 as D
import geo_depth_g_reverify as R
import geo_depth_g_clear_sweep as S
import geo_depth_g_fisheye1080 as F
import geo_depth_ground_accum as GA
from geo_depth_common import REP, label

NFRAMES = 40
OUT = os.path.join(A.OUT, "row_videos_feat_view")
os.makedirs(OUT, exist_ok=True)


def run_indices(run):
    base = os.path.join(D.DATA_D1920, run)
    return sorted(int(x.split("_")[1]) for x in os.listdir(base)
                  if x.startswith("frame_"))


def window(run, idx):
    ids = run_indices(run)
    pos = ids.index(idx)
    start = max(0, min(pos - NFRAMES // 2, len(ids) - NFRAMES))
    return ids[start:start + NFRAMES]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", type=int, default=0,
                    help="1-6이면 그 행만, 0이면 전체")
    args = ap.parse_args()
    data = D.setup_main()
    D.LRU_MAX = 16
    torch = R.init_dino(data)
    heads = {}
    heads["base_s1"] = F.load36(
        torch, os.path.join(D.OUT, "depth1920_alpha0_s1.pt"))
    heads["base_s1"].feat_kind = "none"
    heads["feat_view_s1"] = A.load_arm_head(
        torch, "feat_view_s1", "view", 40)
    specs = {k: {"head": k, "n": 4, "scale": 0.8,
                 "merge": {"cap": 300000}} for k in heads}
    rows = []
    for rn, pid in enumerate(REP, 1):
        if args.row and rn != args.row:
            continue
        run, idx = pid.rsplit("_frame_", 1)
        rows.append((rn, pid, run, int(idx), window(run, int(idx))))
    needed = set()
    for _rn, _pid, run, _idx, win in rows:
        for i in win:
            needed.add((run, i))
            for pi in GA.past_indices(run, i, 4):
                needed.add((run, pi))
    print("needed cache frames", len(needed), flush=True)
    D.build_cache(sorted(needed), D.CACHE, D.CAP_MAIN, 0, 1, "rowvid")
    S.merge_var = A.merge_new
    R.head_gaussians = A.head_gaussians_new
    summary = []
    try:
        for rn, pid, run, idx, win in rows:
            t0 = time.time()
            fd = os.path.join(OUT, f"frames_{rn:02d}_{pid}")
            os.makedirs(fd, exist_ok=True)
            maes = []
            prev = None
            for nn, i in enumerate(win):
                gt = D.load_frame(run, i)["gt"]
                cells = [label(np.asarray(Image.fromarray(gt).resize(
                    (512, 288), Image.LANCZOS)), f"{run}_frame_{i:06d} GT")]
                cache = {}
                for tag in ("base_s1", "feat_view_s1"):
                    final, _m, _c, _ms, _p = R.render_arm(
                        run, i, specs[tag], heads, torch, cache)
                    cells.append(label(np.asarray(
                        Image.fromarray(final).resize(
                            (512, 288), Image.LANCZOS)),
                        f"{run}_frame_{i:06d} {tag}"))
                canvas = np.hstack(cells)
                if prev is not None:
                    maes.append(float(np.abs(
                        canvas.astype(float) - prev.astype(float)).mean()))
                prev = canvas
                Image.fromarray(canvas).save(
                    os.path.join(fd, f"{nn:03d}.png"))
                if nn % 10 == 0:
                    print(rn, pid, nn, "/", len(win),
                          round(time.time() - t0), "s", flush=True)
            video = os.path.join(
                OUT, f"{rn:02d}_{pid}_gt_base_feat_view.mp4")
            subprocess.run(
                ["ffmpeg", "-y", "-framerate", "10", "-i",
                 os.path.join(fd, "%03d.png"), "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-crf", "18",
                 "-movflags", "+faststart", video],
                check=True, capture_output=True)
            entry = {"row": rn, "rep": pid, "run": run,
                     "rep_index": idx, "window_first": win[0],
                     "window_last": win[-1], "frames": len(win),
                     "fps": 10, "seconds": len(win) / 10,
                     "video": video,
                     "bytes": os.path.getsize(video),
                     "frame_change_mae_mean": round(
                         float(np.mean(maes)), 3) if maes else None,
                     "render_sec": round(time.time() - t0, 1)}
            summary.append(entry)
            print("VIDEO", json.dumps(entry, ensure_ascii=False),
                  flush=True)
    finally:
        S.merge_var = A._orig_merge_var
        R.head_gaussians = A._orig_head_gaussians
    sname = f"summary_row{args.row}.json" if args.row else "summary.json"
    with open(os.path.join(OUT, sname), "w") as f:
        json.dump({"condition": "fisheye4 RGB1920 + depth1920, "
                                "depth only, no semantic GT, Model3, "
                                "rear8m up5m, past4 cap300k scale0.8, "
                                "GT|base_s1|feat_view_s1 1536x288",
                   "rows": summary}, f, ensure_ascii=False, indent=1)
    print("DONE row videos", len(summary), flush=True)


if __name__ == "__main__":
    main()
