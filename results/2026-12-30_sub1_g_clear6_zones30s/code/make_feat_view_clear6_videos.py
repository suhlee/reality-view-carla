#!/usr/bin/env python3
"""G안 feat_view 행별 30초 영상 (2026-12-29 Lee 승인 수집+렌더).
신규 수집 row30_* 4런에서 행별 300프레임(10fps 30.0초) GT|feat_view
1024x288 렌더. 조건: 어안4 RGB1920+깊이1920, 깊이만, 시맨틱 GT 금지,
Model3, 후방8m·상방5m, 과거4+cap300k+scale0.8, feat_view_s1.
1·2행(town15), 3·4행(town10_rain)은 같은 런의 앞/뒤 구간."""
import json, os, subprocess, sys, time
import numpy as np
from PIL import Image
G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code")); os.chdir(G_ROOT)
import geo_depth_g_headfeat_data as A
import geo_depth_g_depth1920 as D
import geo_depth_g_reverify as R
import geo_depth_g_clear_sweep as S
import geo_depth_ground_accum as GA
from geo_depth_common import label
OUT = os.path.join(A.OUT, "clear6_videos_feat_view")
os.makedirs(OUT, exist_ok=True)
ROWS = [(1, "clear6_town15_s0", 10), (2, "clear6_town15_s500", 10),
        (3, "clear6_town12_s100", 10), (4, "clear6_town12_s3000", 10),
        (5, "clear6_town10_s14", 10), (6, "clear6_town10_s44", 10)]
N = 300
def run_ids(run):
    base = os.path.join(D.DATA_D1920, run)
    return sorted(int(x.split("_")[1]) for x in os.listdir(base)
                  if x.startswith("frame_"))
def windows():
    out = []
    for rn, run, start in ROWS:
        ids = run_ids(run)
        assert len(ids) >= start + N, (run, len(ids), start)
        out.append((rn, run, ids[start:start + N]))
    return out
def needed_frames():
    need = set()
    for _rn, run, win in windows():
        for i in win:
            need.add((run, i))
            for pi in GA.past_indices(run, i, 4):
                need.add((run, pi))
    return sorted(need)
def cache_worker(wid, nworkers):
    data = D.setup_main(); R.init_dino(data)
    D.build_cache(needed_frames(), D.CACHE, D.CAP_MAIN, wid, nworkers,
                  "clear6")
def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--cache":
        procs = []
        for w in range(8):
            log = open(os.path.join(OUT, f"cache_fix_w{w}.log"), "w")
            procs.append(subprocess.Popen(
                [sys.executable, "-u", os.path.abspath(__file__),
                 "--cache-worker", str(w), "8"], stdout=log, stderr=log))
        rcs = [p.wait() for p in procs]
        print("cache worker rcs", rcs, flush=True)
        assert all(rc == 0 for rc in rcs)
        return
    if len(sys.argv) > 1 and sys.argv[1] == "--cache-worker":
        cache_worker(int(sys.argv[2]), int(sys.argv[3])); return
    wins = windows()
    print("windows", [(r, run, w[0], w[-1]) for r, run, w in wins],
          flush=True)
    if len(sys.argv) > 1 and sys.argv[1] == "--row":
        wins = [w for w in wins if w[0] == int(sys.argv[2])]
    else:
        # 캐시 병렬 구축 (6워커)
        procs = []
        for w in range(8):
            log = open(os.path.join(OUT, f"cache_w{w}.log"), "w")
            procs.append(subprocess.Popen(
                [sys.executable, "-u", os.path.abspath(__file__),
                 "--cache-worker", str(w), "8"], stdout=log, stderr=log))
        rcs = [p.wait() for p in procs]
        print("cache worker rcs", rcs, flush=True)
        assert all(rc == 0 for rc in rcs)
        # 행별 렌더 6병렬
        rcs = []
        for b in range(0, len(wins), 3):
            procs = []
            for rn, _run, _win in wins[b:b + 3]:
                log = open(os.path.join(OUT, f"render_row{rn}.log"), "w")
                procs.append(subprocess.Popen(
                    [sys.executable, "-u", os.path.abspath(__file__),
                     "--row", str(rn)], stdout=log, stderr=log))
            rcs += [p.wait() for p in procs]
            print("render batch rcs", rcs, flush=True)
        print("row worker rcs", rcs, flush=True)
        assert all(rc == 0 for rc in rcs)
        summary = []
        for rn, _run, _win in wins:
            with open(os.path.join(OUT, f"summary_row{rn}.json")) as f:
                summary.append(json.load(f))
        with open(os.path.join(OUT, "summary.json"), "w") as f:
            json.dump({"condition": "fisheye4 RGB1920 + depth1920, "
                                    "depth only, no semantic GT, "
                                    "Model3, rear8m up5m, past4 "
                                    "cap300k scale0.8, GT|feat_view_s1 "
                                    "1024x288 10fps 300f",
                       "rows": summary}, f, ensure_ascii=False, indent=1)
        print("DONE clear6 videos", len(summary), flush=True)
        return
    data = D.setup_main(); torch = R.init_dino(data)
    heads = {"feat_view_s1": A.load_arm_head(torch, "feat_view_s1",
                                             "view", 40)}
    spec = {"head": "feat_view_s1", "n": 4, "scale": 0.8,
            "merge": {"cap": 300000}}
    S.merge_var = A.merge_new
    R.head_gaussians = A.head_gaussians_new
    summary = []
    try:
        for rn, run, win in wins:
            t0 = time.time()
            fd = os.path.join(OUT, f"frames_{rn:02d}_{run}")
            os.makedirs(fd, exist_ok=True)
            maes, prev = [], None
            for nn, i in enumerate(win):
                gt = D.load_frame(run, i)["gt"]
                final, _m, _c, _ms, _p = R.render_arm(
                    run, i, spec, heads, torch, {})
                cells = [label(np.asarray(Image.fromarray(gt).resize(
                    (512, 288), Image.LANCZOS)), f"clear6-{rn} {run} GT"),
                    label(np.asarray(Image.fromarray(final).resize(
                        (512, 288), Image.LANCZOS)),
                        f"clear6-{rn} {run} feat_view")]
                canvas = np.hstack(cells)
                if prev is not None:
                    maes.append(float(np.abs(canvas.astype(float)
                                             - prev.astype(float)).mean()))
                prev = canvas
                Image.fromarray(canvas).save(
                    os.path.join(fd, f"{nn:03d}.png"))
                if nn % 50 == 0:
                    print(rn, run, nn, "/", len(win),
                          round(time.time() - t0), "s", flush=True)
            video = os.path.join(
                OUT, f"{rn:02d}_{run}_gt_feat_view_30s.mp4")
            subprocess.run(
                ["ffmpeg", "-y", "-framerate", "10", "-i",
                 os.path.join(fd, "%03d.png"), "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-crf", "18",
                 "-movflags", "+faststart", video],
                check=True, capture_output=True)
            probe = subprocess.run(
                ["ffprobe", "-v", "quiet", "-select_streams", "v:0",
                 "-show_entries", "stream=codec_name,width,height,"
                 "pix_fmt,r_frame_rate,nb_frames,duration",
                 "-of", "json", video], capture_output=True, text=True)
            entry = {"row": rn, "run": run, "window_first": win[0],
                     "window_last": win[-1], "frames": len(win),
                     "fps": 10, "seconds": len(win) / 10,
                     "video": video, "bytes": os.path.getsize(video),
                     "frame_change_mae_mean": round(
                         float(np.mean(maes)), 3) if maes else None,
                     "render_sec": round(time.time() - t0, 1),
                     "ffprobe": json.loads(probe.stdout or "{}")}
            summary.append(entry)
            print("VIDEO", json.dumps(entry, ensure_ascii=False),
                  flush=True)
    finally:
        S.merge_var = A._orig_merge_var
        R.head_gaussians = A._orig_head_gaussians
    with open(os.path.join(OUT, f"summary_row{wins[0][0]}.json"),
              "w") as f:
        json.dump(summary[0], f, ensure_ascii=False, indent=1)
    print("DONE row", wins[0][0], flush=True)
if __name__ == "__main__":
    main()
