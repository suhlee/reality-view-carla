#!/usr/bin/env python3
"""T안 1920x1080 영상 (Lee 2026-12-30 17:14 지시: 줄이지 말고).

표시50 구간(town10_disp 30..79)을 렌더1920x1080 + 지도1536
(비면 화면 조화 채움 기준선으로 대체)으로 다시 그려, 축소 없이
1920x1080 그대로 인코딩한다. 기존 1024x288 영상은 768 렌더를
줄인 것이었고, 1920 프레임은 대표 정지컷만 있었다.
GT 원본은 1280x720이라 GT를 나란히 붙이면 1920 폭을 넘으므로
결과 화면만 전체 프레임으로 낸다.
"""
import argparse, hashlib, json, os, subprocess, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
import t_stage1 as S
import t_render_res as R

W, H = 1920, 1080


def process(run, idx, frame_dir):
    rain = S.rain_detect(run, idx)
    spec = S.SPECS[1 if rain else 0]
    verts, tris, uvs, tri_cam, textures = S.build_mesh_uv(run, idx, spec)
    cur_pts = S.ground_points(run, idx, min_depth=spec["min_depth"])
    past_sets = []
    R_cur, t_cur = S.pose(run, idx)
    for pi in S.past_indices(run, idx, 8):
        R_p, t_p = S.pose(run, pi)
        rel = (R_cur.T @ R_p, R_cur.T @ (t_p - t_cur))
        past_sets.append(S.ground_points(run, pi, rel=rel,
                                         min_depth=spec["min_depth"]))
    color, obs, _h, _c = S.build_atlas([cur_pts] + past_sets, 1536)
    atlas = R.fast_harmonic_atlas(color, obs)
    frag = R.FragRendererWH(W, H).fragments(verts, tris, uvs)
    raw, hole = R.pixtex_raw_wh(frag, uvs, tri_cam, textures, W, H)
    base = R.screen_base(raw, hole)
    if rain:
        img = base
    else:
        gx, gy, gvalid = R.ground_hole_map_wh(hole)
        img = S.apply_atlas(base, atlas, gx, gy, gvalid)
    final = S.apply_ego(img)
    assert final.shape == (H, W, 3), final.shape
    path = os.path.join(frame_dir, f"{idx:06d}.png")
    Image.fromarray(final).save(path)
    return {"run": run, "index": idx, "rain": bool(rain),
            "hole_frac": round(float(hole.mean()), 4),
            "atlas_obs_frac": round(float(obs.mean()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    args = ap.parse_args()
    cfg = {"data": os.path.abspath(args.data),
           "code": os.path.abspath(args.code),
           "out": os.path.abspath(args.out), "g_img": ""}
    S.CFG.update(cfg)
    R.CFG.update(cfg)
    frame_dir = os.path.join(cfg["out"], "frames1920")
    os.makedirs(frame_dir, exist_ok=True)
    t0 = time.time()
    rows = []
    for run, idx in S.DISP:
        rows.append(process(run, idx, frame_dir))
        print(run, idx, rows[-1], f"{time.time()-t0:.0f}s", flush=True)
    video = os.path.join(cfg["out"], "t_render1920_atlas1536_1920x1080.mp4")
    cmd = [args.ffmpeg, "-y", "-framerate", "10",
           "-start_number", "30",
           "-i", os.path.join(frame_dir, "%06d.png"),
           "-frames:v", str(len(rows)),
           "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "18", "-preset", "medium",
           "-movflags", "+faststart", video]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    # 첫/중간/마지막 프레임이 실제로 다른지 확인
    hashes = {}
    for idx in (30, 54, 79):
        p = os.path.join(frame_dir, f"{idx:06d}.png")
        hashes[str(idx)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    summary = {"experiment": "T 1920x1080 video, no downscale",
               "condition": "fisheye4 RGB1920+depth1920, no semantic GT, "
                            "render1920x1080 atlas1536 rainfb, accum8, "
                            "ego Model3 rear8m up5m, town10_disp 30..79",
               "frames": len(rows), "fps": 10,
               "width": W, "height": H, "video": video,
               "frame_hashes": hashes, "rows": rows,
               "total_sec": round(time.time() - t0, 1)}
    with open(os.path.join(cfg["out"], "summary_video1920.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print("DONE", video, flush=True)


if __name__ == "__main__":
    main()
