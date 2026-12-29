#!/usr/bin/env python3
"""O안·G안 같은 데이터 직접 비교 (서브1, 2026-12-29 Lee 승인).

같은 수집(b-depth-data-rgb1920-depth1920)·같은 평가 프레임 94장에서
G안(깊이1920+alpha0+scale08 cap75k, 씨앗0/1/2)과
O안(메시+픽셀 trilinear+하이브리드 G 채움+Poisson±30, 깊이960은 같은
원본에서 NEAREST 파생)을 비교한다. O 채움 G 렌더는 G안 씨앗0 렌더의
조화 채움본(자차 합성 전)을 재사용한다.
긴 영상: 맑음 다른 구역 5개 x 연속 40프레임(step3 캐시 프레임) = 20초.
"""
import ast, hashlib, json, math, os, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw
import cv2

G_ROOT = "/mnt/data/suhlee/g-plan-20261227"
sys.path.insert(0, os.path.join(G_ROOT, "code"))
sys.path.insert(0, os.path.expanduser("~/carla-work"))
os.chdir(G_ROOT)
OUT = os.path.join(G_ROOT, "out_o_vs_g")
IMG = os.path.join(OUT, "img")
DERIVED = os.path.join(OUT, "derived_depth960")
os.makedirs(IMG, exist_ok=True)

VAL29 = [("town10_sunset", 10), ("town10_sunset", 88), ("town10_sunset", 148),
         ("town10_sunset", 208), ("town10_sunset", 268), ("town12_clear", 55),
         ("town12_clear", 115), ("town12_clear", 175), ("town12_clear", 235),
         ("town12_clear", 295), ("town12_cloudy", 64), ("town12_cloudy", 124),
         ("town12_cloudy", 184), ("town10_clear", 70), ("town10_clear", 130),
         ("town12_sunset", 31), ("town12_sunset", 91), ("town12_sunset", 151),
         ("town12_sunset", 298), ("town10_rain_tr", 67), ("town10_rain_tr", 127),
         ("town10_cloudy", 19), ("town10_cloudy", 79), ("town10_cloudy", 139),
         ("town10_cloudy", 199), ("town12_rain_tr", 25), ("town12_rain_tr", 85),
         ("town12_rain_tr", 145), ("town12_rain_tr", 205)]
ZONES = [("big_town10_clear_s20", "Town10 spawn20"),
         ("more_town10_clear_s80", "Town10 spawn80"),
         ("more_town10_clear_s140", "Town10 spawn140"),
         ("big_town12_clear_s150", "Town12 spawn150"),
         ("more_town12_clear_s350", "Town12 spawn350")]
ZONE_IDX = [13 + 3 * i for i in range(40)]  # 캐시 존재 프레임, 구역당 40장
SPECS = (dict(stride=1, cut=0.05, accum=0, min_depth=2.0),
         dict(stride=1, cut=0.01, accum=0, min_depth=5.0))


def extract_funcs(path, names):
    src = open(path).read()
    tree = ast.parse(src)
    nodes = [n for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef))
             and n.name in names]
    assert {n.name for n in nodes} == set(names), (path, names)
    g = {"np": np, "math": math, "os": os, "cv2": cv2, "Image": Image}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), g)
    return g


PIX = extract_funcs(os.path.join(G_ROOT, "code", "geo_depth_o_pixel_texture.py"),
                    ["build_mesh_uv", "FragRenderer", "shade_vertex",
                     "frag_uv_cam", "make_mips", "sample_bilinear",
                     "sample_trilinear", "shade_pixtex"])
HOLEF = extract_funcs(os.path.join(G_ROOT, "code", "geo_depth_o_hole_reduce.py"),
                      ["fast_harmonic_solve", "hybrid_poisson"])


def derive_depth960(frames):
    src_root = os.path.join(G_ROOT, "b-depth-data-rgb1920-depth1920")
    for run, idx in frames:
        sdir = os.path.join(src_root, run, f"frame_{idx:06d}")
        ddir = os.path.join(DERIVED, run, f"frame_{idx:06d}")
        os.makedirs(ddir, exist_ok=True)
        for cam in ("front", "rear", "left", "right"):
            link = os.path.join(ddir, f"{cam}.png")
            if not os.path.exists(link):
                os.symlink(os.path.join(sdir, f"{cam}.png"), link)
            dp = os.path.join(ddir, f"{cam}_depth.png")
            if not os.path.exists(dp):
                Image.open(os.path.join(sdir, f"{cam}_depth.png")).resize(
                    (960, 540), Image.NEAREST).save(dp)
        for extra in ("gt.png", "meta.json"):
            link = os.path.join(ddir, extra)
            if not os.path.exists(link) and os.path.exists(
                    os.path.join(sdir, extra)):
                os.symlink(os.path.join(sdir, extra), link)


def label(im, text):
    pil = Image.fromarray(im.copy())
    d = ImageDraw.Draw(pil)
    d.rectangle([0, 0, min(len(text) * 7 + 8, im.shape[1]), 16], fill=(0, 0, 0))
    d.text((4, 3), text, fill=(255, 255, 0))
    return np.asarray(pil)


def bg_motion(seq_gt, seq_res):
    """자차 영역(중앙 하단 박스 근사) 제외 배경 변화 GT 대비 비율."""
    mask = np.ones((432, 768), bool)
    mask[250:432, 300:468] = False

    def changes(seq):
        return [float(np.abs(seq[i].astype(np.float32)
                             - seq[i - 1].astype(np.float32))[mask].mean())
                for i in range(1, len(seq))]
    g, r = changes(seq_gt), changes(seq_res)
    fl_g = float(np.abs(seq_gt[-1].astype(np.float32)
                        - seq_gt[0].astype(np.float32))[mask].mean())
    fl_r = float(np.abs(seq_res[-1].astype(np.float32)
                        - seq_res[0].astype(np.float32))[mask].mean())
    return {"frame_change_ratio": round(float(np.mean(r) / np.mean(g)), 4),
            "first_last_ratio": round(fl_r / fl_g, 4)}


def main():
    import geo_depth_g_depth1920 as D
    import geo_depth_g_reverify as R
    import geo_depth_g_fisheye1080 as F
    import geo_depth_g_clear_sweep as S
    from geo_depth_common import EVAL15, DISP, REP, finish_eval
    from geo_3dgs_render import render_gsplat
    from geo_inpaint import fill_holes
    from geo_ego_separated import composite_ego_opaque
    from sdxl_lora_train import image_metrics

    frames94 = EVAL15 + DISP + VAL29
    zone_frames = [(run, idx) for run, _ in ZONES for idx in ZONE_IDX]
    derive_depth960(frames94 + zone_frames)

    data = D.setup_main()
    torch = R.init_dino(data)
    heads = {s: F.load36(torch, os.path.join(
        G_ROOT, "out_g_depth1920", f"depth1920_alpha0_s{s}.pt"))
        for s in (0, 1, 2)}

    def g_render(run, idx, seed, item_cache):
        key = (run, idx)
        if key not in item_cache:
            cur = F.load_frame_lru(run, idx)
            item_cache[key] = S.merge_var(
                cur, S.past_list(run, idx, 4), cap=75000)
        item = item_cache[key]
        t0 = time.perf_counter()
        g = R.head_gaussians(item, heads[seed], torch)
        g["scales"] = g["scales"] * 0.8
        raw, _h, _z, alpha = render_gsplat(g, alpha_threshold=0.05,
                                           normalize=True)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        gt = F.load_frame_lru(run, idx)["gt"]
        hole = alpha < 0.05
        final, m, cov = finish_eval(raw, hole, gt)
        filled = fill_holes(raw, hole, "harmonic_fast")
        return final, m, cov, ms, filled, gt

    import geo_depth_o_mesh as mesh_mod
    mesh_mod.DATA = DERIVED
    for mod_name in ("geo_depth_common", "geo_depth_ground_accum"):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            mod.DATA = DERIVED
    renderer = PIX["FragRenderer"]()

    def o_render(run, idx, g_filled, gt):
        t0 = time.perf_counter()
        spec = SPECS[1 if mesh_mod.rain_detect(run, idx) else 0]
        verts, tris, cols, uvs, tri_cam, textures = PIX["build_mesh_uv"](
            mesh_mod, run, idx, spec)
        frag = renderer.fragments(verts, tris, uvs)
        _raw_v, hole = PIX["shade_vertex"](frag, tris, cols)
        uv, cam = PIX["frag_uv_cam"](frag, uvs, tri_cam)
        levels = PIX["make_mips"](textures)
        col = PIX["sample_trilinear"](levels, uv, cam, frag["lod"])
        raw, hole = PIX["shade_pixtex"](frag, hole, col)
        img = HOLEF["hybrid_poisson"](raw, hole, g_filled)
        final = composite_ego_opaque(img)
        ms = (time.perf_counter() - t0) * 1000
        m = image_metrics(final, gt, gt)
        m.pop("ssim_bev", None)
        return final, m, float(1.0 - hole.mean()), ms

    def run_frames(frames, save=False):
        rows, seq = [], {"gt": [], "g": [], "o": []}
        for run, idx in frames:
            cache = {}
            g_seeds = [g_render(run, idx, s, cache) for s in (0, 1, 2)]
            g_final, _m, g_cov, g_ms, g_filled, gt = g_seeds[0]
            g_m = {k: float(np.mean([x[1][k] for x in g_seeds]))
                   for k in g_seeds[0][1]}
            g_range = float(max(x[1]["ssim_gt"] for x in g_seeds)
                            - min(x[1]["ssim_gt"] for x in g_seeds))
            o_final, o_m, o_cov, o_ms = o_render(run, idx, g_filled, gt)
            pid = f"{run}_frame_{idx:06d}"
            rows.append({"id": pid, "run": run, "index": idx,
                         "g": g_m, "g_seed_range_ssim": round(g_range, 4),
                         "g_cov": round(float(g_cov), 4),
                         "g_ms": round(float(g_ms), 1),
                         "o": o_m, "o_obs_cov": round(o_cov, 4),
                         "o_ms": round(float(o_ms), 1)})
            seq["gt"].append(gt); seq["g"].append(g_final)
            seq["o"].append(o_final)
            if save:
                for name, im in (("gt", gt), ("g", g_final), ("o", o_final)):
                    Image.fromarray(im).save(
                        os.path.join(IMG, f"{pid}_{name}.png"))
            print(pid, "G", round(g_m["ssim_gt"], 4),
                  "O", round(o_m["ssim_gt"], 4), flush=True)
        return rows, seq

    rows94, _ = run_frames(frames94, save=True)
    # 표시50 순서열 재구성 (저장본 사용)
    def load_seq(frames, name):
        return [np.asarray(Image.open(os.path.join(
            IMG, f"{r}_frame_{i:06d}_{name}.png")).convert("RGB"))
            for r, i in frames]
    disp_gt, disp_g, disp_o = (load_seq(DISP, n) for n in ("gt", "g", "o"))

    zone_rows, zone_seqs = {}, {}
    for run, zname in ZONES:
        zframes = [(run, idx) for idx in ZONE_IDX]
        zrows, zseq = run_frames(zframes, save=True)
        zone_rows[run] = zrows
        zone_seqs[run] = zseq

    def agg(rows):
        out = {}
        for arm in ("g", "o"):
            out[arm] = {k: round(float(np.mean([r[arm][k] for r in rows])), 4)
                        for k in ("ssim_gt", "psnr_gt", "edge_f1_gt")}
            out[arm]["ms_median"] = round(float(np.median(
                [r[f"{arm}_ms"] for r in rows])), 1)
        out["g"]["cov"] = round(float(np.mean([r["g_cov"] for r in rows])), 4)
        out["o"]["obs_cov"] = round(float(np.mean(
            [r["o_obs_cov"] for r in rows])), 4)
        out["o_minus_g_ssim"] = round(out["o"]["ssim_gt"]
                                      - out["g"]["ssim_gt"], 4)
        out["o_wins"] = int(sum(1 for r in rows
                                if r["o"]["ssim_gt"] > r["g"]["ssim_gt"]))
        out["n"] = len(rows)
        return out

    subsets = {
        "eval15": [r for r in rows94
                   if (r["run"], r["index"]) in set(EVAL15)],
        "clear9": [r for r in rows94
                   if (r["run"], r["index"]) in set(EVAL15)
                   and r["run"] != "town10_rain"],
        "rain6": [r for r in rows94 if r["run"] == "town10_rain"
                  and (r["run"], r["index"]) in set(EVAL15)],
        "disp50": [r for r in rows94 if r["run"] == "town10_disp"],
        "val29": [r for r in rows94
                  if (r["run"], r["index"]) in set(VAL29)],
    }
    summary = {
        "condition": "same collection b-depth-data-rgb1920-depth1920, same "
                     "94 frames; G depth1920+alpha0+scale08 cap75k seeds0/1/2 "
                     "mean; O mesh+pixel trilinear+hybrid G(seed0 filled) "
                     "+Poisson30, depth960 NEAREST-derived from same source; "
                     "fisheye4 RGB1920, depth only, no semantic GT, Model3, "
                     "rear8m up5m, eval768x432; long-video clear zones are "
                     "G training-pool runs (G-favorable, noted)",
        "frame_list_sha256": hashlib.sha256(json.dumps(
            frames94).encode()).hexdigest(),
        "agg": {k: agg(v) for k, v in subsets.items()},
        "disp50_bg_motion": {"g": bg_motion(disp_gt, disp_g),
                             "o": bg_motion(disp_gt, disp_o)},
        "zones": {run: {"name": dict(ZONES)[run], "agg": agg(zone_rows[run]),
                        "bg_motion": {
                            "g": bg_motion(zone_seqs[run]["gt"],
                                           zone_seqs[run]["g"]),
                            "o": bg_motion(zone_seqs[run]["gt"],
                                           zone_seqs[run]["o"])}}
                  for run, _ in ZONES},
        "rows": rows94,
    }

    # 사진 GT|G|O
    sheet_rows = []
    for pid in REP:
        cells = []
        for name in ("gt", "g", "o"):
            im = np.asarray(Image.open(os.path.join(IMG, f"{pid}_{name}.png"))
                            .convert("RGB").resize((512, 288), Image.LANCZOS))
            cells.append(label(im, f"{pid} {name.upper()}"))
        sheet_rows.append(np.hstack(cells))
    contact = os.path.join(OUT, "contact_gt_g_o.jpg")
    Image.fromarray(np.vstack(sheet_rows)).save(contact, quality=88)

    def make_video(frames, arm, fname, zone_labels=None):
        fdir = os.path.join(OUT, f"frames_{fname}")
        os.makedirs(fdir, exist_ok=True)
        for n, (run, idx) in enumerate(frames):
            pid = f"{run}_frame_{idx:06d}"
            gt = np.asarray(Image.open(os.path.join(IMG, f"{pid}_gt.png"))
                            .convert("RGB").resize((512, 288), Image.LANCZOS))
            im = np.asarray(Image.open(os.path.join(IMG, f"{pid}_{arm}.png"))
                            .convert("RGB").resize((512, 288), Image.LANCZOS))
            zl = f" zone{zone_labels[n]}" if zone_labels else ""
            Image.fromarray(np.hstack([
                label(gt, f"GT {pid}{zl}"),
                label(im, f"{arm.upper()} {pid}{zl}")])).save(
                os.path.join(fdir, f"{n:03d}.png"))
        video = os.path.join(OUT, f"{fname}.mp4")
        subprocess.run(["ffmpeg", "-y", "-framerate", "10",
                        "-i", os.path.join(fdir, "%03d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                        "-movflags", "+faststart", video],
                       check=True, capture_output=True)
        return video

    videos = [make_video(DISP, "g", "gt_vs_g_disp50"),
              make_video(DISP, "o", "gt_vs_o_disp50")]
    zone_labels = []
    for zi, (run, _) in enumerate(ZONES):
        zone_labels += [zi + 1] * len(ZONE_IDX)
    videos += [make_video(zone_frames, "g", "gt_vs_g_clear5zones",
                          zone_labels),
               make_video(zone_frames, "o", "gt_vs_o_clear5zones",
                          zone_labels)]
    summary["media"] = {"contact": contact, "videos": videos}
    with open(os.path.join(OUT, "summary_o_vs_g.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary["agg"], ensure_ascii=False))
    print("DONE", contact, videos, flush=True)


if __name__ == "__main__":
    main()
