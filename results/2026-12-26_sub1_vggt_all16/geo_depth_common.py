#!/usr/bin/env python3
"""(깊이센서) 기하 1-15 재실험 공통: 프레임 집합·센서 점구름·평가·미디어.

조건: 어안4 RGB + CARLA depth_fisheye 깊이센서만. 시맨틱 입력 없음.
대표 15쌍·표시 50프레임·후처리(구멍 조화 채움+자차 불투명 합성)·
지표는 B/C/E/F와 동일하게 고정한다. 기준선은 규칙 3DGS(F안 기하
본체 SSIM 0.603, 엣지 0.187, 커버리지 0.912).
"""
import json, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
from da3_depth import CAMERAS, RIG, ground_range
from da3_multiview import decode_carla_depth
from geo_reproject import EGO_HALF
from geo_ego_separated import composite_ego_opaque, ego_pixel_mask, \
    coverage_with_ego
from geo_inpaint import fill_holes
from sdxl_lora_train import image_metrics

DATA = os.path.join(ROOT, "b-depth-data")
EVAL15 = [("town15_clear", 10), ("town15_clear", 82), ("town15_clear", 124),
          ("town15_clear", 163), ("town15_clear", 205), ("town15_clear", 247),
          ("town10_rain", 10), ("town10_rain", 37), ("town10_rain", 64),
          ("town10_rain", 94), ("town10_rain", 121), ("town10_rain", 154),
          ("town10_clear", 10), ("town12_clear", 34), ("town12_cloudy", 199)]
DISP = [("town10_disp", i) for i in range(30, 80)]
# F안 contact sheet와 같은 대표 프레임 6장
REP = ["town15_clear_frame_000010", "town15_clear_frame_000124",
       "town10_rain_frame_000064", "town10_rain_frame_000121",
       "town12_clear_frame_000034", "town12_cloudy_frame_000199"]
GATE = {"delta_ssim": 0.01, "edge_retention": 0.80, "coverage": 0.85}
BASE = {"ssim": 0.6026, "edge": 0.1871, "coverage": 0.912}


def frame_dir(run, index):
    return os.path.join(DATA, run, f"frame_{index:06d}")


def load_gt(run, index):
    return np.asarray(Image.open(os.path.join(frame_dir(run, index), "gt.png"))
                      .convert("RGB").resize((768, 432), Image.LANCZOS))


def frame_points(run, index, max_depth=80.0):
    """어안4 RGB+센서 깊이 -> ego 좌표 점구름. 시맨틱 파일 안 읽음.
    f_depth_redo.frame_points_nosem과 동일 규약."""
    fd = frame_dir(run, index)
    all_pts, all_cols = [], []
    for name in CAMERAS:
        rgb = Image.open(os.path.join(fd, f"{name}.png")).convert("RGB")
        depth = decode_carla_depth(np.asarray(Image.open(
            os.path.join(fd, f"{name}_depth.png")).convert("RGB")))
        h, w = depth.shape
        rgb_small = np.asarray(rgb.resize((w, h), Image.BILINEAR))
        _t, _theta, dirs = ground_range(name, w, h)
        valid = np.isfinite(depth) & (depth > 0.3) & (depth < max_depth)
        pts = (np.array(RIG[name]["pos"])[None, None, :]
               + dirs * depth[..., None])
        valid &= ~((np.abs(pts[..., 0]) < EGO_HALF[0] + 0.25)
                   & (np.abs(pts[..., 1]) < EGO_HALF[1] + 0.25)
                   & (pts[..., 2] < EGO_HALF[2]))
        all_pts.append(pts[valid].astype(np.float32))
        all_cols.append(rgb_small[valid])
    return np.concatenate(all_pts), np.concatenate(all_cols)


def finish_eval(raw_img, hole, gt):
    """구멍 조화 채움 + 자차 합성 + 지표. 반환 (final_img, metrics, cov)."""
    img = fill_holes(raw_img, hole, "harmonic_fast") if hole.any() else raw_img
    final = composite_ego_opaque(img)
    m = image_metrics(final, gt, gt)
    m.pop("ssim_bev")
    cov = coverage_with_ego(float((~hole).mean()))
    return final, m, cov


def aggregate(rows):
    """rows: [{id, run, arms:{name:{ssim_gt,...}}, coverage:{name:cov}}]"""
    names = list(rows[0]["arms"].keys())
    res = {"n": len(rows), "arms": {}}
    for name in names:
        res["arms"][name] = {
            k: round(float(np.mean([r["arms"][name][k] for r in rows])), 4)
            for k in ("ssim_gt", "psnr_gt", "edge_f1_gt", "hist_corr_gt")}
        res["arms"][name]["coverage"] = round(
            float(np.mean([r["coverage"][name] for r in rows])), 4)
        res["arms"][name]["wins_vs_rule"] = int(sum(
            1 for r in rows
            if r["arms"][name]["ssim_gt"] > r["arms"].get(
                "rule", r["arms"][name])["ssim_gt"]))
    groups = {"town15": lambda r: r["run"] == "town15_clear",
              "rain": lambda r: r["run"] == "town10_rain",
              "train3": lambda r: r["run"] in
              ("town10_clear", "town12_clear", "town12_cloudy")}
    res["groups_ssim"] = {}
    for g, f in groups.items():
        sub = [r for r in rows if f(r)]
        if sub:
            res["groups_ssim"][g] = {
                name: round(float(np.mean(
                    [r["arms"][name]["ssim_gt"] for r in sub])), 4)
                for name in names}
    if "rule" in names:
        base = res["arms"]["rule"]
        res["delta_vs_rule"] = {
            name: round(res["arms"][name]["ssim_gt"] - base["ssim_gt"], 4)
            for name in names}
        res["gate"] = {}
        for name in names:
            a = res["arms"][name]
            res["gate"][name] = {
                "delta_ssim": res["delta_vs_rule"][name],
                "edge_retention": round(
                    a["edge_f1_gt"] / max(base["edge_f1_gt"], 1e-9), 4),
                "coverage": a["coverage"],
                "pass": bool(res["delta_vs_rule"][name] >= GATE["delta_ssim"]
                             and a["edge_f1_gt"] >= GATE["edge_retention"]
                             * base["edge_f1_gt"]
                             and a["coverage"] >= GATE["coverage"])}
    res["per_pair"] = {r["id"]: {name: r["arms"][name]["ssim_gt"]
                                 for name in names} for r in rows}
    return res


def label(img, text):
    out = Image.fromarray(img).copy()
    d = ImageDraw.Draw(out)
    d.rectangle([0, 0, 8 + 7 * len(text), 20], fill=(0, 0, 0))
    d.text((4, 4), text, fill=(255, 255, 0))
    return np.asarray(out)


def make_media(out_dir, arm, img_dir):
    """contact sheet(GT|rule|arm, 대표 6장) + GT|arm 영상(표시 50).
    img_dir에 {id}_gt.png, {id}_rule.png, {id}_{arm}.png가 있어야 한다."""
    rows = []
    for pid in REP:
        cells = []
        for suffix, tag in (("gt", "GT"), ("rule", "rule 3DGS"),
                            (arm, arm)):
            p = os.path.join(img_dir, f"{pid}_{suffix}.png")
            im = np.asarray(Image.open(p).convert("RGB")
                            .resize((512, 288), Image.LANCZOS))
            cells.append(label(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    sheet = os.path.join(out_dir, f"contact_sheet_{arm}.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    frames = os.path.join(out_dir, f"frames_{arm}")
    os.makedirs(frames, exist_ok=True)
    for n, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = np.asarray(Image.open(os.path.join(img_dir, f"{pid}_gt.png"))
                        .convert("RGB").resize((512, 288), Image.LANCZOS))
        im = np.asarray(Image.open(os.path.join(
            img_dir, f"{pid}_{arm}.png")).convert("RGB")
            .resize((512, 288), Image.LANCZOS))
        canvas = np.hstack([label(gt, f"GT {pid}"),
                            label(im, f"{arm} {pid}")])
        Image.fromarray(canvas).save(os.path.join(frames, f"{n:03d}.png"))
    video = os.path.join(out_dir, f"gt_vs_{arm}.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(frames, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18", video],
                   check=True, capture_output=True)
    return sheet, video


def save_summary(out_dir, summary):
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
