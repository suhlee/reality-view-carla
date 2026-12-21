#!/usr/bin/env python3
"""야간 톤 매핑 전처리 튜닝 실험 (2026-12-20, Lee 결정).

배경: 야간·보행자 실험에서 CARLA 어안 후처리를 끈 야간 장면은
SSIM 0.2350, 입력 영상에 감마 0.45(어두운 부분을 들어올리는
밝기 보정)를 걸면 0.3106이었다. 이 실험은 톤 매핑(밝기 분포를
다듬는 전처리) 변형을 같은 야간 프레임에서 비교한다.

- 장면: town10_night_nopost 대표 60/130/200,
  town10_night_ped_nopost 보행자 40/90/210 (이전 실험과 동일).
- 렌더 파이프라인은 현행 기본값 그대로: DA3(Depth Anything 3,
  깊이 추정 모델) process_res 336, 짧은 0.4초 시간 누적,
  soft r2 스플랫, 추출 Model3 ego, harmonic_fast 구멍 채움,
  무시맨틱(geo_both).
- 톤 매핑은 입력 어안 영상에 적용한다. 기본은 깊이 추정 입력과
  점구름 색상에 같은 보정을 거는 "both"이고, 감마 0.45와
  CLAHE는 깊이용만/색상용만 분리한 변형도 비교한다. 깊이만
  보정하면 구조(어디에 무엇이 있는지)만 좋아지고 색은 원래
  야간 색을 유지하며, 색상만 보정하면 그 반대다.
- 지표: SSIM/PSNR/엣지 F1(높을수록 좋음), 커버리지(관측 픽셀
  비율), 구멍 MAE(구멍 채움 색과 GT 정답 색의 평균 차이,
  낮을수록 좋음).

변형:
- identity: 무보정 기준선 (이전 0.235 재현 확인용)
- gamma0.35/0.45/0.55/0.65: 감마 스윕. 값이 작을수록 어두운
  부분을 더 들어올린다.
- gamma0.45_s0.60 / _s0.75: 감마 후 전체 밝기를 0.60/0.75배로
  낮춰 GT 밝기 수준에 맞추는 변형. 감마만 걸면 전체가 밝아져
  PSNR이 떨어졌던 문제를 겨냥한다.
- histeq: 히스토그램 평활화(밝기 분포를 고르게 펴기), 휘도 기준.
- clahe: 타일별 히스토그램 평활화에 대비 제한을 건 방식
  (Contrast Limited Adaptive Histogram Equalization), 휘도 기준.
  지역 대비를 살리되 과증폭을 막는다.
- log30: 로그 곡선으로 어두운 부분을 들어올리기.
- reinhard4: Reinhard 톤 매핑(밝은 쪽을 부드럽게 눌러주는
  고전적 방식)을 255에 정규화한 형태.
"""
import argparse
import json
import logging
import os
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw

logging.disable(logging.WARNING)

# 야간 기본 톤 매핑 (2026-12-21 Lee 결정: 감마0.25+0.40배 확정).
# 감마 0.25로 어두운 부분을 강하게 들어올린 뒤 전체 밝기를
# 0.40배로 낮춰 GT 밝기 수준에 맞춘다. 깊이 추정 입력과
# 점구름 색상에 같은 보정을 거는 "both"가 확정 형태다.
# 근거: 야간 격차 실험 같은 표시 50프레임에서 옛 기본
# 감마0.45+0.60배+누적0.4초 SSIM 0.4478 -> 새 조합
# 감마0.25+0.40배+누적0.8초 0.4757, 보행자 구간
# 0.4478 -> 0.4760. 누적 구간 기본값은 geo_nosem의
# DEFAULT_NIGHT_TEMPORAL_OFFSETS가 단일 출처다. 야간 전용이며
# 주간 입력 적용과 주간/야간 자동 전환은 미검증이라 기본
# 경로에서는 야간 모드에서만 켠다. 옛 기본 gamma0.45_s0.60은
# 명시하면 비교용으로 쓸 수 있다.
DEFAULT_NIGHT_TONE = "gamma0.25_s0.40"
DEFAULT_NIGHT_TONE_GAMMA = 0.25
DEFAULT_NIGHT_TONE_SCALE = 0.40

SPECS = [("town10_night_nopost", 60),
         ("town10_night_nopost", 130),
         ("town10_night_nopost", 200),
         ("town10_night_ped_nopost", 40),
         ("town10_night_ped_nopost", 90),
         ("town10_night_ped_nopost", 210)]

# (이름, 깊이용 톤, 색상용 톤)
VARIANTS = [
    ("identity", "identity", "identity"),
    ("gamma0.35", "gamma0.35", "gamma0.35"),
    ("gamma0.45", "gamma0.45", "gamma0.45"),
    ("gamma0.55", "gamma0.55", "gamma0.55"),
    ("gamma0.65", "gamma0.65", "gamma0.65"),
    ("gamma0.45_s0.60", "gamma0.45_s0.60", "gamma0.45_s0.60"),
    ("gamma0.45_s0.75", "gamma0.45_s0.75", "gamma0.45_s0.75"),
    ("histeq", "histeq", "histeq"),
    ("clahe", "clahe", "clahe"),
    ("clahe4", "clahe4", "clahe4"),
    ("log30", "log30", "log30"),
    ("reinhard4", "reinhard4", "reinhard4"),
    ("gamma0.45_depth_only", "gamma0.45", "identity"),
    ("gamma0.45_color_only", "identity", "gamma0.45"),
    ("clahe_depth_only", "clahe", "identity"),
    ("clahe_color_only", "identity", "clahe"),
    # 2차 미세 조정: 1차 최고 gamma0.45_s0.60 주변 스케일 스윕과
    # 깊이는 밝게(구조), 색상은 GT 밝기에 맞추는 분리 조합.
    ("gamma0.45_s0.50", "gamma0.45_s0.50", "gamma0.45_s0.50"),
    ("gamma0.45_s0.55", "gamma0.45_s0.55", "gamma0.45_s0.55"),
    ("gamma0.45_s0.65", "gamma0.45_s0.65", "gamma0.45_s0.65"),
    ("gamma0.35_s0.50", "gamma0.35_s0.50", "gamma0.35_s0.50"),
    ("gamma0.55_s0.70", "gamma0.55_s0.70", "gamma0.55_s0.70"),
    ("gamma0.45depth_s0.60color", "gamma0.45", "gamma0.45_s0.60"),
    ("gamma0.35depth_s0.60color", "gamma0.35", "gamma0.45_s0.60"),
    ("gamma0.45_s0.60_depth_only", "gamma0.45_s0.60", "identity"),
    # 3차: 2차 최고 gamma0.35_s0.50 주변 탐색 + 승자 분리 확인.
    ("gamma0.25_s0.40", "gamma0.25_s0.40", "gamma0.25_s0.40"),
    ("gamma0.30_s0.45", "gamma0.30_s0.45", "gamma0.30_s0.45"),
    ("gamma0.35_s0.45", "gamma0.35_s0.45", "gamma0.35_s0.45"),
    ("gamma0.35_s0.55", "gamma0.35_s0.55", "gamma0.35_s0.55"),
    ("gamma0.40_s0.55", "gamma0.40_s0.55", "gamma0.40_s0.55"),
    ("gamma0.35_s0.50_color_only", "identity", "gamma0.35_s0.50"),
    ("gamma0.35depth_s0.50color", "gamma0.35", "gamma0.35_s0.50"),
    # 4차: 3차 최고 gamma0.25_s0.40 주변 + 색상만 분리 확인.
    ("gamma0.15_s0.30", "gamma0.15_s0.30", "gamma0.15_s0.30"),
    ("gamma0.20_s0.35", "gamma0.20_s0.35", "gamma0.20_s0.35"),
    ("gamma0.25_s0.35", "gamma0.25_s0.35", "gamma0.25_s0.35"),
    ("gamma0.25_s0.45", "gamma0.25_s0.45", "gamma0.25_s0.45"),
    ("gamma0.25_s0.40_color_only", "identity", "gamma0.25_s0.40"),
    ("gamma0.20_s0.35_color_only", "identity", "gamma0.20_s0.35"),
    # 5차: 극단 감마 정점 확인. 깊이 톤이 커버리지를 깎는지,
    # 색상만으로 같은 점수가 나오는지 본다.
    ("gamma0.10_s0.25", "gamma0.10_s0.25", "gamma0.10_s0.25"),
    ("gamma0.10_s0.25_color_only", "identity", "gamma0.10_s0.25"),
    ("gamma0.15_s0.30_color_only", "identity", "gamma0.15_s0.30"),
    ("gamma0.15_s0.25_color_only", "identity", "gamma0.15_s0.25"),
]


def _lut(tone):
    """점별(pointwise) 톤 곡선의 256단계 룩업 테이블."""
    x = np.arange(256, dtype=np.float64) / 255.0
    if tone.startswith("gamma"):
        rest = tone[len("gamma"):]
        if "_s" in rest:
            g, s = rest.split("_s")
            y = float(s) * x ** float(g)
        else:
            y = x ** float(rest)
    elif tone.startswith("log"):
        k = float(tone[len("log"):])
        y = np.log1p(k * x) / np.log1p(k)
    elif tone.startswith("reinhard"):
        a = float(tone[len("reinhard"):])
        y = (a * x / (1.0 + a * x)) / (a / (1.0 + a))
    else:
        raise ValueError(f"unknown pointwise tone {tone}")
    return np.clip(np.rint(y * 255.0), 0, 255).astype(np.uint8)


def tone_lut(tone):
    """점별 톤이면 256단계 룩업 테이블, 아니면 None.

    GPU 경로가 CPU apply_tone과 비트 동일하게 톤을 걸 수
    있게 공개한다 (2026-12-21 실시간 속도 최적화).
    """
    if tone == "identity" or tone == "histeq" \
            or tone.startswith("clahe"):
        return None
    return _lut(tone)


def _luminance(img):
    return (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1]
            + 0.114 * img[:, :, 2])


def _apply_luminance_map(img, y_mapped):
    """휘도를 y_mapped로 바꾸고 색 비율은 유지한다."""
    y = _luminance(img.astype(np.float64))
    scale = y_mapped / np.maximum(y, 1.0)
    out = img.astype(np.float64) * scale[:, :, None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _histeq_lut(y_uint8):
    hist = np.bincount(y_uint8.ravel(), minlength=256).astype(np.float64)
    cdf = np.cumsum(hist)
    cdf_min = cdf[cdf > 0][0] if (cdf > 0).any() else 0.0
    denom = max(y_uint8.size - cdf_min, 1.0)
    lut = np.clip(np.rint((cdf - cdf_min) / denom * 255.0), 0, 255)
    return lut.astype(np.uint8)


def _clahe_y(y, tiles=8, clip_limit=2.0):
    """휘도 CLAHE. 타일별 히스토그램 평활화 + 대비 제한 +
    타일 중심 사이 이중선형 보간 (cv2 없이 numpy로 구현)."""
    h, w = y.shape
    y8 = np.clip(np.rint(y), 0, 255).astype(np.uint8)
    # 타일 경계와 중심
    ys = np.linspace(0, h, tiles + 1).astype(int)
    xs = np.linspace(0, w, tiles + 1).astype(int)
    luts = np.zeros((tiles, tiles, 256), dtype=np.float32)
    for ty in range(tiles):
        for tx in range(tiles):
            tile = y8[ys[ty]:ys[ty + 1], xs[tx]:xs[tx + 1]]
            hist = np.bincount(tile.ravel(),
                               minlength=256).astype(np.float64)
            clip = clip_limit * tile.size / 256.0
            excess = np.maximum(hist - clip, 0.0).sum()
            hist = np.minimum(hist, clip) + excess / 256.0
            cdf = np.cumsum(hist)
            luts[ty, tx] = cdf / max(cdf[-1], 1.0) * 255.0
    cy = (ys[:-1] + ys[1:] - 1) / 2.0
    cx = (xs[:-1] + xs[1:] - 1) / 2.0

    def weights(n, centers):
        idx = np.searchsorted(centers, np.arange(n)) - 1
        idx = np.clip(idx, 0, len(centers) - 2)
        c0, c1 = centers[idx], centers[idx + 1]
        t = np.clip((np.arange(n) - c0) / np.maximum(c1 - c0, 1.0),
                    0.0, 1.0).astype(np.float32)
        return idx, t

    iy, wy = weights(h, cy)
    ix, wx = weights(w, cx)
    y_idx = y8.astype(int)
    top = (luts[iy[:, None], ix[None, :], y_idx] * (1 - wx)[None, :]
           + luts[iy[:, None], ix[None, :] + 1, y_idx] * wx[None, :])
    bot = (luts[iy[:, None] + 1, ix[None, :], y_idx]
           * (1 - wx)[None, :]
           + luts[iy[:, None] + 1, ix[None, :] + 1, y_idx]
           * wx[None, :])
    return top * (1 - wy)[:, None] + bot * wy[:, None]


def apply_tone(img, tone):
    """uint8 RGB 영상에 톤 매핑을 적용한다 (순수 함수)."""
    if tone == "identity":
        return img
    if tone == "histeq":
        y = _luminance(img.astype(np.float64))
        lut = _histeq_lut(np.clip(np.rint(y), 0, 255).astype(np.uint8))
        return _apply_luminance_map(img, lut[np.clip(
            np.rint(y), 0, 255).astype(int)].astype(np.float64))
    if tone.startswith("clahe"):
        clip = float(tone[len("clahe"):]) if len(tone) > 5 else 2.0
        y = _luminance(img.astype(np.float64))
        return _apply_luminance_map(img, _clahe_y(y, clip_limit=clip))
    return _lut(tone)[img]


def apply_night_tone(img, tone=DEFAULT_NIGHT_TONE):
    """야간 기본 톤 매핑 진입점 (기본 감마0.45+0.60배)."""
    return apply_tone(img, tone)


def variant_summary(rows):
    """변형별 평균 집계 (순수 함수, 단위 테스트 대상)."""
    keys = ("ssim", "psnr", "edge_f1", "coverage", "hole_frac",
            "hole_mae", "anchor_frac_mean", "past_kept_frac",
            "input_brightness")
    out = {}
    for name in dict.fromkeys(r["variant"] for r in rows):
        sub = [r for r in rows if r["variant"] == name]
        entry = {k: round(float(np.mean([r[k] for r in sub])), 4)
                 for k in keys if k in sub[0]}
        for run in dict.fromkeys(r["run"] for r in sub):
            rsub = [r for r in sub if r["run"] == run]
            entry[run] = {
                k: round(float(np.mean([r[k] for r in rsub])), 4)
                for k in ("ssim", "psnr", "edge_f1", "coverage",
                          "hole_mae")}
        out[name] = entry
    return out


def make_tone_da3(model_path):
    """깊이용/색상용 톤을 분리 적용하는 DA3 래퍼를 만든다.

    깊이는 (깊이 톤, 프레임, 카메라) 단위로 캐시해 분리 변형이
    both 변형의 깊이를 재사용한다. 색상 축소본은 변형마다
    비우는 캐시에 둔다.
    """
    from geo_nosem import Da3DepthMode

    class ToneDa3(Da3DepthMode):
        def __init__(self, path):
            super().__init__(path, "geo", eval_gt=False)
            self.depth_tone = "identity"
            self.color_tone = "identity"
            self._depth_cache = {}
            self._color_cache = {}

        def fused_depth(self, frame_dir, name):
            orig = self._img_cache.pop((frame_dir, name), None)
            if orig is None:
                orig = np.asarray(Image.open(os.path.join(
                    frame_dir, f"{name}.png")).convert("RGB"))
            key = (self.depth_tone, frame_dir, name)
            if key not in self._depth_cache:
                self._img_cache[(frame_dir, name)] = apply_tone(
                    orig, self.depth_tone)
                self._cache.pop((self.anchor_mode, frame_dir, name),
                                None)
                self._depth_cache[key] = super().fused_depth(
                    frame_dir, name)
            ckey = (self.color_tone, frame_dir, name)
            if ckey not in self._color_cache:
                colored = apply_tone(orig, self.color_tone)
                self._color_cache[ckey] = np.asarray(
                    Image.fromarray(colored).resize(
                        (640, 360), Image.BILINEAR))
            self._rgb_small_cache[(frame_dir, name)] = \
                self._color_cache[ckey]
            return self._depth_cache[key]

    return ToneDa3(model_path)


def render_one(args, da3, run, idx):
    from geo_da3 import image_metrics
    from geo_ego import draw_ego_default
    from geo_inpaint import fill_holes, hole_stats
    from geo_night_ped import ped_pixels
    from geo_nosem import collect_variant, load_meta
    from geo_splat import edge_f1, splat_soft

    by_anchor = {"geo": da3, "sem": da3}
    points, colors, gt, used, extra = collect_variant(
        args.data_root, run, idx, by_anchor, "geo_both")
    img, _hole, zbuf = splat_soft(points, colors, 2.0)
    img, zbuf = draw_ego_default(img, zbuf)
    hole = ~np.isfinite(zbuf)
    filled = fill_holes(img, hole, "harmonic_fast")
    m = image_metrics(filled, gt, filled)
    hole_mae = (float(np.abs(filled[hole].astype(np.float64)
                             - gt[hole].astype(np.float64)).mean())
                if hole.any() else 0.0)
    frame_dir = os.path.join(args.data_root, run, f"frame_{idx:06d}")
    front = np.asarray(Image.open(os.path.join(
        frame_dir, "front.png")).convert("RGB"))
    row = {
        "run": run, "index": idx,
        "ssim": round(m["ssim_gt"], 4),
        "psnr": m["psnr_gt"],
        "edge_f1": round(edge_f1(filled, gt), 4),
        "coverage": round(float((~hole).mean()), 4),
        "hole": hole_stats(hole),
        "hole_frac": round(float(hole.mean()), 4),
        "hole_mae": round(hole_mae, 2),
        "gt_brightness": round(float(gt.mean()), 2),
        "input_brightness": round(float(apply_tone(
            front, da3.color_tone).mean()), 2),
        "ped_px": ped_pixels(frame_dir),
        "points": int(len(points)),
        "frames_used": used,
        "anchor_frac_mean": round(extra["anchor_frac_mean"], 4),
        "past_kept_frac": round(extra["past_kept_frac"], 4),
    }
    return row, gt, filled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.expanduser(
        "~/carla-work/da3-weights/DA3-BASE"))
    ap.add_argument("--variants", default=None,
                    help="쉼표 구분 변형 이름. 생략하면 전체")
    ap.add_argument("--skip-video", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    variants = VARIANTS
    if args.variants:
        want = args.variants.split(",")
        variants = [v for v in VARIANTS if v[0] in want]

    import torch
    assert torch.cuda.is_available(), "CUDA 필요"
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    da3 = make_tone_da3(args.model)
    print("DA3 loaded", round(time.time() - t_start, 1), "s",
          flush=True)

    rows, sheets = [], {}
    for name, depth_tone, color_tone in variants:
        da3.depth_tone, da3.color_tone = depth_tone, color_tone
        da3._color_cache.clear()
        t0 = time.time()
        for run, idx in SPECS:
            row, gt, filled = render_one(args, da3, run, idx)
            row = {"variant": name, "depth_tone": depth_tone,
                   "color_tone": color_tone, **row}
            rows.append(row)
            if idx in (130, 40):
                sheets[(name, run)] = (gt, filled)
            Image.fromarray(filled).save(os.path.join(
                args.out, f"{name}_{run}_{idx}_result.jpg"),
                quality=88)
            print(name, run, idx, "ssim", row["ssim"],
                  "cov", row["coverage"], "f1", row["edge_f1"],
                  flush=True)
            with open(os.path.join(args.out, "metrics.json"),
                      "w") as f:
                json.dump(rows, f, ensure_ascii=False, indent=2)
        print(name, "done", round(time.time() - t0, 1), "s",
              flush=True)

    summary = variant_summary(rows)
    best = max(summary, key=lambda n: summary[n]["ssim"])
    out_summary = {
        "variants": summary,
        "best_by_ssim": best,
        "elapsed_s": round(time.time() - t_start, 1),
        "peak_vram_mib": round(
            torch.cuda.max_memory_allocated() / 1024 ** 2),
    }
    from geo_ego import ego_renderer_status
    out_summary["ego_renderer"] = ego_renderer_status()
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(out_summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: summary[k]["ssim"] for k in summary},
                     ensure_ascii=False))
    print("best", best, summary[best]["ssim"], flush=True)

    # 콘택트 시트: 변형별 행, GT|결과 (야간 130, 보행자 야간 40).
    W, H = 384, 216
    sheet = Image.new("RGB", (W * 4, (H + 22) * len(variants)),
                      (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for r, (name, _d, _c) in enumerate(variants):
        y = r * (H + 22)
        draw.text((6, y + 5),
                  f"{name} SSIM {summary[name]['ssim']} "
                  f"F1 {summary[name]['edge_f1']} "
                  f"cov {summary[name]['coverage']}",
                  fill=(255, 255, 255))
        for c, run in enumerate(("town10_night_nopost",
                                 "town10_night_ped_nopost")):
            gt, filled = sheets[(name, run)]
            sheet.paste(Image.fromarray(gt).resize((W, H)),
                        (c * W * 2, y + 22))
            sheet.paste(Image.fromarray(filled).resize((W, H)),
                        (c * W * 2 + W, y + 22))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"),
               quality=88)

    if args.skip_video:
        return
    # 최고 변형 영상: 보행자 야간 20~90 stride 2, ema05 평활,
    # GT|결과 2분할 (이전 야간 영상과 같은 구간).
    from geo_da3 import image_metrics
    from geo_flicker import TemporalSmoother
    from geo_nosem import collect_variant, render
    from geo_video import label_frame, temporal_metrics

    name, depth_tone, color_tone = next(
        v for v in VARIANTS if v[0] == best)
    da3.depth_tone, da3.color_tone = depth_tone, color_tone
    da3._color_cache.clear()
    run = "town10_night_ped_nopost"
    seg_dir = os.path.join(args.out, "video_frames")
    os.makedirs(seg_dir, exist_ok=True)
    smoother = TemporalSmoother("ema05")
    vrows, prev = [], None
    indices = list(range(20, 91, 2))
    for n, idx in enumerate(indices):
        points, colors, gt, _used, _extra = collect_variant(
            args.data_root, run, idx, {"geo": da3, "sem": da3},
            "geo_both")
        raw, cov = render(points, colors,
                          modes=("soft_r2",))["soft_r2"]
        img = smoother(raw)
        m = image_metrics(img, gt, img)
        vrow = {"index": idx, "ssim": m["ssim_gt"],
                "coverage": round(cov, 4)}
        if prev is not None:
            vrow.update({k: round(v, 3) for k, v in
                         temporal_metrics(prev[0], img, prev[1],
                                          gt).items()})
        prev = (img, gt)
        vrows.append(vrow)
        frame = label_frame(gt, img, f"{run} {name} frame {idx}",
                            smoothing="ema05")
        Image.fromarray(frame).save(os.path.join(
            seg_dir, f"frame_{n:04d}.png"))
        print("video", idx, vrow["ssim"], f"{n + 1}/{len(indices)}",
              flush=True)
    video = os.path.join(
        args.out, f"town10_night_ped_nopost_{name}_gt_vs_geo.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "10",
         "-i", os.path.join(seg_dir, "frame_%04d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
         video], check=True, capture_output=True)
    temp = [r for r in vrows if "excess_flicker" in r]
    video_summary = {
        "variant": best, "run": run, "frames": len(vrows),
        "indices": [indices[0], indices[-1]], "stride": 2,
        "smoothing": "ema05",
        "ssim_mean": round(float(np.mean(
            [r["ssim"] for r in vrows])), 4),
        "ssim_min": round(float(np.min(
            [r["ssim"] for r in vrows])), 4),
        "coverage_mean": round(float(np.mean(
            [r["coverage"] for r in vrows])), 4),
        "excess_flicker_mean": round(float(np.mean(
            [r["excess_flicker"] for r in temp])), 3),
        "video": os.path.basename(video),
        "rows": vrows,
    }
    with open(os.path.join(args.out, "video_metrics.json"),
              "w") as f:
        json.dump(video_summary, f, ensure_ascii=False, indent=2)
    print("video done", video_summary["ssim_mean"],
          video_summary["coverage_mean"], flush=True)


if __name__ == "__main__":
    main()
