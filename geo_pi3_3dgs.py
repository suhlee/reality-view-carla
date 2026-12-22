#!/usr/bin/env python3
"""11번 π³+Fisheye3R+3DGS (2026-12-22, 메인 트랙, 15개 조합 직렬).

10번 최고 설정(인접 쌍 입력 + 미세조정 토큰 + 신뢰도 상위 50% +
누적 1.2초 + ema0.35, 점구름 SSIM 0.5897) 위에 3DGS 그리기만
얹고, 불투명도/크기/누적/신뢰도/평활/입력묶음을 π³ 노이즈에
맞춰 따로 튜닝한다. 자차 분리 합성 기본. 게이트: 자차분리
베이스 SSIM 0.5753 대비 +0.01 이상, 엣지 유지 표시·키 80%
이상, 커버리지 0.85 이상. π³ 가중치는 CC BY-NC 4.0 비상업
격리 실험 전용. 같은 town10_day 표시 50프레임/키프레임 26장.
"""
import argparse, itertools, json, os, statistics, subprocess, sys, time
# DA3 venv(gsplat)와 VGGT venv(uniception)를 함께 쓰기 위해 뒤에 붙인다
sys.path.append(os.path.expanduser(
    "~/carla-work/vggt-fisheye3r-exp/venv/lib/python3.12/site-packages"))
import gsplat  # noqa: F401  (π³ 임포트 전 CUDA 확장 초기화 고정)
from gsplat import rasterization as _gs_rasterization  # noqa: F401
import numpy as np
from PIL import Image
from geo_3dgs_render import render_3dgs
from geo_flicker import ema_sequence, label_frame
from geo_nosem import warmup_splat_kernel
from geo_splat import edge_f1
from geo_video import _load_gt, _load_meta, is_keyframe
from geo_slerp import display_sequence
from geo_night_gap import sequence_metrics
import geo_pi3_native as pi3
from geo_pi3_native import (BASE, COV_FLOOR, INDICES, RUN, Cache,
                            Pi3Native, collect)
pi3.ACCUM["a12"] = (0, -4, -8, -12, -16, -20, -24)
pi3.NEEDED = sorted({k + o for k in pi3.KEYS
                     for offs in pi3.ACCUM.values()
                     for o in offs if k + o >= 0})
from geo_ego_separated import (composite_ego_opaque,
                               composite_sequence_opaque,
                               coverage_with_ego, fill_surround_holes,
                               filter_ego_points)


def render_keys(key_points, gts, kwargs):
    renders, zbufs, covs = [None]*len(INDICES), [None]*len(INDICES), \
        [None]*len(INDICES)
    ms, f1s, infos = [], [], []
    ki = 0
    for n in range(len(INDICES)):
        if not is_keyframe(n, len(INDICES)):
            continue
        pts, cols = key_points[ki]; ki += 1
        pts, cols = filter_ego_points(pts, cols)
        pts = pts.detach().cpu().numpy() if hasattr(pts, "detach") else pts
        cols = cols.detach().cpu().numpy() if hasattr(cols, "detach") else cols
        t0 = time.perf_counter()
        img, cov, zbuf, info = render_3dgs(
            pts.astype(np.float32),
            np.clip(cols, 0, 255).astype(np.uint8),
            backend="gsplat", ego=False,
            max_gaussians=1500000, **kwargs)
        img = fill_surround_holes(img, zbuf)
        ms.append((time.perf_counter()-t0)*1000)
        renders[n], zbufs[n], covs[n] = img, zbuf, cov
        f1s.append(edge_f1(composite_ego_opaque(img), gts[n]))
        infos.append(info)
    agg = {}
    if infos and infos[0]:
        agg = {"gaussians_median": int(statistics.median(
                   i["gaussians"] for i in infos)),
               "build_ms_median": round(statistics.median(
                   i["build_ms"] for i in infos), 1),
               "gs_render_ms_median": round(statistics.median(
                   i["render_ms"] for i in infos), 1)}
    return renders, zbufs, covs, round(float(np.mean(f1s)), 4), ms, agg


def evaluate(name, rendered, collect_ms, gts, metas, alpha=0.35):
    renders, zbufs, covs, edge_key, render_ms, agg = rendered
    seq, holes = display_sequence(renders, zbufs, metas, "slerp2")
    imgs = seq if alpha >= 1.0 else ema_sequence(seq, alpha)
    imgs = composite_sequence_opaque(imgs)
    coverages = list(covs); hole_iter = iter(holes)
    for n in range(len(INDICES)):
        if not is_keyframe(n, len(INDICES)):
            coverages[n] = 1.0 - next(hole_iter)
    coverages = [coverage_with_ego(c) for c in coverages]
    elapsed = [c+r for c, r in zip(collect_ms, render_ms)]
    m = sequence_metrics(imgs, gts, coverages, elapsed)
    m.pop("rows", None)
    m["edge_f1"] = round(float(np.mean(
        [edge_f1(im, gt) for im, gt in zip(imgs, gts)])), 4)
    m["edge_f1_key"] = edge_key
    m["render_median_ms"] = round(statistics.median(render_ms), 1)
    m.update(agg)
    m["edge_retention_disp"] = round(m["edge_f1"]/BASE["edge_disp"], 4)
    m["edge_retention_key"] = round(edge_key/BASE["edge_key"], 4)
    m["delta_ssim_vs_base"] = round(m["ssim_mean"]-BASE["ssim"], 4)
    m["gate_pass"] = bool(m["delta_ssim_vs_base"] >= 0.01
                          and m["edge_retention_disp"] >= 0.8
                          and m["edge_retention_key"] >= 0.8
                          and m["coverage_mean"] >= COV_FLOOR)
    print(name, "ema", alpha, json.dumps(m), flush=True)
    return m, imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    root = os.path.expanduser("~/carla-work")
    gts = [_load_gt(root, RUN, i) for i in INDICES]
    metas = [_load_meta(root, RUN, i) for i in INDICES]
    print("splat warmup", warmup_splat_kernel(), flush=True)
    # π³ 모델 로드 후 gsplat CUDA 확장 로드가 깨지므로 먼저 렌더해 고정
    _pts = np.random.randn(1000, 3).astype(np.float32)
    _pts[:, 0] += 10; _pts[:, 2] = np.abs(_pts[:, 2])
    render_3dgs(_pts, np.full((1000, 3), 128, np.uint8),
                backend="gsplat", ego=False, opacity=0.35,
                dist_coef=0.009)
    print("gsplat warm render ok", flush=True)
    net = Pi3Native(); cache = Cache(net)
    cache.prefetch("pair", "ft")
    cache.prefetch("surround", "ft")
    print("infer median ms", round(statistics.median(net.infer_ms), 1)
          if net.infer_ms else None, flush=True)
    results, images, pts_cache = {}, {}, {}

    def get_points(grouping, conf, accum):
        key = (grouping, conf, accum)
        if key not in pts_cache:
            pts_cache[key] = collect(
                cache, grouping, "ft", "depth_ray", conf,
                "raw" if grouping == "pair" else "ema", accum)
        return pts_cache[key]

    def run(name, conf, accum, op, dc, alpha=0.35, grouping="pair"):
        kp, cms = get_points(grouping, conf, accum)
        rend = render_keys(kp, gts, dict(scale_mode="iso_dist",
                                         opacity=op, dist_coef=dc))
        m, imgs = evaluate(name, rend, cms, gts, metas, alpha)
        m.update({"grouping": grouping, "conf_keep": conf,
                  "accum": accum, "opacity": op,
                  "dist_coef": dc, "ema_alpha": alpha,
                  "collect_median_ms": round(statistics.median(cms), 1)})
        results[name] = m; images[name] = imgs
        with open(os.path.join(args.out, "summary_partial.json"), "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        return m

    def rank(names):
        ok = [n for n in names if results[n]["edge_retention_disp"] >= 0.8
              and results[n]["edge_retention_key"] >= 0.8
              and results[n]["coverage_mean"] >= COV_FLOOR]
        pool = ok or list(names)
        return sorted(pool, key=lambda n: -results[n]["ssim_mean"])

    # 1단계: 불투명도 x 크기 (10번 승자 쌍 conf0.5, 누적1.2, ema0.35)
    stage1 = []
    for op, dc in itertools.product((0.10, 0.15, 0.20, 0.35, 0.45, 0.60),
                                    (0.006, 0.009, 0.012, 0.016)):
        name = f"s1_pair_conf0.5_a12_op{op}_dc{dc}"
        try:
            run(name, 0.5, "a12", op, dc); stage1.append(name)
        except Exception as e:
            print(name, "FAILED", repr(e), flush=True)
    top1 = rank(stage1)[:3]
    print("STAGE1_TOP", top1, flush=True)

    # 2단계: 상위 3종 누적 x 신뢰도 x 입력묶음 교차
    for name in top1:
        op, dc = results[name]["opacity"], results[name]["dist_coef"]
        for grouping, accum, conf in itertools.product(
                ("pair", "surround"), ("cur", "a04", "a08", "a12"),
                (0.4, 0.5, 0.6, 0.7)):
            if grouping == "pair" and accum == "a12" and conf == 0.5:
                continue
            n2 = f"s2_op{op}_dc{dc}_{grouping}_{accum}_conf{conf}"
            if n2 in results:
                continue
            try:
                run(n2, conf, accum, op, dc, grouping=grouping)
            except Exception as e:
                print(n2, "FAILED", repr(e), flush=True)

    # 3단계: 상위 3종 평활 교차
    cand = rank(list(results))[:3]
    print("STAGE2_TOP", cand, flush=True)
    for name in cand:
        r = results[name]
        for alpha in (0.5, 0.2, 0.1):
            n3 = f"{name}_ema{alpha}"
            try:
                run(n3, r["conf_keep"], r["accum"], r["opacity"],
                    r["dist_coef"], alpha, grouping=r["grouping"])
            except Exception as e:
                print(n3, "FAILED", repr(e), flush=True)

    gated = [n for n, m in results.items() if m["gate_pass"]]
    best = max(gated or rank(list(results)),
               key=lambda n: results[n]["ssim_mean"])
    summary = {"base": BASE, "best": best, "best_result": results[best],
               "gate_pass_any": bool(gated),
               "peak_vram_mib": int(net.peak_mib),
               "infer_median_ms": round(statistics.median(net.infer_ms), 1)
               if net.infer_ms else None,
               "variants": results}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("BEST", best, json.dumps(results[best]),
          "gate", bool(gated), flush=True)

    imgs = images[best]; mid = len(INDICES)//2
    Image.fromarray(label_frame(
        gts[mid], imgs[mid],
        f"11 pi3-3dgs {best} SSIM {results[best]['ssim_mean']}",
        smoothing="ego_separated")).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    seg = os.path.join(args.out, "frames"); os.makedirs(seg, exist_ok=True)
    for n, (img, gt) in enumerate(zip(imgs, gts)):
        Image.fromarray(label_frame(
            gt, img, f"11 pi3-3dgs frame {INDICES[n]}",
            smoothing="ego_separated")).save(
            os.path.join(seg, f"frame_{n:04d}.png"))
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    os.path.join(args.out, "gt_vs_pi3_3dgs_best.mp4")],
                   check=True, capture_output=True)
    with open(os.path.join(args.out, "media_name.txt"), "w") as f:
        f.write(best + "\n")


if __name__ == "__main__":
    main()
