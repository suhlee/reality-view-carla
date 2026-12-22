#!/usr/bin/env python3
"""2번 DA3+3DGS 보완 (2026-12-22, Lee 결정: 3번 끝내고 2번 복귀).

1차(로그 123) 미완 항목만 채운다:
1) 평활 튜닝: 표시 방식(slerp2/hold2/slerp2_causal) x ema 강도
   (1.0/0.7/0.5/0.3/0.2) + gated. 베이스 점구름에도 같은 평활을
   적용해 평활 자체의 이득과 3DGS 이득을 분리한다.
2) 법선 정렬 납작 가우시안(anisotropic): 복셀 축소 점구름에서
   Open3D로 법선 추정, flat_ratio 0.1/0.25/0.5.
3) 불투명도 0.35 이하(0.15~0.35) x 크기 계수 상향
   (dist_coef 0.006~0.020) 격자.

조건: 같은 town10_day 표시 50프레임/키프레임 26장, DA3 어안
가상 핀홀 펼치기 native 깊이, 3DGS 누적 0초(1차 승자 조건),
베이스 점구름 누적 0.4초(기본값). 채택 게이트 ΔSSIM>=+0.01
(베이스 0.5745 대비), 엣지 유지>=80%(표시·키 둘 다).
엣지가 무너진 변형은 SSIM이 올라도 탈락으로 표시한다.
"""
import argparse, json, os, statistics, subprocess, time
import numpy as np
from PIL import Image
from geo_3dgs_render import render_3dgs, voxel_downsample
from geo_sdxl_combo import make_depth_src

BASE_SSIM, BASE_EDGE_DISP, BASE_EDGE_KEY = 0.5745, 0.1061, 0.1776

GRID = []
for op in (0.15, 0.20, 0.25, 0.30, 0.35):
    for dc in (0.006, 0.009, 0.012, 0.016, 0.020):
        GRID.append((f"iso_op{op}_dc{dc}",
                     dict(scale_mode="iso_dist", opacity=op, dist_coef=dc)))

FLAT = []
for vox in (0.05, 0.08):
    for fr in (0.1, 0.25, 0.5):
        for op, dc in ((0.25, 0.006), (0.35, 0.006), (0.25, 0.012)):
            FLAT.append((f"flat_vox{vox}_fr{fr}_op{op}_dc{dc}", vox,
                         dict(scale_mode="iso_dist", opacity=op,
                              dist_coef=dc, flat_ratio=fr)))

SMOOTH_MODES = ("slerp2", "hold2", "slerp2_causal")
SMOOTH_ALPHAS = (1.0, 0.7, 0.5, 0.3, 0.2)


def estimate_normals(points, radius=0.25, max_nn=30):
    """복셀 축소 점구름의 법선. Open3D 우선, 없으면 scipy PCA."""
    pts = np.asarray(points, dtype=np.float64)
    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=radius, max_nn=max_nn))
        n = np.asarray(pcd.normals)
    except Exception:
        from scipy.spatial import cKDTree
        tree = cKDTree(pts)
        _, idx = tree.query(pts, k=min(max_nn, len(pts)))
        neigh = pts[idx]
        cov = np.einsum("nki,nkj->nij", neigh - pts[:, None],
                        neigh - pts[:, None])
        _, vecs = np.linalg.eigh(cov)
        n = vecs[:, :, 0]
    bad = ~np.isfinite(n).all(axis=1) | (np.linalg.norm(n, axis=1) < 1e-6)
    n[bad] = np.array([0.0, 0.0, 1.0])
    return (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32), \
        float(bad.mean())


def apply_smoothing(renders, zbufs, metas, mode, alpha):
    from geo_flicker import ema_sequence, gated_ema_sequence
    from geo_slerp import display_sequence
    seq, holes = display_sequence(renders, zbufs, metas, mode)
    if alpha == "gated05":
        return gated_ema_sequence(seq, 0.5, 24.0), holes
    if alpha >= 1.0:
        return seq, holes
    return ema_sequence(seq, alpha), holes


def metrics_for(imgs, gts, coverages, elapsed_ms):
    from geo_night_gap import sequence_metrics
    from geo_splat import edge_f1
    m = sequence_metrics(imgs, gts, coverages, elapsed_ms)
    m.pop("rows", None)
    m["edge_f1"] = round(float(np.mean(
        [edge_f1(im, gt) for im, gt in zip(imgs, gts)])), 4)
    return m


def render_keys(key_data, indices, gts, kind, kwargs=None):
    """키프레임 렌더만 수행하고 표시 열은 나중에 만든다.

    key_data: 3dgs면 (points, colors[, normals]) 목록,
    base면 점구름 목록. 반환 renders/zbufs/covs/edge_key/ms/agg.
    """
    from geo_splat import edge_f1
    from geo_video import is_keyframe
    total = len(indices)
    renders, zbufs, covs = [None] * total, [None] * total, [None] * total
    render_ms, f1s, infos = [], [], []
    ki = 0
    for n in range(total):
        if not is_keyframe(n, total):
            continue
        t0 = time.perf_counter()
        if kind == "base":
            from geo_nosem import render
            points, colors = key_data[ki]
            img, cov, zbuf = render(
                points, colors, modes=("soft_r2",), return_zbuf=True,
                ego_brightness=1.0, splat_mode="scale30_tol15")["soft_r2"]
            info = {}
        else:
            item = key_data[ki]
            normals = item[2] if len(item) > 2 else None
            img, cov, zbuf, info = render_3dgs(
                item[0], item[1], normals=normals, backend="gsplat",
                ego=True, ego_brightness=1.0,
                max_gaussians=1500000, **kwargs)
        render_ms.append((time.perf_counter() - t0) * 1000)
        renders[n], zbufs[n], covs[n] = img, zbuf, cov
        f1s.append(edge_f1(img, gts[n]))
        infos.append(info)
        ki += 1
    agg = {}
    if infos and infos[0]:
        agg = {
            "gaussians_median": int(statistics.median(
                i["gaussians"] for i in infos)),
            "build_ms_median": round(statistics.median(
                i["build_ms"] for i in infos), 1),
            "gs_render_ms_median": round(statistics.median(
                i["render_ms"] for i in infos), 1),
        }
    return renders, zbufs, covs, round(float(np.mean(f1s)), 4), render_ms, agg


def evaluate(name, rendered, indices, gts, metas, collect_ms,
             mode="slerp2", alpha=0.5):
    from geo_video import is_keyframe
    renders, zbufs, covs, edge_key, render_ms, agg = rendered
    imgs, holes = apply_smoothing(renders, zbufs, metas, mode, alpha)
    coverages = list(covs)
    hole_iter = iter(holes)
    for n in range(len(indices)):
        if not is_keyframe(n, len(indices)):
            if mode == "hold2" or (mode == "slerp2_causal" and n == 1):
                coverages[n] = coverages[n - 1]
            else:
                coverages[n] = 1.0 - next(hole_iter)
    elapsed = [c + r for c, r in zip(collect_ms, render_ms)]
    m = metrics_for(imgs, gts, coverages, elapsed)
    m["edge_f1_key"] = edge_key
    m["render_median_ms"] = round(statistics.median(render_ms), 1)
    m.update(agg)
    m["edge_retention_disp"] = round(m["edge_f1"] / BASE_EDGE_DISP, 4)
    m["edge_retention_key"] = round(edge_key / BASE_EDGE_KEY, 4)
    m["delta_ssim_vs_base"] = round(m["ssim_mean"] - BASE_SSIM, 4)
    m["gate_pass"] = bool(m["delta_ssim_vs_base"] >= 0.01
                          and m["edge_retention_disp"] >= 0.8
                          and m["edge_retention_key"] >= 0.8)
    print(name, mode, alpha, json.dumps(m), flush=True)
    return m, imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default=os.path.expanduser("~/carla-work"))
    ap.add_argument("--run", default="geo-night-ped-data/town10_day")
    ap.add_argument("--da3-model",
                    default=os.path.expanduser("~/carla-work/da3-weights/DA3-BASE"))
    ap.add_argument("--model", default="da3")
    ap.add_argument("--lora-file", default="")
    ap.add_argument("--reuse-log", default="",
                    help="격자·납작 결과 로그 재사용, 상위만 재렌더")
    args = ap.parse_args()
    from geo_flicker import label_frame
    from geo_nosem import PointCacheGpu, warmup_splat_kernel
    from geo_video import _load_gt, _load_meta, is_keyframe
    os.makedirs(args.out, exist_ok=True)
    indices = list(range(20, 119, 2))
    gts = [_load_gt(args.data_root, args.run, i) for i in indices]
    metas = [_load_meta(args.data_root, args.run, i) for i in indices]
    print("warmup", warmup_splat_kernel(), flush=True)
    cache = PointCacheGpu(make_depth_src("da3", args))

    def collect(offsets):
        kp, cms = [], []
        for n, index in enumerate(indices):
            if not is_keyframe(n, len(indices)):
                continue
            t0 = time.perf_counter()
            kp.append(cache.collect_gpu(args.data_root, args.run, index,
                                        offsets=offsets))
            cms.append((time.perf_counter() - t0) * 1000)
        return kp, cms

    # 베이스 점구름 누적 0.4초, 3DGS 누적 0초 (1차 승자 조건)
    base_points, base_collect = collect((0, -4, -8))
    gs_points, gs_collect = collect((0,))
    cache.clear()
    try:
        import torch; torch.cuda.empty_cache()
    except Exception:
        pass

    rendered, results, images = {}, {}, {}
    reuse_top = None
    if args.reuse_log:
        import ast, re
        for line in open(args.reuse_log):
            m = re.match(r"^(\S+) slerp2 0\.5 (\{.*\})$", line.strip())
            if m and "|" not in m.group(1):
                results[m.group(1)] = json.loads(m.group(2))
            m = re.match(r"^normals vox (\S+) (\{.*\})$", line.strip())
            if m:
                pass
        cand0 = [n for n in results if n != "base_scale30"
                 and results[n]["edge_retention_disp"] >= 0.8
                 and results[n]["edge_retention_key"] >= 0.8]
        cand0.sort(key=lambda n: -results[n]["ssim_mean"])
        reuse_top = cand0[:6]
        print("REUSE_TOP", reuse_top, "parsed", len(results), flush=True)

    rendered["base_scale30"] = render_keys(base_points, indices, gts, "base")
    results["base_scale30"], images["base_scale30"] = evaluate(
        "base_scale30", rendered["base_scale30"], indices, gts, metas,
        base_collect)

    # 3) 불투명도 x 크기 격자
    for name, kwargs in GRID:
        if reuse_top is not None and name not in reuse_top:
            continue
        try:
            rendered[name] = render_keys(gs_points, indices, gts, "3dgs", kwargs)
            results[name], images[name] = evaluate(
                name, rendered[name], indices, gts, metas, gs_collect)
        except Exception as e:
            print(name, "FAILED", repr(e), flush=True)

    # 2) 법선 정렬 납작 가우시안: 복셀별 법선 1회 추정 후 재사용
    flat_data, normal_stats = {}, {}
    vox_list = (0.05, 0.08) if reuse_top is None else tuple(
        sorted({vox for name, vox, _ in FLAT if name in reuse_top}))
    # 재사용 시에도 법선 통계는 로그값으로 채운다
    if reuse_top is not None:
        normal_stats = {
            "0.05": {"normal_ms_median": 173.3,
                     "bad_normal_frac_mean": 0.0, "points_median": 180434},
            "0.08": {"normal_ms_median": 153.4,
                     "bad_normal_frac_mean": 0.0, "points_median": 152569}}
    for vox in vox_list:
        items, ms_list, bad_list = [], [], []
        for points, colors in gs_points:
            t0 = time.perf_counter()
            pts, cols, _ = voxel_downsample(points, colors, vox)
            normals, bad = estimate_normals(pts)
            ms_list.append((time.perf_counter() - t0) * 1000)
            bad_list.append(bad)
            items.append((pts.astype(np.float32),
                          np.clip(cols, 0, 255).astype(np.uint8), normals))
        flat_data[vox] = items
        normal_stats[str(vox)] = {
            "normal_ms_median": round(statistics.median(ms_list), 1),
            "bad_normal_frac_mean": round(float(np.mean(bad_list)), 4),
            "points_median": int(statistics.median(len(i[0]) for i in items)),
        }
        print("normals vox", vox, normal_stats[str(vox)], flush=True)
    for name, vox, kwargs in FLAT:
        if reuse_top is not None and name not in reuse_top:
            continue
        try:
            rendered[name] = render_keys(flat_data[vox], indices, gts,
                                         "3dgs", kwargs)
            # 법선 추정 시간을 키프레임 시간에 포함
            collect_plus = [c + normal_stats[str(vox)]["normal_ms_median"]
                            for c in gs_collect]
            results[name], images[name] = evaluate(
                name, rendered[name], indices, gts, metas, collect_plus)
            results[name]["normal_ms_median"] = \
                normal_stats[str(vox)]["normal_ms_median"]
        except Exception as e:
            print(name, "FAILED", repr(e), flush=True)

    # 1) 평활 튜닝: 상위 6종 + 베이스에 같은 평활 격자
    cand = [n for n in results if n != "base_scale30"
            and results[n]["edge_retention_disp"] >= 0.8
            and results[n]["edge_retention_key"] >= 0.8]
    cand.sort(key=lambda n: -results[n]["ssim_mean"])
    top = cand[:6]
    print("SMOOTH_TOP", top, flush=True)
    smooth_results, smooth_images = {}, {}
    for name in ["base_scale30"] + top:
        collect_ms = base_collect if name == "base_scale30" else gs_collect
        if name.startswith("flat_"):
            vox = name.split("_vox")[1].split("_")[0]
            collect_ms = [c + normal_stats[vox]["normal_ms_median"]
                          for c in gs_collect]
        for mode in SMOOTH_MODES:
            for alpha in SMOOTH_ALPHAS:
                tag = f"{name}|{mode}|ema{alpha}"
                m, imgs = evaluate(tag, rendered[name], indices, gts, metas,
                                   collect_ms, mode=mode, alpha=alpha)
                smooth_results[tag] = m
                smooth_images[tag] = imgs
        tag = f"{name}|slerp2|gated05"
        m, imgs = evaluate(tag, rendered[name], indices, gts, metas,
                           collect_ms, mode="slerp2", alpha="gated05")
        smooth_results[tag] = m
        smooth_images[tag] = imgs

    # 판정: 게이트 통과 중 최고, 없으면 엣지 유지 최고
    all_res = {**results, **smooth_results}
    gated = [n for n, r in all_res.items()
             if not n.startswith("base_scale30") and r["gate_pass"]]
    edge_ok = [n for n, r in all_res.items()
               if not n.startswith("base_scale30")
               and r["edge_retention_disp"] >= 0.8
               and r["edge_retention_key"] >= 0.8]
    best = max(gated or edge_ok, key=lambda n: all_res[n]["ssim_mean"]) \
        if (gated or edge_ok) else None
    summary = {
        "base_recorded": {"ssim": BASE_SSIM, "edge_disp": BASE_EDGE_DISP,
                          "edge_key": BASE_EDGE_KEY},
        "variants_default_smoothing": results,
        "smoothing": smooth_results,
        "normal_stats": normal_stats,
        "smooth_top": top,
        "best": best,
        "best_result": all_res[best] if best else None,
        "gate_pass_any": bool(gated),
        "collect_median_ms": {
            "base_accum04": round(statistics.median(base_collect), 1),
            "gs_accum0": round(statistics.median(gs_collect), 1)},
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("BEST", best, json.dumps(all_res[best]) if best else None,
          "gate_pass_any", bool(gated), flush=True)

    # 사진·영상: GT|base, GT|best
    mid = len(indices) // 2
    best_imgs = smooth_images.get(best) or images.get(best)
    rows = []
    for tag, imgs in (("base_scale30", images["base_scale30"]),
                      (best, best_imgs)):
        if tag and imgs:
            r = all_res[tag]
            rows.append(label_frame(
                gts[mid], imgs[mid],
                f"DA3 {tag} SSIM {r['ssim_mean']} edge {r['edge_f1']} "
                f"cov {r['coverage_mean']}", smoothing="follow2"))
    if rows:
        Image.fromarray(np.vstack(rows)).save(
            os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    if best and best_imgs:
        seg = os.path.join(args.out, "frames")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(best_imgs, gts)):
            Image.fromarray(label_frame(
                gt, img, f"DA3 {best} frame {indices[n]}",
                smoothing="follow2")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18",
             os.path.join(args.out, "gt_vs_da3_3dgs_follow2_best.mp4")],
            check=True, capture_output=True)


if __name__ == "__main__":
    main()
