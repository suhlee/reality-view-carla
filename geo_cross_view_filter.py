#!/usr/bin/env python3
"""메인 트랙: 교차시점 일관성 필터링 (2026-12-23).

맥락: 본선 어안4 -> 가상 핀홀 펼치기 -> DA3 깊이 -> 점구름 ->
3DGS 가우시안 헤드, 최고 SSIM 0.6041. 로그 152~156 결론:
번짐은 차량 픽셀 점의 깊이 오차로 3D에서 퍼진 것이고, 검출/
특징/분리렌더/마스크 밖 정리/위치보정 진폭은 전부 무이득.
남은 병목은 "깊이가 틀린 점을 가려낼 신호" 부재였다.

가설: 깊이가 틀린 후보 점은 다른 물리 카메라로 투영하면 시차
때문에 그 카메라의 차량 마스크 밖에 찍히거나 색이 어긋난다.
같은 카메라의 펼친 뷰(center/left/right)는 광학 중심이 같아
시차가 없으므로, 교차 확인은 반드시 다른 물리 카메라로 한다.

방식(재학습 없음, 추론 전용): 기존 최고 헤드(0.6041) 렌더에
후보 점(DINO 점 지시 SAM, 로그 153/155/156 동일)만 골라
교차시점 일관성으로 제거/투명화/축소한다.
  base_best        기존 최고 재현
  rule             헤드 없음 규칙 렌더 재현
  xv_strict        다른 카메라 보임 + 전부 마스크 밖 -> 제거
  xv_any_miss      다른 카메라 중 하나라도 마스크 밖 -> 제거
  xv_soft          일관성 비율만큼 투명도 축소
  xv_shrink        strict 불일치 점 크기 0.4배+투명도 0.5배
  xv_color         다른 카메라 색 차이 큼 -> 제거
  xv_strict_color  strict 또는 색 불일치 -> 제거
  oracle_xv        정답 마스크로 교차 확인 (진단 상한)
  random_ctrl      strict와 같은 수의 후보 무작위 제거 (대조군)

진단: 일관성 구간별 후보 정밀도(정답 라벨 기준), 제거되는
점의 정밀도/재현율 손실. 신호 자체가 유효한지 먼저 본다.

게이트: 최고 0.6041 대비 SSIM +0.01, 엣지 유지 80%+,
커버리지 0.85+, 사진 확인.
"""
import argparse, json, math, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
_cu13 = os.path.join(ROOT, "venv-da3/lib/python3.12/site-packages/"
                           "nvidia/cu13")
if "CUDA_HOME" not in os.environ and os.path.isdir(_cu13):
    os.environ["CUDA_HOME"] = _cu13

from da3_depth import CAMERAS
from da3_multiview import VIEWS, unfold_view
from dinov2_lss import dino_features, sample_grid
from geo_flicker import label_frame
from geo_gaussian_ceiling import INDICES, KEYS, evaluate_sequence, \
    render_gt_view
from geo_nosem import warmup_splat_kernel
from geo_sam_pinhole_follow import project_view
from geo_sidecar_rescue import sidecar_diag
from geo_video import _load_gt, _load_meta
from geo_dynamic_components import EVAL_RUN, VEHICLE_TAGS
from geo_dino_prompt_sam import (VIEW_NAMES, VW, VH, SamRunner,
                                 ego_invalid_mask, load_cam,
                                 prompts_multi, select_masks,
                                 train_patch_probe)
from geo_cand_offset_expand import CandHead, collect_items, make_gs
import geo_gaussian_head2 as head2

MAX_ANGLE = 1.15  # rad, 이보다 비스듬하면 그 카메라에서 안 보임 처리
COLOR_THR = 0.25  # 채널 평균 절대 색 차이 (0~1)


def assign_cross(items, probe, sam, dino_model, torch,
                 example_key=None):
    """후보 배정(로그 156 동일) + 카메라별 교차 일관성 계산."""
    dino_ms, sam_ms, cross_ms = [], [], []
    example = None
    for n, item in enumerate(items):
        run, index = item["run"], item["index"]
        pts = item["g"]["means"]
        cols = item["g"]["colors"]  # 0~1
        npts = len(pts)
        best_angle = np.full(npts, 1e9)
        cand = np.zeros(npts, bool)
        oracle = np.zeros(npts, bool)
        # 카메라별: 가장 중심에 가까운 뷰 기준
        cam_angle = np.full((npts, len(CAMERAS)), 1e9)
        cam_vis = np.zeros((npts, len(CAMERAS)), bool)
        cam_in_sam = np.zeros((npts, len(CAMERAS)), bool)
        cam_in_ora = np.zeros((npts, len(CAMERAS)), bool)
        cam_cdiff = np.full((npts, len(CAMERAS)), np.nan, np.float32)
        t_cross0 = time.perf_counter()
        for ci, cam in enumerate(CAMERAS):
            img, sem = load_cam(run, index, cam)
            for vn in VIEW_NAMES:
                yaw, pitch = VIEWS[vn]
                view = unfold_view(img, sem, cam, yaw, pitch)
                vimg, vsem = view["image"], view["sem"]
                t0 = time.perf_counter()
                feat = dino_features(dino_model, [vimg])[0]
                score = probe(feat)
                dino_ms.append((time.perf_counter() - t0) * 1000)
                invalid = ego_invalid_mask(cam, vn)
                patch_invalid = sample_grid(invalid)
                score_prompt = np.where(patch_invalid, -1e9, score)
                ps = prompts_multi(score_prompt, 0.5)[0]
                t0 = time.perf_counter()
                emb, shape = sam.embed(vimg)
                masks, piou = sam.decode(emb, shape, ps)
                union, kept = select_masks(masks, piou, ps)
                # 교차 확인용 마스크: 자차 박스 프롬프트 억제 없이
                # 다시 디코드한다. 억제가 있으면 다른 카메라 뷰에서
                # 차량 마스크 자체가 생기지 않아 후보 91%가 마스크
                # 밖에 찍히는 것을 확인함(정답 마스크로는 19%만 밖).
                ps_raw = prompts_multi(score, 0.5)[0]
                if ps_raw:
                    masks2, piou2 = sam.decode(emb, shape, ps_raw)
                    union_cross, _ = select_masks(masks2, piou2,
                                                  ps_raw)
                    del masks2
                else:
                    union_cross = np.zeros((VH, VW), bool)
                sam_ms.append((time.perf_counter() - t0) * 1000)
                del emb, masks
                torch.cuda.empty_cache()
                union_raw = union_cross
                union = union & ~invalid
                omask_raw = (np.isin(vsem, VEHICLE_TAGS)
                             if vsem is not None
                             else np.zeros((VH, VW), bool))
                omask = omask_raw & ~invalid
                uv, valid, angle = project_view(pts, cam, yaw, pitch)
                pu = np.clip(uv[:, 0].astype(int), 0, VW - 1)
                pv = np.clip(uv[:, 1].astype(int), 0, VH - 1)
                # 교차 가시성은 자차 박스 제외를 적용하지 않는다.
                # 박스(전장x전폭)가 옆 뷰 픽셀 대부분을 막아
                # 다른 카메라 가시성이 0으로 나오는 것을 확인함.
                vis = valid & (angle < MAX_ANGLE)
                # 후보 배정: 전 뷰 중 가장 중심에 가까운 뷰 (기존 방식)
                take = valid & (angle < best_angle)
                cand[take] = union[pv[take], pu[take]]
                oracle[take] = omask[pv[take], pu[take]]
                best_angle[take] = angle[take]
                # 카메라별: 그 카메라 뷰 중 가장 중심에 가까운 뷰
                take_c = vis & (angle < cam_angle[:, ci])
                if take_c.any():
                    sel = np.where(take_c)[0]
                    cam_angle[sel, ci] = angle[sel]
                    cam_vis[sel, ci] = True
                    cam_in_sam[sel, ci] = union_raw[pv[sel], pu[sel]]
                    cam_in_ora[sel, ci] = omask_raw[pv[sel], pu[sel]]
                    sampled = vimg[pv[sel], pu[sel]].astype(
                        np.float32) / 255.0
                    cam_cdiff[sel, ci] = np.abs(
                        sampled - cols[sel]).mean(axis=1)
                if (example_key is not None
                        and (run, index) == example_key
                        and vn == "center"):
                    if example is None:
                        example = {}
                    example[cam] = {"img": vimg, "mask": union,
                                    "oracle": omask}
        cross_ms.append((time.perf_counter() - t_cross0) * 1000)
        # 출처 카메라 = 가장 중심에 가까운(각도 최소) 카메라
        src_cam = np.argmin(cam_angle, axis=1)
        rows = np.arange(npts)
        other_vis = cam_vis.copy()
        other_vis[rows, src_cam] = False
        item["cand"] = cand
        item["oracle"] = oracle
        item["src_cam"] = src_cam
        item["n_other_vis"] = other_vis.sum(axis=1)
        item["n_other_in_sam"] = (other_vis & cam_in_sam).sum(axis=1)
        item["n_other_in_ora"] = (other_vis & cam_in_ora).sum(axis=1)
        cd = np.where(other_vis, cam_cdiff, np.nan)
        with np.errstate(all="ignore"):
            item["cdiff_min_other"] = np.nanmin(cd, axis=1)
            item["cdiff_mean_other"] = np.nanmean(cd, axis=1)
        # 어안 원본 직접 투영 교차 확인 (펼친 뷰보다 넓은 190도)
        fish_vis = np.zeros((npts, len(CAMERAS)), bool)
        fish_in_ora = np.zeros((npts, len(CAMERAS)), bool)
        fish_cdiff = np.full((npts, len(CAMERAS)), np.nan, np.float32)
        for ci, cam in enumerate(CAMERAS):
            img, sem = load_cam(run, index, cam)
            uv, valid, theta = head2.project_fisheye(
                pts, cam, mirror=False)
            vis = valid & (theta < 1.65)
            pu = np.clip(uv[:, 0].astype(int), 0, img.shape[1] - 1)
            pv = np.clip(uv[:, 1].astype(int), 0, img.shape[0] - 1)
            fish_vis[:, ci] = vis
            if sem is not None:
                fish_in_ora[:, ci] = vis & np.isin(
                    sem[pv, pu], VEHICLE_TAGS)
            sampled = img[pv, pu].astype(np.float32) / 255.0
            fish_cdiff[:, ci] = np.abs(sampled - cols).mean(axis=1)
        fish_other = fish_vis.copy()
        fish_other[rows, src_cam] = False
        item["n_other_fish_vis"] = fish_other.sum(axis=1)
        item["n_other_fish_in_ora"] = (fish_other & fish_in_ora).sum(axis=1)
        fcd = np.where(fish_other, fish_cdiff, np.nan)
        with np.errstate(all="ignore"):
            item["cdiff_fish_min_other"] = np.nanmin(fcd, axis=1)
        item["dist"] = np.linalg.norm(pts[:, :2], axis=1)
        if (n + 1) % 10 == 0:
            print("cross", n + 1, "/", len(items),
                  "cand_frac", round(float(cand.mean()), 5),
                  flush=True)
    timing = {
        "dino_per_view_median_ms": round(statistics.median(dino_ms), 1),
        "sam_per_view_median_ms": round(statistics.median(sam_ms), 1),
        "candidate_per_keyframe_ms": round(
            12 * (statistics.median(dino_ms)
                  + statistics.median(sam_ms)), 1),
        "cross_total_per_keyframe_median_ms": round(
            statistics.median(cross_ms), 1),
        "note": "펼친 뷰 12개 DINO+SAM 포함 전체 교차 계산 시간",
    }
    return timing, example


def diagnostics(items):
    """일관성 신호 품질: 구간별 후보 정밀도(정답 라벨 기준)."""
    buckets = {}
    tot = {"cand": 0, "cand_veh": 0, "strict": 0, "strict_veh": 0,
           "any_miss": 0, "any_miss_veh": 0, "color": 0,
           "color_veh": 0, "no_other": 0, "no_other_veh": 0,
           "all_pts": 0, "veh_pts": 0}
    cd_veh, cd_non = [], []
    for item in items:
        veh = np.isin(item["label"], VEHICLE_TAGS)
        cand = item["cand"]
        nov, nin = item["n_other_vis"], item["n_other_in_sam"]
        strict = cand & (nov >= 1) & (nin == 0)
        any_miss = cand & (nov >= 1) & (nin < nov)
        color = cand & (nov >= 1) & \
            (item["cdiff_min_other"] > COLOR_THR)
        no_other = cand & (nov == 0)
        for key, sel in (("cand", cand), ("strict", strict),
                         ("any_miss", any_miss), ("color", color),
                         ("no_other", no_other)):
            tot[key] += int(sel.sum())
            tot[key + "_veh"] += int((sel & veh).sum())
        tot["all_pts"] += len(veh)
        tot["veh_pts"] += int(veh.sum())
        # 구간: 다른 카메라에서 마스크 안에 찍힌 비율
        frac = np.where(nov > 0, nin / np.maximum(nov, 1), -1)
        for name, sel in (
                ("no_other", cand & (nov == 0)),
                ("frac0", cand & (nov >= 1) & (frac == 0)),
                ("frac_partial", cand & (nov >= 1) &
                 (frac > 0) & (frac < 1)),
                ("frac1", cand & (nov >= 1) & (frac == 1))):
            b = buckets.setdefault(name, [0, 0])
            b[0] += int(sel.sum())
            b[1] += int((sel & veh).sum())
        cd = item["cdiff_min_other"]
        ok = cand & (nov >= 1) & np.isfinite(cd)
        cd_veh.append(cd[ok & veh])
        cd_non.append(cd[ok & ~veh])
    out = {"totals": tot, "buckets": {}}
    for name, (cnt, veh_cnt) in buckets.items():
        out["buckets"][name] = {
            "n": cnt,
            "frac_of_cand": round(cnt / max(tot["cand"], 1), 4),
            "precision_label": round(veh_cnt / max(cnt, 1), 4)}
    for key in ("cand", "strict", "any_miss", "color", "no_other"):
        out[key + "_precision"] = round(
            tot[key + "_veh"] / max(tot[key], 1), 4)
        out[key + "_frac_of_cand"] = round(
            tot[key] / max(tot["cand"], 1), 4)
    out["strict_recall_loss_of_veh_cand"] = round(
        tot["strict_veh"] / max(tot["cand_veh"], 1), 4)
    for name, arrs in (("cdiff_veh", cd_veh), ("cdiff_nonveh", cd_non)):
        a = np.concatenate(arrs) if arrs else np.array([])
        out[name] = {
            "n": int(len(a)),
            "median": round(float(np.median(a)), 4) if len(a) else None,
            "mean": round(float(a.mean()), 4) if len(a) else None,
            "frac_over_thr": round(float((a > COLOR_THR).mean()), 4)
            if len(a) else None}
    # 겹침 커버리지: 거리 구간별 다른 카메라 가시 비율
    cov = {}
    src_counts = {}
    fish_tot = [0, 0, 0, 0]  # cand, fish_other, fish_color, fish_color_veh
    for item in items:
        veh = np.isin(item["label"], VEHICLE_TAGS)
        cand = item["cand"]
        for ci, cam in enumerate(CAMERAS):
            src_counts[cam] = src_counts.get(cam, 0) + int(
                (cand & (item["src_cam"] == ci)).sum())
        for lo, hi in ((0, 3), (3, 5), (5, 8), (8, 12), (12, 99)):
            sel = cand & (item["dist"] >= lo) & (item["dist"] < hi)
            b = cov.setdefault(f"{lo}-{hi}m", [0, 0, 0])
            b[0] += int(sel.sum())
            b[1] += int((sel & (item["n_other_vis"] >= 1)).sum())
            b[2] += int((sel & (item["n_other_fish_vis"] >= 1)).sum())
        fish_tot[0] += int(cand.sum())
        fish_tot[1] += int((cand & (item["n_other_fish_vis"] >= 1)).sum())
        fc = cand & (item["n_other_fish_vis"] >= 1) & \
            (item["cdiff_fish_min_other"] > COLOR_THR)
        fish_tot[2] += int(fc.sum())
        fish_tot[3] += int((fc & veh).sum())
    ora_strict = [0, 0, 0]
    for item in items:
        veh = np.isin(item["label"], VEHICLE_TAGS)
        sel = item["cand"] & (item["n_other_vis"] >= 1) & \
            (item["n_other_in_ora"] == 0)
        ora_strict[0] += int(item["cand"].sum())
        ora_strict[1] += int(sel.sum())
        ora_strict[2] += int((sel & veh).sum())
    out["oracle_strict"] = {
        "frac_of_cand": round(ora_strict[1] / max(ora_strict[0], 1), 4),
        "precision_label": round(ora_strict[2] / max(ora_strict[1], 1), 4)}
    out["src_cam_cand_counts"] = src_counts
    out["overlap_by_dist"] = {
        k: {"cand": v[0],
            "other_vis_frac": round(v[1] / max(v[0], 1), 4),
            "fish_other_vis_frac": round(v[2] / max(v[0], 1), 4)}
        for k, v in cov.items()}
    out["fish"] = {
        "other_vis_frac_of_cand": round(fish_tot[1] / max(fish_tot[0], 1), 4),
        "color_frac_of_cand": round(fish_tot[2] / max(fish_tot[0], 1), 4),
        "color_precision_label": round(fish_tot[3] / max(fish_tot[2], 1), 4)}
    return out


def variant_factors(item, name, rng):
    """점별 (투명도 배율, 크기 배율). None이면 무변경."""
    cand = item["cand"]
    nov, nin = item["n_other_vis"], item["n_other_in_sam"]
    nino = item["n_other_in_ora"]
    n = len(cand)
    op_f = np.ones(n, np.float32)
    sc_f = np.ones(n, np.float32)
    if name in ("base_best", "rule"):
        return op_f, sc_f, 0
    if name == "xv_strict":
        sel = cand & (nov >= 1) & (nin == 0)
        op_f[sel] = 0.0
    elif name == "xv_strict2":
        sel = cand & (nov >= 2) & (nin == 0)
        op_f[sel] = 0.0
    elif name == "xv_any_miss":
        sel = cand & (nov >= 1) & (nin < nov)
        op_f[sel] = 0.0
    elif name == "xv_soft":
        sel = cand & (nov >= 1)
        frac = nin[sel] / np.maximum(nov[sel], 1)
        op_f[sel] = (0.10 + 0.90 * frac).astype(np.float32)
    elif name == "xv_shrink":
        sel = cand & (nov >= 1) & (nin == 0)
        op_f[sel] = 0.5
        sc_f[sel] = 0.4
    elif name == "xv_color":
        sel = cand & (nov >= 1) & \
            (item["cdiff_min_other"] > COLOR_THR)
        op_f[sel] = 0.0
    elif name == "xv_strict_color":
        sel = cand & (nov >= 1) & ((nin == 0) |
              (item["cdiff_min_other"] > COLOR_THR))
        op_f[sel] = 0.0
    elif name == "xv_fish_color":
        sel = cand & (item["n_other_fish_vis"] >= 1) & \
            (item["cdiff_fish_min_other"] > COLOR_THR)
        op_f[sel] = 0.0
    elif name == "oracle_fish_xv":
        sel = cand & (item["n_other_fish_vis"] >= 1) & \
            (item["n_other_fish_in_ora"] == 0)
        op_f[sel] = 0.0
    elif name == "oracle_xv":
        sel = cand & (nov >= 1) & (nino == 0)
        op_f[sel] = 0.0
    elif name == "random_ctrl":
        strict_n = int((cand & (nov >= 1) & (nin == 0)).sum())
        cand_idx = np.where(cand)[0]
        if strict_n > 0 and len(cand_idx) > 0:
            pick = rng.choice(cand_idx,
                              size=min(strict_n, len(cand_idx)),
                              replace=False)
            op_f[pick] = 0.0
            sel = np.zeros(n, bool); sel[pick] = True
        else:
            sel = np.zeros(n, bool)
    else:
        raise ValueError(name)
    return op_f, sc_f, int((op_f < 1.0).sum())


VARIANTS = ["rule", "base_best", "xv_strict", "xv_strict2",
            "xv_any_miss", "xv_soft", "xv_shrink", "xv_color",
            "xv_strict_color", "xv_fish_color", "oracle_fish_xv",
            "oracle_xv", "random_ctrl"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit-eval", type=int, default=0)
    ap.add_argument("--best-weights", default=os.path.expanduser(
        "~/carla-work/sidecar-rescue-out/"
        "head_exp2400_amp025_reg003.pt"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    from geo_nosem import PointCacheGpu
    from geo_sdxl_combo import make_depth_src
    print("warmup", warmup_splat_kernel(), flush=True)
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    summary = {"variants": {}, "color_thr": COLOR_THR,
               "max_angle_rad": MAX_ANGLE}

    def save_summary():
        with open(os.path.join(args.out, "summary.json"), "w") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)

    class A:
        da3_model = os.path.expanduser(
            "~/carla-work/da3-weights/DA3-BASE")
        model = "da3"; lora_file = ""
    cache = PointCacheGpu(make_depth_src("da3", A()))
    dino = head2.DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    assert dino.ok, "DINO weights missing"
    dino.fit_pca_from_runs("geo-nosem-data/town15_clear",
                           list(range(0, 501, 25)))
    probe, probe_info = train_patch_probe(dino.model, "pin")
    summary["probe_pin"] = probe_info
    print("probe_pin", probe_info, flush=True)

    eval_keys = KEYS[:args.limit_eval] if args.limit_eval else KEYS
    eval_data = collect_items(cache, dino, EVAL_RUN, eval_keys,
                              is_eval=True)
    cache.clear(); torch.cuda.empty_cache()
    summary["eval_keyframes"] = len(eval_data)
    print("eval", len(eval_data), flush=True)
    save_summary()

    sam = SamRunner(os.path.expanduser(
        "~/carla-work/sam2.1-weights/sam2.1_hiera_small.pt"))
    mid_key = (EVAL_RUN, KEYS[len(KEYS) // 2])
    timing, example = assign_cross(
        eval_data, probe, sam, dino.model, torch,
        example_key=mid_key)
    del sam
    torch.cuda.empty_cache()
    summary["timing"] = timing
    summary["diagnostics"] = diagnostics(eval_data)
    print("timing", json.dumps(timing), flush=True)
    print("diagnostics", json.dumps(summary["diagnostics"]),
          flush=True)
    save_summary()

    if example:
        tiles = []
        for cam in CAMERAS:
            if cam not in example:
                continue
            ex = example[cam]
            tile = ex["img"].copy()
            tile[ex["mask"]] = (0.45 * tile[ex["mask"]]
                                + 0.55 * np.array([255, 40, 40])) \
                .astype(np.uint8)
            tile2 = ex["img"].copy()
            tile2[ex["oracle"]] = (0.45 * tile2[ex["oracle"]]
                                   + 0.55 * np.array([40, 255, 40])) \
                .astype(np.uint8)
            row = []
            for title, t in [("RGB", ex["img"]),
                             ("SAM cand(red)", tile),
                             ("GT vehicle", tile2)]:
                canvas = Image.new("RGB", (VW, VH + 24), (20, 20, 20))
                canvas.paste(Image.fromarray(t), (0, 24))
                ImageDraw.Draw(canvas).text(
                    (6, 6), f"{cam}/center {title}",
                    fill=(255, 255, 0))
                row.append(np.asarray(canvas))
            tiles.append(np.hstack(row))
        Image.fromarray(np.vstack(tiles)).save(
            os.path.join(args.out, "candidate_overlay_sheet.jpg"),
            quality=88)

    # 기존 최고 헤드는 거울상 DINO 입력 (로그 156 재현 방식)
    for it in eval_data:
        it["dino_fixed"] = it["dino_mirror"]
    head = CandHead(torch, 32)
    head.net.load_state_dict(torch.load(args.best_weights))
    spec = {"flag": "none", "amp": (0.25, 0.25), "reg": (0.03, 0.03)}

    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    images = {}

    for name in VARIANTS:
        rng = np.random.default_rng(1234)
        renders, ms, touched = [], [], []
        for item in eval_data:
            t0 = time.perf_counter()
            gs, feat, cand_t = make_gs(item, spec, torch)
            if name != "rule":
                with torch.no_grad():
                    head.apply(gs, feat, cand_t, 0.25, 0.25)
            op_f, sc_f, n_touch = variant_factors(item, name, rng)
            touched.append(n_touch / max(len(op_f), 1))
            if (op_f < 1.0).any() or (sc_f < 1.0).any():
                with torch.no_grad():
                    op = torch.sigmoid(gs.op_logit)
                    op = op * torch.tensor(op_f, device="cuda")
                    op = op.clamp(1e-6, 1 - 1e-6)
                    gs.op_logit.copy_(torch.log(op / (1 - op)))
                    gs.log_scales.add_(torch.log(torch.tensor(
                        np.maximum(sc_f, 1e-6), device="cuda"))[:, None])
            renders.append(render_gt_view(gs, torch))
            ms.append((time.perf_counter() - t0) * 1000)
            del gs, feat, cand_t
            torch.cuda.empty_cache()
        m, imgs = evaluate_sequence(
            name, renders, gts, metas, [121 + x for x in ms])
        m["render_median_ms"] = round(statistics.median(ms), 1)
        m["keyframe_median_ms_with_cross"] = round(
            m["keyframe_median_ms"]
            + timing["cross_total_per_keyframe_median_ms"], 1)
        m["sidecar"] = sidecar_diag(imgs, gts)
        m["touched_frac_mean"] = round(statistics.mean(touched), 6)
        summary["variants"][name] = m
        images[name] = imgs
        print("eval", name, m["ssim_mean"], "edge_key",
              m["edge_f1_key"], "cov", m["coverage_mean"],
              "sidecar", m["sidecar"]["mae"],
              "touched", m["touched_frac_mean"], flush=True)
        save_summary()

    base = summary["variants"]["base_best"]["ssim_mean"]
    for name, m in summary["variants"].items():
        m["delta_vs_base_best"] = round(m["ssim_mean"] - base, 4)
    save_summary()
    print("SUMMARY", json.dumps(
        {k: v["ssim_mean"] for k, v in summary["variants"].items()}),
        flush=True)

    mid = len(INDICES) // 2
    rows = []
    for name in VARIANTS:
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], images[name][mid],
            f"main cross-view {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "compare_frame25.jpg"), quality=88)
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    for name in ("base_best", "xv_strict", "xv_soft", "oracle_xv",
                 "random_ctrl"):
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main cross-view {name} frame "
                         f"{INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18",
             os.path.join(args.out, f"gt_vs_{name}.mp4")],
            check=True, capture_output=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
