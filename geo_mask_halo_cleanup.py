#!/usr/bin/env python3
"""메인 트랙: 마스크 밖 번짐 점 정리 (2026-12-23 Lee 지시).

15조합 이후 큐, 본선 #2(DA3+3DGS 가우시안 헤드 0.6041) 확장선.
직전 실험들(로그 152 동적 부품, 153 DINO 점 지시 SAM, 154 거울상
수정)의 공통 결론: 병목은 검출도 특징도 아니라 점 위치 번짐이고,
옆 검은 SUV 번짐의 본체는 차량 점 자체가 아니라 차량 주변으로
퍼진 점이다. 후보 점을 따로 그리는 분리 렌더는 오라클조차
0.6041로 무이득이었다.

이번 실험은 반대 방향이다. SAM 차량 마스크(pin_multi, 이미지
IoU 0.666로 최고 방식)를 조금 넓힌 띠(halo: 마스크 밖이지만
근접한 영역)에 찍히는 점만 골라 제거/축소/투명화한다.
재학습 없이 그리기 단계만 바꾼다.

비교 축:
- 2D halo 반경 4/8/16/24px (펼친 뷰 640x480, 가장 중심에
  가까운 뷰 기준 배정)
- halo16 union (어느 뷰에서든 halo이고 어느 뷰에서도 마스크
  안이 아닌 점)
- halo16 높이/거리 게이트 (차량 높이대 0.15~2.6m, 30m 이내)
- 3D halo: 차량 후보 점에서 0.3/0.6/1.0m 이내의 비후보 점
- oracle_halo16: 정답 차량 마스크 기준 halo (진단 상한, 실차 불가)
- random_remove: halo16과 같은 비율의 무작위 점 제거 (특이성 대조)
적용: 제거 / 크기x0.6 / 불투명도-0.7 / 크기+불투명도.
최고 정리 변형에는 후보 점 부스트(크기x1.2+불투명도+0.5, 로그
153 최고 0.6042)와의 조합도 추가로 잰다.

게이트: 현재 최고 0.6041 대비 +0.01, 엣지 유지 80% 이상,
커버리지 0.85 이상, 사진 확인. 시맨틱 라벨은 프로브 학습과
진단(halo 점 구성)에만 쓰고 후보 생성에는 쓰지 않는다
(oracle 제외, 진단 전용으로 명시).
"""
import argparse, json, math, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
# gsplat JIT에는 CUDA 툴킷이 필요하다(로그 154 1차 실행 실패 재발 방지).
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
import geo_gaussian_head2 as head2
from geo_nosem import warmup_splat_kernel
from geo_sam_pinhole_follow import project_view
from geo_sidecar_rescue import sidecar_diag
from geo_video import _load_gt, _load_meta
from geo_dynamic_components import EVAL_RUN, VEHICLE_TAGS, subset_item
from geo_dino_prompt_sam import (VIEW_NAMES, VW, VH, SamRunner,
                                 collect_eval, ego_invalid_mask,
                                 load_cam, prompts_multi, select_masks,
                                 train_patch_probe)

RADII = (4, 8, 16, 24)
SETS = ([f"halo{r}" for r in RADII]
        + ["halo16_union", "halo16_gated",
           "halo3d03", "halo3d06", "halo3d10",
           "oracle_halo16", "cand"])


def dilate(mask, radius):
    import cv2
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def assign_halo(item, views_data):
    """views_data: {(cam, view): (mask, oracle_mask)}.

    가장 중심에 가까운 뷰에서 점 상태를 정한다(로그 153 배정과
    같은 규칙). union은 어느 뷰에서든 halo이고 어느 뷰에서도
    마스크 안이 아닌 점."""
    pts = item["g"]["means"]
    n = len(pts)
    best_angle = np.full(n, 1e9)
    state = {name: np.zeros(n, bool) for name in SETS}
    union_halo = np.zeros(n, bool)
    union_mask = np.zeros(n, bool)
    for (cam, vn), (mask, omask) in views_data.items():
        yaw, pitch = VIEWS[vn]
        uv, valid, angle = project_view(pts, cam, yaw, pitch)
        pu = np.clip(uv[:, 0].astype(int), 0, VW - 1)
        pv = np.clip(uv[:, 1].astype(int), 0, VH - 1)
        inside = mask[pv, pu]
        halos = {r: dilate(mask, r)[pv, pu] & ~inside for r in RADII}
        o_inside = omask[pv, pu]
        o_halo = dilate(omask, 16)[pv, pu] & ~o_inside
        take = valid & (angle < best_angle)
        state["cand"][take] = inside[take]
        for r in RADII:
            state[f"halo{r}"][take] = halos[r][take]
        state["oracle_halo16"][take] = o_halo[take]
        best_angle[take] = angle[take]
        union_halo |= valid & halos[16]
        union_mask |= valid & inside
    state["halo16_union"] = union_halo & ~union_mask
    dist = np.linalg.norm(pts[:, :2], axis=1)
    state["halo16_gated"] = (state["halo16"] & (pts[:, 2] >= 0.15)
                             & (pts[:, 2] <= 2.6) & (dist <= 30.0))
    # 3D halo: 후보 점 근접 비후보 점
    cand_pts = pts[state["cand"]]
    if len(cand_pts):
        from scipy.spatial import cKDTree
        tree = cKDTree(cand_pts)
        dmin, _ = tree.query(pts, workers=-1)
        for name, radius in (("halo3d03", 0.3), ("halo3d06", 0.6),
                             ("halo3d10", 1.0)):
            state[name] = (~state["cand"]) & (dmin <= radius)
    item["cand"] = state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--head-weights", default=os.path.expanduser(
        "~/carla-work/sidecar-rescue-out/"
        "head_exp2400_amp025_reg003.pt"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    from geo_nosem import PointCacheGpu
    from geo_sdxl_combo import make_depth_src
    print("warmup", warmup_splat_kernel(), flush=True)
    print("gpu", torch.cuda.get_device_name(0), flush=True)

    class A:
        da3_model = os.path.expanduser(
            "~/carla-work/da3-weights/DA3-BASE")
        model = "da3"; lora_file = ""
    cache = PointCacheGpu(make_depth_src("da3", A()))
    dino = head2.DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    dino.fit_pca_from_runs("geo-nosem-data/town15_clear",
                           list(range(0, 501, 25)))
    items = collect_eval(cache, dino)
    cache.clear()
    torch.cuda.empty_cache()

    summary = {"variants": {}, "set_stats": {}}

    def save_summary():
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    probe_pin, info_pin = train_patch_probe(dino.model, "pin")
    summary["probe_pin"] = info_pin
    print("probe_pin", info_pin, flush=True)
    save_summary()

    sam = SamRunner(os.path.expanduser(
        "~/carla-work/sam2.1-weights/sam2.1_hiera_small.pt"))
    dino_ms, sam_ms = [], []
    example = None
    mid_key = KEYS[len(KEYS) // 2]

    for item in items:
        index = item["index"]
        views_data = {}
        for cam in CAMERAS:
            img, sem = load_cam(EVAL_RUN, index, cam)
            for vn in VIEW_NAMES:
                yaw, pitch = VIEWS[vn]
                view = unfold_view(img, sem, cam, yaw, pitch)
                vimg, vsem = view["image"], view["sem"]
                t0 = time.perf_counter()
                feat = dino_features(dino.model, [vimg])[0]
                score = probe_pin(feat)
                dino_ms.append((time.perf_counter() - t0) * 1000)
                invalid = ego_invalid_mask(cam, vn)
                patch_invalid = sample_grid(invalid)
                score_prompt = np.where(patch_invalid, -1e9, score)
                ps = prompts_multi(score_prompt, 0.5)[0]
                t0 = time.perf_counter()
                emb, shape = sam.embed(vimg)
                masks, piou = sam.decode(emb, shape, ps)
                union, kept = select_masks(masks, piou, ps)
                sam_ms.append((time.perf_counter() - t0) * 1000)
                del emb, masks
                torch.cuda.empty_cache()
                union = union & ~invalid
                omask = (np.isin(vsem, VEHICLE_TAGS) & ~invalid
                         if vsem is not None
                         else np.zeros((VH, VW), bool))
                views_data[(cam, vn)] = (union, omask)
                if index == mid_key and vn == "center":
                    if example is None:
                        example = {}
                    example[cam] = {"img": vimg, "mask": union,
                                    "halo16": dilate(union, 16)
                                    & ~union,
                                    "oracle": omask}
                print("sam-pin", index, cam, vn, "prompts", len(ps),
                      "kept", len(kept), flush=True)
        assign_halo(item, views_data)
        print("set frac", index,
              {k: round(float(v.mean()), 4)
               for k, v in item["cand"].items()}, flush=True)
    del sam
    torch.cuda.empty_cache()

    # 집합 통계: 비율 + 점 라벨 구성(진단 전용)
    for name in SETS:
        fracs, veh_fracs, heights = [], [], []
        for item in items:
            sel = item["cand"][name]
            fracs.append(float(sel.mean()))
            if sel.any():
                veh_fracs.append(float(np.isin(
                    item["label"][sel], VEHICLE_TAGS).mean()))
                heights.append(float(np.median(
                    item["g"]["means"][sel, 2])))
        summary["set_stats"][name] = {
            "frac_mean": round(statistics.mean(fracs), 5),
            "vehicle_label_frac": round(statistics.mean(veh_fracs), 4)
            if veh_fracs else None,
            "median_height_m": round(statistics.mean(heights), 3)
            if heights else None,
        }
    summary["timing_ms"] = {
        "dino_per_view_median": round(statistics.median(dino_ms), 1),
        "sam_per_view_median_pin_multi": round(
            statistics.median(sam_ms), 1),
        "note": "SAM은 임베딩 1회+pin_multi 디코드 1회/뷰, 12뷰",
    }
    print("set_stats", json.dumps(summary["set_stats"]), flush=True)
    print("timing", summary["timing_ms"], flush=True)
    save_summary()

    if example:
        tiles = []
        for cam in CAMERAS:
            ex = example[cam]
            panels = [("RGB", ex["img"])]
            tile = ex["img"].copy()
            tile[ex["halo16"]] = (0.4 * tile[ex["halo16"]]
                                  + 0.6 * np.array([255, 200, 0])) \
                .astype(np.uint8)
            tile[ex["mask"]] = (0.45 * tile[ex["mask"]]
                                + 0.55 * np.array([255, 40, 40])) \
                .astype(np.uint8)
            panels.append(("SAM mask(red)+halo16(yellow)", tile))
            tile2 = ex["img"].copy()
            tile2[ex["oracle"]] = (0.45 * tile2[ex["oracle"]]
                                   + 0.55 * np.array([40, 255, 40])) \
                .astype(np.uint8)
            panels.append(("GT vehicle", tile2))
            row = []
            for title, t in panels:
                canvas = Image.new("RGB", (VW, VH + 24), (20, 20, 20))
                canvas.paste(Image.fromarray(t), (0, 24))
                ImageDraw.Draw(canvas).text(
                    (6, 6), f"{cam}/center {title}",
                    fill=(255, 255, 0))
                row.append(np.asarray(canvas))
            tiles.append(np.hstack(row))
        Image.fromarray(np.vstack(tiles)).save(
            os.path.join(args.out, "halo_overlay_sheet.jpg"),
            quality=88)

    # ---------------------------------------------------------------- 렌더
    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    head = head2.Head2(torch, head2.FEAT_DIMS["offset"], offset=True,
                       offset_amp=0.25)
    head.net.load_state_dict(torch.load(args.head_weights))
    images = {}

    def render_variant(name, set_name=None, scale=1.0, op=0.0,
                       remove=False, boost_cand=False,
                       random_frac=None):
        renders, ms = [], []
        rng = np.random.default_rng(7)
        for item in items:
            t0 = time.perf_counter()
            it = item
            sel = None
            cand = item["cand"]["cand"] if boost_cand else None
            if set_name is not None:
                sel = item["cand"][set_name]
            elif random_frac is not None:
                sel = rng.random(len(item["g"]["means"])) < random_frac
            if remove and sel is not None:
                keep = ~sel
                it = subset_item(item, keep)
                if cand is not None:
                    cand = cand[keep]
                sel = None
            gs, feat = head2.make_gs(it, "offset", dino, torch)
            with torch.no_grad():
                head.apply(gs, feat)
                if sel is not None and sel.any():
                    s = torch.tensor(sel, device="cuda")
                    if scale != 1.0:
                        gs.log_scales[s] += math.log(scale)
                    if op != 0.0:
                        gs.op_logit[s] += op
                if cand is not None and cand.any():
                    c = torch.tensor(cand, device="cuda")
                    gs.log_scales[c] += math.log(1.2)
                    gs.op_logit[c] += 0.5
            renders.append(render_gt_view(gs, torch))
            torch.cuda.synchronize()
            ms.append((time.perf_counter() - t0) * 1000)
            del gs, feat
            torch.cuda.empty_cache()
        m, imgs = evaluate_sequence(name, renders, gts, metas,
                                    [121 + x for x in ms])
        m["sidecar_diag"] = sidecar_diag(imgs, gts)
        m["render_median_ms"] = round(statistics.median(ms), 1)
        summary["variants"][name] = m
        images[name] = imgs
        print("record", name, m["ssim_mean"], m["edge_f1_key"],
              m["coverage_mean"], m["sidecar_diag"], flush=True)
        save_summary()
        return m

    render_variant("head_best")
    render_variant("cand_boost", boost_cand=True)
    halo_sets = [f"halo{r}" for r in RADII] + [
        "halo16_union", "halo16_gated",
        "halo3d03", "halo3d06", "halo3d10", "oracle_halo16"]
    for set_name in halo_sets:
        render_variant(f"{set_name}_remove", set_name=set_name,
                       remove=True)
    for set_name in ["halo8", "halo16", "halo16_gated", "halo3d06",
                     "oracle_halo16"]:
        render_variant(f"{set_name}_scale06", set_name=set_name,
                       scale=0.6)
        render_variant(f"{set_name}_opm07", set_name=set_name,
                       op=-0.7)
        render_variant(f"{set_name}_scale06_opm07",
                       set_name=set_name, scale=0.6, op=-0.7)
    halo16_frac = summary["set_stats"]["halo16"]["frac_mean"]
    render_variant("random_remove", random_frac=halo16_frac)
    # 최고 정리 변형(oracle/random 제외) + 후보 부스트 조합
    cleanup = [k for k in summary["variants"]
               if k not in ("head_best", "cand_boost",
                            "random_remove")
               and not k.startswith("oracle")]
    best_cleanup = max(cleanup, key=lambda k:
                       summary["variants"][k]["ssim_mean"])
    summary["best_cleanup"] = best_cleanup
    set_name = best_cleanup.rsplit("_", 1)[0] \
        if best_cleanup.endswith("_remove") else None
    if best_cleanup.endswith("_remove"):
        render_variant(f"{best_cleanup}_plus_boost",
                       set_name=set_name, remove=True,
                       boost_cand=True)
    elif best_cleanup.endswith("_scale06_opm07"):
        render_variant(f"{best_cleanup}_plus_boost",
                       set_name=best_cleanup[:-len("_scale06_opm07")],
                       scale=0.6, op=-0.7, boost_cand=True)
    elif best_cleanup.endswith("_scale06"):
        render_variant(f"{best_cleanup}_plus_boost",
                       set_name=best_cleanup[:-len("_scale06")],
                       scale=0.6, boost_cand=True)
    elif best_cleanup.endswith("_opm07"):
        render_variant(f"{best_cleanup}_plus_boost",
                       set_name=best_cleanup[:-len("_opm07")],
                       op=-0.7, boost_cand=True)
    save_summary()
    print("SUMMARY", json.dumps(
        {k: v["ssim_mean"] for k, v in summary["variants"].items()}),
        flush=True)

    mid = len(INDICES) // 2
    best = max((k for k in images if not k.startswith("oracle")),
               key=lambda k: summary["variants"][k]["ssim_mean"])
    picks = ["head_best", best_cleanup, best, "oracle_halo16_remove",
             "random_remove", "cand_boost"]
    picks = list(dict.fromkeys(p for p in picks if p in images))
    rows = []
    for name in picks:
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], images[name][mid],
            f"main mask-halo {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "compare_frame25.jpg"), quality=88)
    # 전체 변형 시트 (작게)
    rows = []
    for name, imgs in images.items():
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], imgs[mid],
            f"main mask-halo {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    sheet = Image.fromarray(np.vstack(rows))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"),
               quality=85)
    for name in picks:
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main mask-halo {name} frame {INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18",
             os.path.join(args.out, f"gt_vs_{name}.mp4")],
            check=True, capture_output=True)
    print("DONE best", best, "best_cleanup", best_cleanup,
          flush=True)


if __name__ == "__main__":
    main()
