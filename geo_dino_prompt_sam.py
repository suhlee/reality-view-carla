#!/usr/bin/env python3
"""메인 트랙: DINO 점 지시 SAM (2026-12-23 Lee 지시).

직전 큐 5번(기하규칙+SAM 격자 지시)은 격자 영역 합집합이 화면
22~45%를 덮어 부적합했다. SAM의 본래 사용법은 "이 물체"를 점으로
찍어 주는 것이다. 이번 실험은 DINO 차량 점수가 높은 지점을 SAM
점 지시로 준다.

입력 분포 맞춤: DINO와 SAM 모두 가상 핀홀 펼친 뷰(어안4 x
center/left/right yaw3 = 12뷰, 640x480)에서 쓴다. DINO 차량
프로브도 펼친 뷰 패치 특징으로 학습 구간에서 새로 학습한다
(기존 헤드 입력용 어안 DINO 특징은 본선 그대로 유지, 건드리지
않음). 어안 직접 입력은 비교군으로만 포함한다.

점 지시 선정 방식 비교:
- pin_comp: 점수>0.5 연결요소 내부 대표점 1개씩
- pin_comp07: 임계 0.7 연결요소 대표점
- pin_peak: 점수 상위 봉우리(NMS 반경 2패치, 뷰당 최대 8개)
- pin_multi: 연결요소마다 상위 3점을 한 프롬프트로 (다중 점 지시)
- pin_comp_raw: 마스크 선별(예측 IoU/면적/중복) 없이 전부 합집합
- pin_comp_hgate: pin_comp 후보에 높이/거리 기하 게이트 추가
- fish_comp: 어안 직접 DINO+SAM 연결요소 지시 (분포 불일치 비교)
- dino_pin_only: SAM 없이 펼친 뷰 DINO 점수>0.5 점만 (SAM 증분 대조)
- oracle_sam: 정답 차량 연결요소 중심 지시 (진단 상한, 실차 불가)

적용 방식: 후보 점만 크기/불투명도/위치 보정 배율을 따로 바꿔
분리 렌더(직전 큐와 같은 격자) + 후보 제거 대조군. 최고 후보는
크기/불투명도/오프셋 단독 레버도 분리해 잰다.

게이트: 현재 최고 0.6041 대비 +0.01, 엣지 유지 80% 이상,
커버리지 0.85 이상, 사진 확인. 시맨틱 라벨은 프로브 학습과
진단(마스크 품질)에만 쓰고 평가 후보 생성에는 쓰지 않는다
(oracle 제외, 진단 전용으로 명시).
"""
import argparse, json, math, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)

from da3_depth import CAMERAS, RIG
from da3_multiview import VIEWS, unfold_view
from dinov2_lss import GRID_H, GRID_W, dino_features, sample_grid
from geo_3dgs_render import build_gaussians
from geo_ego_separated import filter_ego_points
from geo_flicker import label_frame
from geo_gaussian_ceiling import INDICES, KEYS, evaluate_sequence, \
    render_gt_view
from geo_gaussian_head import features as base_features
import geo_gaussian_head2 as head2
from geo_nosem import warmup_splat_kernel
from geo_sam_pinhole_follow import project_view
from geo_sidecar_rescue import sidecar_diag
from geo_video import _load_gt, _load_meta
from geo_dynamic_components import (EVAL_RUN, RENDER_GRID, VEHICLE_TAGS,
                                    agg_quality, label_points,
                                    mask_quality, subset_item)

VIEW_NAMES = ("center", "left", "right")
VW, VH = 640, 480
TRAIN_RUNS = [("geo-nosem-data/town15_clear", list(range(40, 461, 20))),
              ("geo-nosem-data/town12_clear", list(range(10, 71, 6)))]
CANDIDATES = ["pin_comp", "pin_comp_raw", "pin_comp07", "pin_peak",
              "pin_multi", "pin_comp_hgate", "fish_comp",
              "dino_pin_only", "oracle_sam",
              # 어느 뷰에서든 마스크 안이면 후보 (투영 일관성 대조)
              "pin_comp_union", "pin_peak_union", "pin_multi_union",
              "oracle_union"]


def load_cam(run, index, cam):
    path = os.path.join(ROOT, run, f"frame_{index:06d}", f"{cam}.png")
    img = np.asarray(Image.open(path).convert("RGB"))
    spath = os.path.join(ROOT, run, f"frame_{index:06d}",
                         f"{cam}_semantic.png")
    sem = None
    if os.path.exists(spath):
        sem = np.asarray(Image.open(spath))
        sem = sem[:, :, 0] if sem.ndim == 3 else sem
        if sem.shape != img.shape[:2]:
            sem = np.asarray(Image.fromarray(sem).resize(
                (img.shape[1], img.shape[0]), Image.NEAREST))
    return img, sem


# ---------------------------------------------------------------- 프로브
def train_patch_probe(dino_model, mode):
    """펼친 뷰(pin) 또는 어안(fish) 패치 특징 -> 차량 점수 ridge.

    학습 구간 시맨틱만 쓴다. 차량 패치 전부 + 비차량 표본."""
    xs, ys = [], []
    rng = np.random.default_rng(0)
    n_views = 0
    for run, indices in TRAIN_RUNS:
        for index in indices:
            if not os.path.isdir(os.path.join(
                    ROOT, run, f"frame_{index:06d}")):
                continue
            for cam in CAMERAS:
                img, sem = load_cam(run, index, cam)
                if sem is None:
                    continue
                if mode == "pin":
                    views = []
                    for vn in VIEW_NAMES:
                        yaw, pitch = VIEWS[vn]
                        v = unfold_view(img, sem, cam, yaw, pitch)
                        views.append((v["image"], v["sem"]))
                else:
                    views = [(img, sem)]
                for vimg, vsem in views:
                    feat = dino_features(dino_model, [vimg])[0]
                    patch_sem = sample_grid(vsem)
                    veh = np.isin(patch_sem, VEHICLE_TAGS).ravel()
                    flat = feat.reshape(-1, feat.shape[2])
                    idx_v = np.where(veh)[0]
                    idx_o = np.where(~veh)[0]
                    keep_o = min(len(idx_o),
                                 max(3 * len(idx_v), 200))
                    if len(idx_o) > keep_o:
                        idx_o = rng.choice(idx_o, keep_o, replace=False)
                    idx = np.concatenate([idx_v, idx_o])
                    xs.append(flat[idx])
                    ys.append(veh[idx].astype(np.float32))
                    n_views += 1
            print("probe", mode, run, index, "views", n_views,
                  flush=True)
    x = np.concatenate(xs).astype(np.float64)
    y = np.concatenate(ys).astype(np.float64)
    mean, std = x.mean(0), x.std(0) + 1e-6
    xz = (x - mean) / std
    lam = 10.0
    w = np.linalg.solve(xz.T @ xz + lam * np.eye(x.shape[1]),
                        xz.T @ (y - y.mean()))
    bias = float(y.mean())
    pred = xz @ w + bias
    p, gt = pred > 0.5, y > 0.5
    info = {"mode": mode, "views": n_views, "samples": int(len(x)),
            "vehicle_frac": round(float(y.mean()), 4),
            "train_iou@0.5": round(float(
                (p & gt).sum() / max((p | gt).sum(), 1)), 4),
            "train_precision@0.5": round(float(
                (p & gt).sum() / max(p.sum(), 1)), 4),
            "train_recall@0.5": round(float(
                (p & gt).sum() / max(gt.sum(), 1)), 4)}

    def probe(feat_map):
        f = feat_map.reshape(-1, feat_map.shape[2]).astype(np.float64)
        s = ((f - mean) / std) @ w + bias
        return s.reshape(feat_map.shape[:2]).astype(np.float32)

    return probe, info


# ---------------------------------------------------------------- 프롬프트
def patch_to_px(px, py, w=VW, h=VH):
    return ((px + 0.5) * w / GRID_W, (py + 0.5) * h / GRID_H)


def components_from_score(score, thr, min_area=2, max_comp=12):
    """점수 임계 연결요소 목록 [(최고점수, 패치좌표 배열)]."""
    import cv2
    mask = (score > thr).astype(np.uint8)
    n, lab = cv2.connectedComponents(mask, connectivity=8)
    comps = []
    for c in range(1, n):
        ys, xs = np.where(lab == c)
        if len(xs) < min_area:
            continue
        comps.append((float(score[ys, xs].max()),
                      np.stack([xs, ys], axis=1)))
    comps.sort(key=lambda t: -t[0])
    return comps[:max_comp]


def interior_point(comp_mask):
    """연결요소 내부 대표점(거리 변환 최대점) 패치 좌표."""
    import cv2
    dist = cv2.distanceTransform(comp_mask.astype(np.uint8),
                                 cv2.DIST_L2, 5)
    y, x = np.unravel_index(np.argmax(dist), dist.shape)
    return int(x), int(y)


def prompts_comp(score, thr, w=VW, h=VH):
    prompts, meta = [], []
    for top, pts in components_from_score(score, thr):
        m = np.zeros(score.shape, bool)
        m[pts[:, 1], pts[:, 0]] = True
        px, py = interior_point(m)
        prompts.append([patch_to_px(px, py, w, h)])
        meta.append(top)
    return prompts, meta


def prompts_multi(score, thr, w=VW, h=VH):
    prompts, meta = [], []
    for top, pts in components_from_score(score, thr):
        order = np.argsort(-score[pts[:, 1], pts[:, 0]])
        chosen = []
        for o in order:
            p = pts[o]
            if all(max(abs(int(p[0]) - int(q[0])),
                       abs(int(p[1]) - int(q[1]))) >= 2
                   for q in chosen):
                chosen.append(p)
            if len(chosen) >= 3:
                break
        while len(chosen) < 3:
            chosen.append(chosen[0])
        prompts.append([patch_to_px(int(p[0]), int(p[1]), w, h)
                        for p in chosen])
        meta.append(top)
    return prompts, meta


def prompts_peak(score, thr=0.5, max_peak=8, radius=2, w=VW, h=VH):
    work = score.copy()
    prompts, meta = [], []
    for _ in range(max_peak):
        y, x = np.unravel_index(np.argmax(work), work.shape)
        if work[y, x] <= thr:
            break
        prompts.append([patch_to_px(int(x), int(y), w, h)])
        meta.append(float(work[y, x]))
        y0, y1 = max(0, y - radius), min(work.shape[0], y + radius + 1)
        x0, x1 = max(0, x - radius), min(work.shape[1], x + radius + 1)
        work[y0:y1, x0:x1] = -1e9
    return prompts, meta


def prompts_oracle(sem_view, min_area=100, max_comp=12):
    import cv2
    gt = np.isin(sem_view, VEHICLE_TAGS)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(
        gt.astype(np.uint8), connectivity=8)
    order = sorted(range(1, n),
                   key=lambda c: -stats[c, cv2.CC_STAT_AREA])
    prompts = []
    for c in order[:max_comp]:
        if stats[c, cv2.CC_STAT_AREA] < min_area:
            continue
        px, py = interior_point(lab == c)
        prompts.append([(float(px), float(py))])
    return prompts


# ---------------------------------------------------------------- SAM
class SamRunner:
    """이미지 임베딩을 뷰당 1번만 계산해 프롬프트 방식끼리 공유."""

    def __init__(self, checkpoint):
        sys.path.insert(0, os.path.expanduser(
            "~/carla-work/venv-sam2/lib/python3.12/site-packages"))
        from sam2_busy13 import load_sam2
        self.model, self.info = load_sam2(checkpoint)
        print("sam loaded", self.info, flush=True)

    def embed(self, image_rgb):
        import torch
        h, w = image_rgb.shape[:2]
        img = Image.fromarray(image_rgb).resize((1024, 1024),
                                                Image.BILINEAR)
        arr = np.asarray(img).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        pixel = torch.from_numpy(
            ((arr - mean) / std).transpose(2, 0, 1))[None].to("cuda")
        with torch.no_grad():
            emb = self.model.get_image_embeddings(pixel)
        return emb, (h, w)

    def decode(self, emb, shape, prompt_sets):
        """prompt_sets: [[(x,y),...], ...] -> masks, pred_iou."""
        import torch
        import torch.nn.functional as F
        h, w = shape
        if not prompt_sets:
            return (np.zeros((0, h, w), bool), np.zeros(0))
        n_pts = max(len(p) for p in prompt_sets)
        pts = np.zeros((len(prompt_sets), n_pts, 2), np.float32)
        for i, p in enumerate(prompt_sets):
            for j in range(n_pts):
                pts[i, j] = p[min(j, len(p) - 1)]
        pts = pts * np.array([1024.0 / w, 1024.0 / h], np.float32)
        input_points = torch.from_numpy(pts[None]).to("cuda")
        input_labels = torch.ones(
            (1, len(prompt_sets), n_pts), dtype=torch.long,
            device="cuda")
        with torch.no_grad():
            out = self.model(image_embeddings=emb,
                             input_points=input_points,
                             input_labels=input_labels,
                             multimask_output=True)
        logits = out.pred_masks
        if logits.ndim == 5:
            logits = logits[0]
        scores = out.iou_scores
        if scores.ndim == 3:
            scores = scores[0]
        best = torch.argmax(scores, dim=1)
        chosen = logits[torch.arange(len(prompt_sets), device="cuda"),
                        best]
        chosen = F.interpolate(chosen[:, None].float(), size=(h, w),
                               mode="bilinear",
                               align_corners=False)[:, 0]
        return ((chosen > 0).cpu().numpy(),
                scores[torch.arange(len(prompt_sets), device="cuda"),
                       best].cpu().numpy())


def select_masks(masks, pred_iou, prompt_sets, min_iou=0.70,
                 max_area_frac=0.35):
    """선별 합집합: 예측 IoU, 면적, 프롬프트 포함, 중복(IoU>0.9) 제거."""
    if len(masks) == 0:
        return np.zeros(masks.shape[1:], bool), []
    order = np.argsort(-pred_iou)
    kept = []
    for idx in order:
        area = float(masks[idx].mean())
        if pred_iou[idx] < min_iou or not (0.0003 <= area
                                           <= max_area_frac):
            continue
        px, py = prompt_sets[idx][0]
        h, w = masks.shape[1:]
        if not masks[idx, min(int(py), h - 1), min(int(px), w - 1)]:
            continue
        dup = False
        for k in kept:
            inter = (masks[idx] & masks[k]).sum()
            union = (masks[idx] | masks[k]).sum()
            if inter / max(union, 1) > 0.9:
                dup = True
                break
        if not dup:
            kept.append(int(idx))
    if kept:
        return np.any(masks[kept], axis=0), kept
    return np.zeros(masks.shape[1:], bool), kept


_ego_invalid_cache = {}


def ego_invalid_mask(cam, view_name):
    """광선이 자차 차체 상자를 지나는 픽셀(진단에서 제외)."""
    key = (cam, view_name)
    if key in _ego_invalid_cache:
        return _ego_invalid_cache[key]
    yaw, pitch = VIEWS[view_name]
    dummy = np.zeros((720, 1280, 3), np.uint8)
    view = unfold_view(dummy, None, cam, yaw, pitch)
    dirs = view["dirs"]                       # (480,640,3)
    pos = np.array(RIG[cam]["pos"], np.float64)
    invalid = np.zeros(dirs.shape[:2], bool)
    for t in np.linspace(0.3, 4.0, 38):
        p = pos[None, None, :] + dirs * t
        invalid |= ((np.abs(p[..., 0]) < 2.6)
                    & (np.abs(p[..., 1]) < 1.2)
                    & (p[..., 2] > -0.2) & (p[..., 2] < 1.6))
    _ego_invalid_cache[key] = invalid
    return invalid


def img_counts(acc, pred, gt, valid):
    acc[0] += int((pred & gt & valid).sum())
    acc[1] += int((pred & ~gt & valid).sum())
    acc[2] += int((~pred & gt & valid).sum())


def counts_metric(c):
    tp, fp, fn = c
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": round(tp / max(tp + fp, 1), 4),
            "recall": round(tp / max(tp + fn, 1), 4),
            "iou": round(tp / max(tp + fp + fn, 1), 4)}


# ---------------------------------------------------------------- 수집
def collect_eval(cache, dino):
    items = []
    for index in KEYS:
        pts_t, cols_t = filter_ego_points(
            *cache.collect_gpu(ROOT, EVAL_RUN, index, offsets=(0,)))
        pts = pts_t.detach().cpu().numpy().astype(np.float32)
        cols = np.clip(cols_t.detach().cpu().numpy(), 0, 255) \
            .astype(np.uint8)
        g = build_gaussians(pts, cols, scale_mode="iso_dist",
                            opacity=0.15, dist_coef=0.009,
                            max_gaussians=1500000)
        assert len(g["means"]) == len(pts)
        raw = dino.point_features_raw(EVAL_RUN, index, pts)
        items.append({
            "index": index, "g": g,
            "base": base_features(g["means"], g["colors"] * 255,
                                  g["scales"]),
            "geom": head2.geom_features(g["means"]),
            "dino_raw": dino.transform(raw),
            "label": label_points(EVAL_RUN, index, pts),
            "cand": {name: np.zeros(len(pts), bool)
                     for name in CANDIDATES},
        })
        print("collected", index, "pts", len(pts), flush=True)
    return items


def assign_points(item, unions_by_view):
    """뷰별 합집합 마스크를 점 후보로: 가장 중심에 가까운 뷰 사용.

    unions_by_view: {(cam, view): {cand_name: mask}}"""
    pts = item["g"]["means"]
    best_angle = {name: np.full(len(pts), 1e9) for name in CANDIDATES}
    for (cam, vn), unions in unions_by_view.items():
        yaw, pitch = VIEWS[vn]
        uv, valid, angle = project_view(pts, cam, yaw, pitch)
        pu = np.clip(uv[:, 0].astype(int), 0, VW - 1)
        pv = np.clip(uv[:, 1].astype(int), 0, VH - 1)
        for name, mask in unions.items():
            inside = mask[pv, pu]
            take = valid & (angle < best_angle[name])
            item["cand"][name][take] = inside[take]
            best_angle[name][take] = angle[take]
            uname = {"oracle_sam": "oracle_union"}.get(
                name, name + "_union")
            if uname in item["cand"]:
                item["cand"][uname] |= valid & inside


def assign_fish_points(item, unions_by_cam):
    pts = item["g"]["means"]
    best_theta = np.full(len(pts), 1e9)
    for cam, mask in unions_by_cam.items():
        uv, valid, theta = head2.project_fisheye(
            pts, cam, width=640, height=360)
        pu = np.clip(uv[:, 0].astype(int), 0, 639)
        pv = np.clip(uv[:, 1].astype(int), 0, 359)
        take = valid & (theta < best_theta)
        item["cand"]["fish_comp"][take] = mask[pv[take], pu[take]]
        best_theta[take] = theta[take]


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

    summary = {"variants": {}, "quality_point": {},
               "quality_image": {}, "prompt_stats": {}}

    def save_summary():
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    probe_pin, info_pin = train_patch_probe(dino.model, "pin")
    probe_fish, info_fish = train_patch_probe(dino.model, "fish")
    summary["probe_pin"] = info_pin
    summary["probe_fish"] = info_fish
    print("probe_pin", info_pin, flush=True)
    print("probe_fish", info_fish, flush=True)
    save_summary()

    sam = SamRunner(os.path.expanduser(
        "~/carla-work/sam2.1-weights/sam2.1_hiera_small.pt"))
    img_acc = {name: [0, 0, 0] for name in CANDIDATES
               if name != "pin_comp_hgate"
               and not name.endswith("_union")}
    prompt_counts = {name: [] for name in
                     ["pin_comp", "pin_comp07", "pin_peak",
                      "pin_multi", "fish_comp", "oracle_sam"]}
    kept_counts = {name: [] for name in prompt_counts}
    mask_areas = {name: [] for name in prompt_counts}
    pred_ious = {name: [] for name in prompt_counts}
    dino_ms, sam_ms = [], []
    example = None
    mid_key = KEYS[len(KEYS) // 2]

    for item in items:
        index = item["index"]
        unions_by_view = {}
        fish_unions = {}
        for cam in CAMERAS:
            img, sem = load_cam(EVAL_RUN, index, cam)
            # --- 어안 직접 비교군
            t0 = time.perf_counter()
            fish_img = np.asarray(Image.fromarray(img).resize(
                (640, 360), Image.BILINEAR))
            fish_feat = dino_features(dino.model, [img])[0]
            fish_score = probe_fish(fish_feat)
            dino_ms.append((time.perf_counter() - t0) * 1000)
            fp, _ = prompts_comp(fish_score, 0.5, w=640, h=360)
            t0 = time.perf_counter()
            emb, shape = sam.embed(fish_img)
            fmasks, fiou = sam.decode(emb, shape, fp)
            funion, fkept = select_masks(fmasks, fiou, fp)
            sam_ms.append((time.perf_counter() - t0) * 1000)
            fish_unions[cam] = funion
            prompt_counts["fish_comp"].append(len(fp))
            kept_counts["fish_comp"].append(len(fkept))
            mask_areas["fish_comp"] += [float(m.mean())
                                        for m in fmasks]
            pred_ious["fish_comp"] += [float(s) for s in fiou]
            if sem is not None:
                sem_small = np.asarray(Image.fromarray(sem).resize(
                    (640, 360), Image.NEAREST))
                img_counts(img_acc["fish_comp"], funion,
                           np.isin(sem_small, VEHICLE_TAGS),
                           np.ones_like(funion))
            del emb, fmasks
            # --- 펼친 핀홀 뷰 본선
            for vn in VIEW_NAMES:
                yaw, pitch = VIEWS[vn]
                view = unfold_view(img, sem, cam, yaw, pitch)
                vimg, vsem = view["image"], view["sem"]
                t0 = time.perf_counter()
                feat = dino_features(dino.model, [vimg])[0]
                score = probe_pin(feat)
                dino_ms.append((time.perf_counter() - t0) * 1000)
                invalid = ego_invalid_mask(cam, vn)
                # 자차 영역 패치는 프롬프트 후보에서 제외
                patch_invalid = sample_grid(invalid)
                score_prompt = np.where(patch_invalid, -1e9, score)
                prompt_sets = {
                    "pin_comp": prompts_comp(score_prompt, 0.5)[0],
                    "pin_comp07": prompts_comp(score_prompt, 0.7)[0],
                    "pin_peak": prompts_peak(score_prompt, 0.5)[0],
                    "pin_multi": prompts_multi(score_prompt, 0.5)[0],
                    "oracle_sam": prompts_oracle(vsem)
                    if vsem is not None else [],
                }
                t0 = time.perf_counter()
                emb, shape = sam.embed(vimg)
                unions = {}
                for name, ps in prompt_sets.items():
                    masks, piou = sam.decode(emb, shape, ps)
                    union, kept = select_masks(masks, piou, ps)
                    unions[name] = union
                    if name == "pin_comp":
                        unions["pin_comp_raw"] = (
                            np.any(masks, axis=0) if len(masks)
                            else np.zeros((VH, VW), bool))
                    prompt_counts[name].append(len(ps))
                    kept_counts[name].append(len(kept))
                    mask_areas[name] += [float(m.mean())
                                         for m in masks]
                    pred_ious[name] += [float(s) for s in piou]
                    del masks
                sam_ms.append((time.perf_counter() - t0) * 1000)
                del emb
                torch.cuda.empty_cache()
                # DINO 단독 대조: 점수 패치 마스크 확대
                dino_mask = np.asarray(Image.fromarray(
                    ((score > 0.5) & ~patch_invalid)
                    .astype(np.uint8) * 255).resize(
                    (VW, VH), Image.NEAREST)) > 0
                unions["dino_pin_only"] = dino_mask
                unions_by_view[(cam, vn)] = unions
                if vsem is not None:
                    gt_veh = np.isin(vsem, VEHICLE_TAGS)
                    valid = ~invalid
                    for name, union in unions.items():
                        img_counts(img_acc[name], union, gt_veh,
                                   valid)
                if index == mid_key and vn == "center":
                    if example is None:
                        example = {}
                    example[cam] = {
                        "img": vimg, "score": score,
                        "comp": unions["pin_comp"],
                        "oracle": unions["oracle_sam"],
                        "gt": np.isin(vsem, VEHICLE_TAGS)
                        if vsem is not None else None,
                        "prompts": prompt_sets["pin_comp"],
                    }
                print("sam-pin", index, cam, vn,
                      {k: len(v) for k, v in prompt_sets.items()},
                      flush=True)
        assign_points(item, unions_by_view)
        assign_fish_points(item, fish_unions)
        pts = item["g"]["means"]
        dist = np.linalg.norm(pts[:, :2], axis=1)
        item["cand"]["pin_comp_hgate"] = (
            item["cand"]["pin_comp"] & (pts[:, 2] >= 0.15)
            & (pts[:, 2] <= 2.6) & (dist <= 30.0))
        print("cand frac", index,
              {k: round(float(v.mean()), 4)
               for k, v in item["cand"].items()}, flush=True)
    del sam
    torch.cuda.empty_cache()

    for name in CANDIDATES:
        summary["quality_point"][name] = agg_quality([
            mask_quality(it["cand"][name], it["label"], VEHICLE_TAGS)
            for it in items])
    for name, acc in img_acc.items():
        summary["quality_image"][name] = counts_metric(acc)
    for name in prompt_counts:
        summary["prompt_stats"][name] = {
            "prompts_per_view_mean": round(
                statistics.mean(prompt_counts[name]), 2),
            "kept_per_view_mean": round(
                statistics.mean(kept_counts[name]), 2),
            "mask_area_frac_median": round(
                statistics.median(mask_areas[name]), 4)
            if mask_areas[name] else None,
            "mask_area_frac_p90": round(float(np.percentile(
                mask_areas[name], 90)), 4) if mask_areas[name]
            else None,
            "pred_iou_median": round(
                statistics.median(pred_ious[name]), 4)
            if pred_ious[name] else None,
        }
    summary["timing_ms"] = {
        "dino_per_view_median": round(statistics.median(dino_ms), 1),
        "sam_per_view_median_all_methods": round(
            statistics.median(sam_ms), 1),
        "note": "sam_per_view는 임베딩 1회+방식별 디코드 합. "
                "본선 1방식이면 임베딩+디코드 1회만 필요",
    }
    print("quality_point", json.dumps(summary["quality_point"]),
          flush=True)
    print("quality_image", json.dumps(summary["quality_image"]),
          flush=True)
    print("prompt_stats", json.dumps(summary["prompt_stats"]),
          flush=True)
    print("timing", summary["timing_ms"], flush=True)
    save_summary()

    # 예시 오버레이 시트
    if example:
        tiles = []
        for cam in CAMERAS:
            ex = example[cam]
            heat = np.zeros((VH, VW, 3), np.uint8)
            s = np.clip(ex["score"], 0, 1)
            heat_img = np.asarray(Image.fromarray(
                (s * 255).astype(np.uint8)).resize(
                (VW, VH), Image.BILINEAR))
            heat[..., 0] = heat_img
            heat[..., 2] = 255 - heat_img
            panels = [("RGB", ex["img"]), ("DINO score", heat)]
            for title, mask in (("SAM pin_comp", ex["comp"]),
                                ("GT vehicle", ex["gt"]),
                                ("SAM oracle", ex["oracle"])):
                tile = ex["img"].copy()
                if mask is not None:
                    tile[mask] = (0.45 * tile[mask] + 0.55
                                  * np.array([255, 40, 40])) \
                        .astype(np.uint8)
                panels.append((title, tile))
            row = []
            for title, tile in panels:
                canvas = Image.new("RGB", (VW, VH + 24), (20, 20, 20))
                canvas.paste(Image.fromarray(tile), (0, 24))
                d = ImageDraw.Draw(canvas)
                d.text((6, 6), f"{cam}/center {title}",
                       fill=(255, 255, 0))
                if title == "RGB":
                    for p in ex["prompts"]:
                        x, y = p[0]
                        d.ellipse([x - 6, y + 24 - 6, x + 6,
                                   y + 24 + 6], outline=(0, 255, 0),
                                  width=3)
                row.append(np.asarray(canvas))
            tiles.append(np.hstack(row))
        Image.fromarray(np.vstack(tiles)).save(
            os.path.join(args.out, "mask_overlay_sheet.jpg"),
            quality=88)

    # ---------------------------------------------------------------- 렌더
    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    head = head2.Head2(torch, head2.FEAT_DIMS["offset"], offset=True,
                       offset_amp=0.25)
    head.net.load_state_dict(torch.load(args.head_weights))
    images = {}

    def render_variant(name, cand_name=None, scale=1.0, op=0.0,
                       off=1.0, remove=False):
        renders, ms = [], []
        for item in items:
            t0 = time.perf_counter()
            it = item
            cand = None
            if cand_name is not None:
                cand = item["cand"][cand_name]
                if remove:
                    it = subset_item(item, ~cand)
                    cand = None
            gs, feat = head2.make_gs(it, "offset", dino, torch)
            with torch.no_grad():
                head.apply(gs, feat)
            if cand is not None and cand.any():
                c = torch.tensor(cand, device="cuda")
                with torch.no_grad():
                    if scale != 1.0:
                        gs.log_scales[c] += math.log(scale)
                    if op != 0.0:
                        gs.op_logit[c] += op
                    if off != 1.0:
                        gs.means[c] = gs.means0[c] + \
                            (gs.means[c] - gs.means0[c]) * off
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
    full_grid = ["pin_comp", "pin_peak", "pin_multi", "fish_comp",
                 "dino_pin_only", "pin_comp_union",
                 "pin_multi_union"]
    for cand_name in full_grid:
        for gname, scale, op, off in RENDER_GRID:
            render_variant(f"{cand_name}_{gname}",
                           cand_name=cand_name, scale=scale, op=op,
                           off=off)
        render_variant(f"{cand_name}_remove", cand_name=cand_name,
                       remove=True)
    for cand_name in ["pin_comp_raw", "pin_comp07",
                      "pin_comp_hgate", "oracle_sam",
                      "pin_peak_union", "oracle_union"]:
        render_variant(f"{cand_name}_s12_o05", cand_name=cand_name,
                       scale=1.2, op=0.5)
        render_variant(f"{cand_name}_remove", cand_name=cand_name,
                       remove=True)
    # 최고 후보(oracle 제외) 단독 레버 분리
    cand_best = max(
        (c for c in full_grid),
        key=lambda c: max(summary["variants"][f"{c}_{g[0]}"]
                          ["ssim_mean"] for g in RENDER_GRID))
    summary["best_candidate"] = cand_best
    for lname, scale, op, off in [
            ("scale12_only", 1.2, 0.0, 1.0),
            ("scale08_only", 0.8, 0.0, 1.0),
            ("scale15_o05", 1.5, 0.5, 1.0),
            ("op05_only", 1.0, 0.5, 1.0),
            ("op10_only", 1.0, 1.0, 1.0),
            ("off15_only", 1.0, 0.0, 1.5),
            ("off20_only", 1.0, 0.0, 2.0),
            ("off05_only", 1.0, 0.0, 0.5)]:
        render_variant(f"{cand_best}_{lname}", cand_name=cand_best,
                       scale=scale, op=op, off=off)
    save_summary()
    print("SUMMARY", json.dumps(
        {k: v["ssim_mean"] for k, v in summary["variants"].items()}),
        flush=True)

    mid = len(INDICES) // 2
    rows = []
    for name, imgs in images.items():
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], imgs[mid],
            f"main dino-prompt-sam {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    best = max((k for k in images if not k.startswith("oracle")),
               key=lambda k: summary["variants"][k]["ssim_mean"])
    picks = {"head_best", best}
    for prefix in ("pin_comp_", "pin_peak_", "pin_multi_",
                   "fish_comp_", "dino_pin_only_", "oracle_sam_",
                   "pin_comp_union_", "pin_multi_union_"):
        cand = [k for k in images if k.startswith(prefix)]
        if cand:
            picks.add(max(cand, key=lambda k:
                          summary["variants"][k]["ssim_mean"]))
    for name in sorted(picks):
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main dino-prompt-sam {name} "
                f"frame {INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18",
             os.path.join(args.out, f"gt_vs_{name}.mp4")],
            check=True, capture_output=True)
    print("DONE best", best, "best_candidate", cand_best, flush=True)


if __name__ == "__main__":
    main()
