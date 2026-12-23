#!/usr/bin/env python3
"""메인 트랙: 차량 후보 조건부 위치보정(offset) 진폭 확장 (2026-12-23).

맥락: 본선 어안4 -> 가상 핀홀 펼치기 -> DA3 깊이 -> 점구름 ->
3DGS 가우시안 헤드, 최고 SSIM 0.6041(town10_day 표시 50프레임).
로그 152~155에서 검출/특징/분리렌더/마스크 밖 정리가 전부
무이득이었고, 번짐은 차량 픽셀 점들의 깊이 오차로 3D에서 퍼진
것이라 점 위치 자체를 고쳐야 한다는 결론이었다. Lee 지시:
"깊이 틀린 건 근본적으로 못 고치나" -> "그럼 위치보정 계속 해줘".

핵심 가설: 차량 후보 점에만 헤드 offset 진폭을 크게 허용하면
옆 SUV 등 차량 번짐을 줄일 수 있는가.

공정 비교(같은 데이터 580장/2400스텝/시드 1234/예산):
  base_noflag     진폭 0.25 전점, 규제 0.03, 후보 깃발 없음
                  (로그 154 fixed 재현 대조)
  base_flag       진폭 0.25 전점, 규제 0.03, 후보 깃발 입력 추가
                  (깃발 자체 효과 분리)
  cand050         후보 0.5m / 비후보 0.25m, 규제 0.03
  cand100         후보 1.0m / 비후보 0.25m, 규제 0.03
  all050          전점 0.5m (조건부인지 단순 진폭인지 분리 대조)
  all100          전점 1.0m (동일 대조)
  cand100_reg48   후보 1.0m, 후보 규제 0.48(=0.03*(1/0.25)^2,
                  미터당 규제 강도를 기준과 같게 맞춘 변형.
                  진폭 상한 효과와 규제 완화 효과를 분리)
  oracle100       정답 차량 마스크 후보 1.0m (진단 상한, 실차 불가)

후보 정의(실차 가능): DINO 점 지시 SAM pin_multi 마스크
(로그 153/155와 동일, 펼친 뷰 12개, 가장 중심에 가까운 뷰 배정,
거울상 수정된 투영). 후보 깃발(0/1)을 헤드 입력에 추가해
헤드가 후보를 알아볼 수 있게 한다(base_flag가 그 대조).
DINO 특징은 수정 투영(로그 154 확정). 시맨틱 라벨은 프로브
학습/후보 품질 진단/oracle 진단에만 쓴다.

추가 진단(재학습 아님): cand100 헤드의 후보 offset을 추론에서만
x0.5/x1.5/x2로, base_flag 헤드의 전점 offset을 x1.5/x2로 바꿔
평가. 진폭 상한이 실제로 묶여 있는지 본다.

게이트: 최고 0.6041 대비 SSIM +0.01, 엣지 유지 80%+, 커버리지
0.85+, 사진 확인. 재학습 분산 약 0.0016 고려.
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
from geo_3dgs_render import build_gaussians, gt_camera
from geo_ego_separated import ego_pixel_mask, filter_ego_points
from geo_flicker import label_frame
from geo_gaussian_ceiling import INDICES, KEYS, evaluate_sequence, \
    grad_loss, render_gt_view, render_torch
from geo_gaussian_head import features as base_features
import geo_gaussian_head2 as head2
from geo_nosem import warmup_splat_kernel
from geo_sam_pinhole_follow import project_view
from geo_sidecar_rescue import sidecar_diag
from geo_video import _load_gt, _load_meta
from geo_dynamic_components import EVAL_RUN, VEHICLE_TAGS, label_points
from geo_dino_prompt_sam import (VIEW_NAMES, VW, VH, SamRunner,
                                 ego_invalid_mask, load_cam,
                                 prompts_multi, select_masks,
                                 train_patch_probe)

TRAIN_RUNS = [("geo-nosem-data/town15_clear", list(range(0, 501, 1))),
              ("geo-nosem-data/town12_clear", list(range(0, 82, 1)))]
SEED, STEPS = 1234, 2400
TW, TH = 512, 288

# flag: none/cand/oracle. amp/reg는 (후보, 비후보).
ARMS = {
    "base_noflag":   {"flag": "none",   "amp": (0.25, 0.25),
                      "reg": (0.03, 0.03)},
    "base_flag":     {"flag": "cand",   "amp": (0.25, 0.25),
                      "reg": (0.03, 0.03)},
    "cand050":       {"flag": "cand",   "amp": (0.50, 0.25),
                      "reg": (0.03, 0.03)},
    "cand100":       {"flag": "cand",   "amp": (1.00, 0.25),
                      "reg": (0.03, 0.03)},
    "all050":        {"flag": "cand",   "amp": (0.50, 0.50),
                      "reg": (0.03, 0.03)},
    "all100":        {"flag": "cand",   "amp": (1.00, 1.00),
                      "reg": (0.03, 0.03)},
    "cand100_reg48": {"flag": "cand",   "amp": (1.00, 0.25),
                      "reg": (0.48, 0.03)},
    "oracle100":     {"flag": "oracle", "amp": (1.00, 0.25),
                      "reg": (0.03, 0.03)},
}


# ---------------------------------------------------------------- 헤드
class CandHead:
    """head2.Head2와 같은 망. offset 진폭만 점별(후보/비후보)로 다르다."""

    def __init__(self, torch, in_dim):
        self.torch = torch
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, 128), torch.nn.ReLU(),
            torch.nn.Linear(128, 128), torch.nn.ReLU(),
            torch.nn.Linear(128, 5)).cuda()
        with torch.no_grad():
            self.net[-1].weight.zero_(); self.net[-1].bias.zero_()

    def apply(self, gs, feat, cand_t, amp_cand, amp_other):
        torch = self.torch
        d = self.net(feat)
        gs.log_scales = gs.log_scales0 + \
            torch.tanh(d[:, 0:1]) * 0.35
        gs.op_logit = gs.op_logit0 + torch.tanh(d[:, 1]) * 1.0
        amp = torch.where(cand_t, float(amp_cand), float(amp_other))
        gs.means = gs.means0 + torch.tanh(d[:, 2:5]) * amp[:, None]
        return d


def arm_cand(item, spec):
    if spec["flag"] == "oracle":
        return item["oracle"]
    return item["cand"]


def feature_matrix(item, spec):
    parts = [item["base"], item["geom"], item["dino_fixed"]]
    if spec["flag"] != "none":
        parts.append(arm_cand(item, spec).astype(np.float32)[:, None])
    return np.concatenate(parts, axis=1).astype(np.float32)


def make_gs(item, spec, torch):
    g = item["g"]
    from geo_gaussian_ceiling import Gaussians
    gs = Gaussians.__new__(Gaussians)
    gs.torch = torch
    gs.means0 = torch.tensor(g["means"], device="cuda")
    gs.means = torch.nn.Parameter(gs.means0.clone())
    gs.log_scales = torch.nn.Parameter(torch.tensor(
        np.log(np.maximum(g["scales"], 1e-4)), device="cuda"))
    gs.quats = torch.nn.Parameter(torch.tensor(g["quats"],
                                               device="cuda"))
    op = np.clip(g["opacities"], 1e-4, 1 - 1e-4)
    gs.op_logit = torch.nn.Parameter(torch.tensor(
        np.log(op / (1 - op)).astype(np.float32), device="cuda"))
    col = np.clip(g["colors"], 1e-4, 1 - 1e-4)
    gs.col_logit = torch.nn.Parameter(torch.tensor(
        np.log(col / (1 - col)).astype(np.float32), device="cuda"))
    gs.n = len(g["means"])
    gs.log_scales0 = gs.log_scales.detach().clone()
    gs.op_logit0 = gs.op_logit.detach().clone()
    gs.col_logit0 = gs.col_logit.detach().clone()
    feat = torch.tensor(feature_matrix(item, spec), device="cuda")
    cand_t = torch.tensor(arm_cand(item, spec), device="cuda")
    return gs, feat, cand_t


def train_arm(head, data, spec, steps, torch, lr=1e-3, grad_w=2.0):
    """head2.train과 동일하되 offset 진폭/규제가 점별이다.
    프레임 순서 rng(default_rng(0))도 동일하게 유지한다."""
    opt = torch.optim.Adam(head.net.parameters(), lr=lr)
    viewmat, k = gt_camera(TW, TH)
    vm = torch.tensor(viewmat[None], device="cuda")
    kk = torch.tensor(k[None], device="cuda")
    mask = torch.tensor((~ego_pixel_mask(TW, TH)).astype(np.float32),
                        device="cuda")[None]
    rng = np.random.default_rng(0)
    losses = []
    amp_c, amp_o = spec["amp"]
    reg_c, reg_o = spec["reg"]
    for step in range(1, steps + 1):
        item = data[rng.integers(len(data))]
        gs, feat, cand_t = make_gs(item, spec, torch)
        d = head.apply(gs, feat, cand_t, amp_c, amp_o)
        rgb, alpha = render_torch(gs, vm, kk, TW, TH)
        tgt = torch.tensor(
            np.asarray(Image.fromarray(item["gt"]).resize((TW, TH)))
            .astype(np.float32) / 255.0, device="cuda")[None]
        l1 = ((rgb - tgt).abs().mean(-1) * mask).sum() / mask.sum()
        l_alpha = ((1.0 - alpha) * mask).sum() / mask.sum()
        reg_vec = torch.where(cand_t, float(reg_c), float(reg_o))
        loss = (l1 + grad_w * grad_loss(rgb, tgt, mask)
                + 0.05 * l_alpha
                + (reg_vec[:, None]
                   * torch.tanh(d[:, 2:5]) ** 2).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        if step % 400 == 0:
            print("step", step, "loss",
                  round(statistics.mean(losses[-100:]), 5), flush=True)
        del gs, feat, cand_t, rgb, alpha
        torch.cuda.empty_cache()
    return losses


# ---------------------------------------------------------------- 수집
def sample_dino(dino, maps, pts, mirror):
    best_theta = np.full(len(pts), 1e9)
    best = np.zeros((len(pts), maps[0].shape[2]), np.float32)
    for cam, fmap in zip(CAMERAS, maps):
        uv, valid, theta = head2.project_fisheye(pts, cam,
                                                 mirror=mirror)
        gh, gw = fmap.shape[:2]
        gx = np.clip((uv[:, 0] / 1280.0 * gw).astype(int), 0, gw - 1)
        gy = np.clip((uv[:, 1] / 720.0 * gh).astype(int), 0, gh - 1)
        take = valid & (theta < best_theta)
        best[take] = fmap[gy[take], gx[take]]
        best_theta[take] = theta[take]
    return dino.transform(best)


def collect_items(cache, dino, run, indices, is_eval=False):
    out, skipped = [], 0
    for i in indices:
        if not os.path.isdir(os.path.join(ROOT, run,
                                          f"frame_{i:06d}")):
            skipped += 1
            continue
        pts, cols = filter_ego_points(
            *cache.collect_gpu(ROOT, run, i, offsets=(0,)))
        pts = pts.detach().cpu().numpy().astype(np.float32)
        cols = np.clip(cols.detach().cpu().numpy(), 0, 255) \
            .astype(np.uint8)
        g = build_gaussians(pts, cols, scale_mode="iso_dist",
                            opacity=0.15, dist_coef=0.009,
                            max_gaussians=1500000)
        maps = dino.patch_maps(run, i)
        item = {"run": run, "index": i, "g": g,
                "gt": _load_gt(ROOT, run, i),
                "base": base_features(g["means"], g["colors"] * 255,
                                      g["scales"]),
                "geom": head2.geom_features(g["means"]),
                "dino_fixed": sample_dino(dino, maps, g["means"],
                                          mirror=False)}
        if is_eval:
            item["dino_mirror"] = sample_dino(dino, maps, g["means"],
                                              mirror=True)
            item["label"] = label_points(run, i, g["means"])
        out.append(item)
        if len(out) % 50 == 0:
            print("collected", run, len(out), flush=True)
    print("collect done", run, len(out), "skipped", skipped,
          flush=True)
    return out


def assign_candidates(items, probe, sam, dino_model, torch,
                      example_key=None):
    """SAM pin_multi 후보 + 정답 마스크 oracle + DINO 점수 후보를
    점에 배정한다(가장 중심에 가까운 뷰, 로그 153/155와 동일)."""
    dino_ms, sam_ms = [], []
    example = None
    for n, item in enumerate(items):
        run, index = item["run"], item["index"]
        pts = item["g"]["means"]
        npts = len(pts)
        best_angle = np.full(npts, 1e9)
        cand = np.zeros(npts, bool)
        oracle = np.zeros(npts, bool)
        dino_cand = np.zeros(npts, bool)
        for cam in CAMERAS:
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
                sam_ms.append((time.perf_counter() - t0) * 1000)
                del emb, masks
                torch.cuda.empty_cache()
                union = union & ~invalid
                omask = (np.isin(vsem, VEHICLE_TAGS) & ~invalid
                         if vsem is not None
                         else np.zeros((VH, VW), bool))
                # DINO 점수 후보(진단): 패치 점수>0.5를 픽셀로 확대
                import cv2
                dmask = cv2.resize(
                    (score > 0.5).astype(np.uint8), (VW, VH),
                    interpolation=cv2.INTER_NEAREST) > 0
                dmask = dmask & ~invalid
                uv, valid, angle = project_view(pts, cam, yaw, pitch)
                pu = np.clip(uv[:, 0].astype(int), 0, VW - 1)
                pv = np.clip(uv[:, 1].astype(int), 0, VH - 1)
                take = valid & (angle < best_angle)
                cand[take] = union[pv[take], pu[take]]
                oracle[take] = omask[pv[take], pu[take]]
                dino_cand[take] = dmask[pv[take], pu[take]]
                best_angle[take] = angle[take]
                if (example_key is not None
                        and (run, index) == example_key
                        and vn == "center"):
                    if example is None:
                        example = {}
                    example[cam] = {"img": vimg, "mask": union,
                                    "oracle": omask}
        item["cand"] = cand
        item["oracle"] = oracle
        item["dino_cand"] = dino_cand
        if (n + 1) % 50 == 0:
            print("candidates", n + 1, "/", len(items),
                  "cand_frac", round(float(cand.mean()), 5),
                  flush=True)
    timing = {
        "dino_per_view_median_ms": round(statistics.median(dino_ms), 1),
        "sam_per_view_median_ms": round(statistics.median(sam_ms), 1),
        "candidate_per_keyframe_ms": round(
            12 * (statistics.median(dino_ms)
                  + statistics.median(sam_ms)), 1),
        "note": "펼친 뷰 12개, DINO 프로브+SAM pin_multi",
    }
    return timing, example


def quality_stats(items, key, ref="oracle"):
    """후보 비율과 정답(oracle 배정) 기준 정밀도/재현율/IoU."""
    fracs, precs, recs, ious = [], [], [], []
    for item in items:
        pred, gt = item[key], item[ref]
        fracs.append(float(pred.mean()))
        tp = int((pred & gt).sum())
        fp = int((pred & ~gt).sum())
        fn = int((~pred & gt).sum())
        precs.append(tp / max(tp + fp, 1))
        recs.append(tp / max(tp + fn, 1))
        ious.append(tp / max(tp + fp + fn, 1))
    return {"frac_mean": round(statistics.mean(fracs), 5),
            "precision_vs_oracle": round(statistics.mean(precs), 4),
            "recall_vs_oracle": round(statistics.mean(recs), 4),
            "iou_vs_oracle": round(statistics.mean(ious), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--limit-train", type=int, default=0)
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
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    summary = {"seed": SEED, "steps": args.steps,
               "arms_spec": {a: {"flag": ARMS[a]["flag"],
                                 "amp_cand_other": ARMS[a]["amp"],
                                 "reg_cand_other": ARMS[a]["reg"]}
                             for a in arms},
               "variants": {}}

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
    save_summary()

    train_data = []
    for run, idx in TRAIN_RUNS:
        if args.limit_train:
            idx = idx[:args.limit_train]
        train_data += collect_items(cache, dino, run, idx)
    eval_keys = KEYS[:args.limit_eval] if args.limit_eval else KEYS
    eval_data = collect_items(cache, dino, EVAL_RUN, eval_keys,
                              is_eval=True)
    cache.clear(); torch.cuda.empty_cache()
    summary["train_frames"] = len(train_data)
    summary["eval_keyframes"] = len(eval_data)
    print("train frames", len(train_data), "eval", len(eval_data),
          flush=True)
    save_summary()

    sam = SamRunner(os.path.expanduser(
        "~/carla-work/sam2.1-weights/sam2.1_hiera_small.pt"))
    mid_key = (EVAL_RUN, KEYS[len(KEYS) // 2])
    timing, example = assign_candidates(
        train_data + eval_data, probe, sam, dino.model, torch,
        example_key=mid_key)
    del sam
    torch.cuda.empty_cache()
    summary["candidate_timing"] = timing
    summary["candidate_quality"] = {
        "train_sam": quality_stats(train_data, "cand"),
        "eval_sam": quality_stats(eval_data, "cand"),
        "train_dino_score": quality_stats(train_data, "dino_cand"),
        "eval_dino_score": quality_stats(eval_data, "dino_cand"),
        "train_oracle_frac": round(statistics.mean(
            [float(it["oracle"].mean()) for it in train_data]), 5),
        "eval_oracle_frac": round(statistics.mean(
            [float(it["oracle"].mean()) for it in eval_data]), 5),
    }
    # 평가 라벨(수정 투영) 기준 후보 정밀도도 기록
    precs, recs = [], []
    for item in eval_data:
        gt = np.isin(item["label"], VEHICLE_TAGS)
        pred = item["cand"]
        tp = int((pred & gt).sum())
        precs.append(tp / max(int(pred.sum()), 1))
        recs.append(tp / max(int(gt.sum()), 1))
    summary["candidate_quality"]["eval_sam_vs_label"] = {
        "precision": round(statistics.mean(precs), 4),
        "recall": round(statistics.mean(recs), 4)}
    print("candidate_quality",
          json.dumps(summary["candidate_quality"]), flush=True)
    print("candidate_timing", json.dumps(timing), flush=True)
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

    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    images = {}
    heads = {}

    def evaluate(name, spec, head=None, amp_override=None):
        renders, ms = [], []
        off_stats = {"cand_norm": [], "other_norm": [],
                     "cand_sat": [], "other_sat": [],
                     "cand_z": [], "other_z": []}
        amp_c, amp_o = amp_override or spec["amp"]
        for item in eval_data:
            t0 = time.perf_counter()
            gs, feat, cand_t = make_gs(item, spec, torch)
            if head is not None:
                with torch.no_grad():
                    d = head.apply(gs, feat, cand_t, amp_c, amp_o)
                tanh_off = torch.tanh(d[:, 2:5])
                amp_vec = torch.where(cand_t, float(amp_c),
                                      float(amp_o))
                off = (tanh_off * amp_vec[:, None]).cpu().numpy()
                cand_np = arm_cand(item, spec)
                for key, sel in (("cand", cand_np),
                                 ("other", ~cand_np)):
                    if sel.any():
                        off_stats[f"{key}_norm"].append(
                            float(np.linalg.norm(
                                off[sel], axis=1).mean()))
                        off_stats[f"{key}_sat"].append(float(
                            (np.abs(tanh_off.cpu().numpy()[sel])
                             > 0.9).mean()))
                        off_stats[f"{key}_z"].append(
                            float(off[sel][:, 2].mean()))
            renders.append(render_gt_view(gs, torch))
            ms.append((time.perf_counter() - t0) * 1000)
            del gs, feat, cand_t
            torch.cuda.empty_cache()
        m, imgs = evaluate_sequence(
            name, renders, gts, metas, [121 + x for x in ms])
        m["render_median_ms"] = round(statistics.median(ms), 1)
        m["keyframe_median_ms_with_candidate"] = round(
            m["keyframe_median_ms"]
            + timing["candidate_per_keyframe_ms"], 1)
        m["sidecar"] = sidecar_diag(imgs, gts)
        if head is not None:
            m["offset_stats_eval"] = {
                k: round(statistics.mean(v), 4) if v else None
                for k, v in off_stats.items()}
        summary["variants"][name] = m
        images[name] = imgs
        print("eval", name, m["ssim_mean"], "edge_key",
              m["edge_f1_key"], "cov", m["coverage_mean"],
              "sidecar", m["sidecar"]["mae"], flush=True)
        save_summary()
        return m

    # 기준: 규칙 + 기존 최고 가중치(거울상 DINO, 0.6041 재현)
    rule_spec = {"flag": "none", "amp": (0.25, 0.25),
                 "reg": (0.03, 0.03)}
    rule = evaluate("rule", rule_spec)
    if os.path.exists(args.best_weights) and not args.limit_eval:
        # 기존 최고는 거울상 DINO 특징 입력이라 dino_fixed 자리에
        # 거울상 특징을 넣어 평가한다(특징 순서 동일).
        saved = [it["dino_fixed"] for it in eval_data]
        for it in eval_data:
            it["dino_fixed"] = it["dino_mirror"]
        best_head = CandHead(torch, 32)
        best_head.net.load_state_dict(torch.load(args.best_weights))
        evaluate("best_existing_mirror", rule_spec, best_head)
        for it, s in zip(eval_data, saved):
            it["dino_fixed"] = s
        del best_head
        torch.cuda.empty_cache()

    for name in arms:
        spec = ARMS[name]
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        in_dim = 32 if spec["flag"] == "none" else 33
        head = CandHead(torch, in_dim)
        t0 = time.time()
        losses = train_arm(head, train_data, spec, args.steps, torch)
        train_min = round((time.time() - t0) / 60, 1)
        m = evaluate(name, spec, head)
        m["delta_vs_rule"] = round(m["ssim_mean"]
                                   - rule["ssim_mean"], 4)
        m["edge_key_retention_vs_rule"] = round(
            m["edge_f1_key"] / max(rule["edge_f1_key"], 1e-9), 4)
        m["loss_first100"] = round(statistics.mean(losses[:100]), 5)
        m["loss_last100"] = round(statistics.mean(losses[-100:]), 5)
        m["train_minutes"] = train_min
        torch.save(head.net.state_dict(),
                   os.path.join(args.out, f"head_{name}.pt"))
        heads[name] = head
        save_summary()
        print("arm done", name, m["ssim_mean"], train_min, "min",
              flush=True)

    # 추론 전용 offset 배율 진단(재학습 아님)
    if "cand100" in heads and not args.limit_eval:
        for mult in (0.5, 1.5, 2.0):
            evaluate(f"cand100_infer_x{mult}", ARMS["cand100"],
                     heads["cand100"],
                     amp_override=(1.00 * mult, 0.25))
    if "base_flag" in heads and not args.limit_eval:
        for mult in (1.5, 2.0):
            evaluate(f"base_flag_infer_x{mult}", ARMS["base_flag"],
                     heads["base_flag"],
                     amp_override=(0.25 * mult, 0.25 * mult))

    print("SUMMARY", json.dumps(
        {k: v["ssim_mean"] for k, v in summary["variants"].items()}),
        flush=True)
    mid = len(INDICES) // 2
    cand_arms = [a for a in ("cand050", "cand100", "cand100_reg48")
                 if a in images]
    best_cand = max(cand_arms,
                    key=lambda a: summary["variants"][a]["ssim_mean"],
                    default=None)
    summary["best_cand_arm"] = best_cand
    save_summary()
    picks = [p for p in ("rule", "best_existing_mirror",
                         "base_noflag", "base_flag", "cand050",
                         "cand100", "all050", "all100",
                         "cand100_reg48", "oracle100")
             if p in images]
    rows = []
    for name in picks:
        m = summary["variants"][name]
        rows.append(label_frame(
            gts[mid], images[name][mid],
            f"main cand-offset {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "compare_frame25.jpg"), quality=88)
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    video_picks = [p for p in ("base_flag", best_cand, "all100",
                               "oracle100")
                   if p and p in images]
    video_picks = list(dict.fromkeys(video_picks))
    for name in video_picks:
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[name], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main cand-offset {name} frame "
                         f"{INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18",
             os.path.join(args.out, f"gt_vs_{name}.mp4")],
            check=True, capture_output=True)
    print("DONE best_cand", best_cand, flush=True)


if __name__ == "__main__":
    main()
