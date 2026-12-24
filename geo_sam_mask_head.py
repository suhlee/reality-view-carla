#!/usr/bin/env python3
"""메인 트랙: SAM 마스크를 가우시안 헤드 입력 특징으로 (2026-12-24).

로그 153(DINO 점 지시 SAM 분리 렌더 무이득)·155(마스크 밖 정리
무이득)에서 남은 미실험 항목. 분리 렌더/점 제거 같은 수작업
규칙이 아니라, 점마다 "SAM 차량 마스크 안인가" 이진 신호를
헤드 입력 특징으로 추가해 위치 보정(offset) 학습이 스스로
쓰게 한다.

팔(같은 수집 데이터, 같은 예산 580장/2400스텝/시드 1234,
진폭 0.25/0.25·규제 0.03 동일, 특징만 변수):
 zero_flag   입력 33차원, 추가 특징 전부 0 (차원 증가 대조)
 sam_flag    추가 특징 = SAM pin_multi 마스크 안 여부
 oracle_flag 추가 특징 = 정답 차량 마스크 안 여부 (진단 상한)
대조 기준은 로그 164 재학습 대조군 0.6053(입력 32차원)과
기존 최고 0.6041. 깊이는 base_best(뷰 평균+교차 평균) 고정이라
깊이 후처리 조합 실험과 섞이지 않는다.

SAM 마스크: 어안4 x center/left/right 펼친 뷰 12장, DINO 프로브
점 지시 pin_multi(로그 153 최고 방식), 점 배정은 가장 중심에
가까운 뷰 기준(로그 153/155와 동일). 시맨틱은 프로브 학습과
oracle 진단에만 쓴다.
게이트: SSIM +0.01, 엣지 유지 80%+, 커버리지 0.85+, 사진 확인.
"""
import argparse, json, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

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
import geo_gaussian_head2 as head2
from geo_sam_pinhole_follow import project_view
from geo_sidecar_rescue import sidecar_diag
from geo_video import _load_gt, _load_meta
from geo_dynamic_components import EVAL_RUN, VEHICLE_TAGS
from geo_cand_offset_expand import CandHead, make_gs, train_arm
from geo_depth_boundary import VARIANTS
from geo_depth_boundary_retrain import TRAIN_RUNS, collect_variant
from geo_dino_prompt_sam import (VIEW_NAMES, VW, VH, SamRunner,
                                 ego_invalid_mask, load_cam,
                                 prompts_multi, select_masks,
                                 train_patch_probe)

ARMS = ("zero_flag", "sam_flag", "oracle_flag")


def assign_masks(item, views_data):
    """views_data {(cam,view): (sam_union, oracle_union)} -> 점별 플래그."""
    pts = item["g"]["means"]
    sam_flag = np.zeros(len(pts), bool)
    ora_flag = np.zeros(len(pts), bool)
    best = np.full(len(pts), 1e9)
    for (cam, vn), (union, omask) in views_data.items():
        yaw, pitch = VIEWS[vn]
        uv, valid, angle = project_view(pts, cam, yaw, pitch)
        pu = np.clip(uv[:, 0].astype(int), 0, VW - 1)
        pv = np.clip(uv[:, 1].astype(int), 0, VH - 1)
        take = valid & (angle < best)
        sam_flag[take] = union[pv[take], pu[take]]
        ora_flag[take] = omask[pv[take], pu[take]]
        best[take] = angle[take]
    item["sam_flag"] = sam_flag
    item["oracle_flag"] = ora_flag


def sam_assign_items(items, dino, probe_pin, sam, tag):
    sam_ms = []
    for n, item in enumerate(items):
        views_data = {}
        for cam in CAMERAS:
            img, sem = load_cam(item["run"], item["index"], cam)
            for vn in VIEW_NAMES:
                yaw, pitch = VIEWS[vn]
                view = unfold_view(img, sem, cam, yaw, pitch)
                vimg, vsem = view["image"], view["sem"]
                feat = dino_features(dino.model, [vimg])[0]
                score = probe_pin(feat)
                invalid = ego_invalid_mask(cam, vn)
                score_prompt = np.where(sample_grid(invalid),
                                        -1e9, score)
                ps = prompts_multi(score_prompt, 0.5)[0]
                t0 = time.perf_counter()
                emb, shape = sam.embed(vimg)
                masks, piou = sam.decode(emb, shape, ps)
                union, _ = select_masks(masks, piou, ps)
                sam_ms.append((time.perf_counter() - t0) * 1000)
                del emb, masks
                union = union & ~invalid
                omask = (np.isin(vsem, VEHICLE_TAGS) & ~invalid
                         if vsem is not None
                         else np.zeros((VH, VW), bool))
                views_data[(cam, vn)] = (union, omask)
        assign_masks(item, views_data)
        if (n + 1) % 50 == 0:
            print(tag, "sam assigned", n + 1, "/", len(items),
                  "sam_frac", round(float(item["sam_flag"].mean()), 4),
                  flush=True)
    return round(statistics.median(sam_ms), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--smoke", action="store_true",
                    help="수집/SAM 배정만 소규모 검증")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    from geo_sdxl_combo import make_depth_src
    print("warmup", warmup_splat_kernel(), flush=True)

    class A:
        da3_model = os.path.expanduser(
            "~/carla-work/da3-weights/DA3-BASE")
        model = "da3"; lora_file = ""
    da3 = make_depth_src("da3", A())
    dino = head2.DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    assert dino.ok
    dino.fit_pca_from_runs("geo-nosem-data/town15_clear",
                           list(range(0, 501, 25)))
    spec_depth = VARIANTS["base_best"]
    if args.smoke:
        train_runs = [("geo-nosem-data/town15_clear", [0, 40])]
        eval_runs = [(EVAL_RUN, KEYS[:2])]
    else:
        train_runs = TRAIN_RUNS
        eval_runs = [(EVAL_RUN, KEYS)]
    t0 = time.perf_counter()
    train_items = collect_variant(da3, torch, dino, spec_depth,
                                  train_runs)
    eval_items = collect_variant(da3, torch, dino, spec_depth,
                                 eval_runs, is_eval=True)
    collect_s = time.perf_counter() - t0
    print("collected train", len(train_items), "eval",
          len(eval_items), "collect_s", round(collect_s, 1),
          flush=True)
    del da3
    torch.cuda.empty_cache()

    probe_pin, probe_info = train_patch_probe(dino.model, "pin")
    print("probe_pin", probe_info, flush=True)
    sam = SamRunner(os.path.expanduser(
        "~/carla-work/sam2.1-weights/sam2.1_hiera_small.pt"))
    t0 = time.perf_counter()
    sam_ms_train = sam_assign_items(train_items, dino, probe_pin,
                                    sam, "train")
    sam_ms_eval = sam_assign_items(eval_items, dino, probe_pin,
                                   sam, "eval")
    sam_s = time.perf_counter() - t0
    del sam
    torch.cuda.empty_cache()
    frac = {k: round(float(np.mean([it[k].mean()
                                     for it in train_items])), 5)
            for k in ("sam_flag", "oracle_flag")}
    agree = round(float(np.mean([
        (it["sam_flag"] == it["oracle_flag"]).mean()
        for it in train_items])), 4)
    print("flag frac train", frac, "sam-oracle agree", agree,
          "sam_s", round(sam_s, 1), flush=True)
    summary = {"arms": {}, "steps": args.steps,
               "probe_pin": probe_info, "flag_frac_train": frac,
               "sam_oracle_agree_train": agree,
               "collect_s": round(collect_s, 1),
               "sam_assign_s": round(sam_s, 1),
               "sam_per_view_median_ms": sam_ms_train,
               "reference": {"control_retrain_32dim": 0.6053,
                             "best_6041": 0.6041,
                             "snap_retrain": 0.6061}}

    def save():
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    save()
    if args.smoke:
        print("SMOKE_DONE", flush=True)
        return

    gts = [_load_gt(ROOT, EVAL_RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, EVAL_RUN, i) for i in INDICES]
    spec_head = {"flag": "cand", "amp": (0.25, 0.25),
                 "reg": (0.03, 0.03)}
    images = {}
    for arm in ARMS:
        for it in train_items + eval_items:
            if arm == "zero_flag":
                it["cand"] = np.zeros(len(it["g"]["means"]), bool)
            else:
                it["cand"] = it[arm]
            it["oracle"] = it["oracle_flag"]
        torch.manual_seed(1234)
        head = CandHead(torch, 33)
        t0 = time.perf_counter()
        losses = train_arm(head, train_items, spec_head,
                           args.steps, torch)
        train_s = time.perf_counter() - t0
        torch.save(head.net.state_dict(),
                   os.path.join(args.out, f"head_{arm}.pt"))
        renders, ms = [], []
        for item in eval_items:
            t1 = time.perf_counter()
            gs, feat, cand_t = make_gs(item, spec_head, torch)
            with torch.no_grad():
                head.apply(gs, feat, cand_t, 0.25, 0.25)
            renders.append(render_gt_view(gs, torch))
            ms.append((time.perf_counter() - t1) * 1000)
            del gs, feat, cand_t
            torch.cuda.empty_cache()
        m, imgs = evaluate_sequence(arm, renders, gts, metas, ms)
        m["sidecar"] = sidecar_diag(imgs, gts)
        m["train_s"] = round(train_s, 1)
        m["loss_first100"] = round(statistics.mean(losses[:100]), 5)
        m["loss_last100"] = round(statistics.mean(losses[-100:]), 5)
        summary["arms"][arm] = m
        images[arm] = imgs
        print("eval", arm, m["ssim_mean"], "edge_key",
              m["edge_f1_key"], "cov", m["coverage_mean"],
              "sidecar", m["sidecar"]["mae"], flush=True)
        save()
        del head
        torch.cuda.empty_cache()
    print("SUMMARY", json.dumps(
        {k: v["ssim_mean"] for k, v in summary["arms"].items()}),
        flush=True)
    mid = len(INDICES) // 2
    rows = []
    for arm in ARMS:
        m = summary["arms"][arm]
        rows.append(label_frame(
            gts[mid], images[arm][mid],
            f"main sam-mask-head {arm} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(args.out, "compare_frame25.jpg"), quality=88)
    for arm in ARMS:
        seg = os.path.join(args.out, f"frames_{arm}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(images[arm], gts)):
            Image.fromarray(label_frame(
                gt, img, f"main sam-mask-head {arm} frame "
                         f"{INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18",
             os.path.join(args.out, f"gt_vs_{arm}.mp4")],
            check=True, capture_output=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
