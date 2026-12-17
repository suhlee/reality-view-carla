#!/usr/bin/env python3
"""A안 BEV 렌더링 비교 이미지 생성 (2026-12-16).

Lee 요청: A안(DINO 특징 BEV + SAM 게이팅) 결과를 빨간 점 그림이 아니라
B안 왼쪽 위 BEV condition처럼 실제 도로 화면 위에 겹쳐 보고 싶다.

두 단계로 나눈다.
1) 서버 단계 (--server): busy13 9프레임(30..110)으로 기존 파이프라인을
   그대로 재현해 frame_000070의 정확한 배열을 만든다.
   - DINOv2+DA3 process_frame 9프레임, PCA64 pooled (dinov2_lss.py)
   - 차량 프로브는 반대 패리티 프레임(40/60/80/100) 학습 (sam2_busy13.py와 동일)
   - SAM2.1 격자 객체 마스크는 frame_000070 12뷰만 (게이팅 점수용)
   - 실제 BEV 화면은 bev.make_bev (어안 4대 IPM, ego 차체 렌더링,
     sdxl_prep.build_pair의 BEV condition과 같은 방식, 리사이즈 전 원본)
   출력: bev_body.png(600x600), pca.png(120x120), masks.npz, meta.json
   CARLA와 동시 실행 금지. GPU가 비어 있을 때만 돌린다.
2) 로컬 합성 단계 (--compose): 위 산출물을 한국어 제목 패널 6장으로 합친다.
   패널: 실제 BEV / DINO 특징 PCA / 정답(GT) 오버레이 /
         DINO 차량 예측 오버레이 / SAM 게이팅@0.05 오버레이 / 읽는 법
3) 기존 이미지 재합성 (--compose-existing): 서버 GPU를 쓸 수 없을 때
   기존 결과 이미지 3장(sdxl_compare BEV condition, lss_compare PCA,
   sam_bev_compare 마스크)에서 같은 패널을 만든다. 게이팅은 기존 @0.3.
   2026-12-16 실제 산출물은 이 모드로 만들었다(서버 CARLA 수집 중).

게이팅 임계값은 Lee 결정 균형형 0.05가 기본이다
(sam2_busy13.DEFAULT_GATE_THRESHOLD). @0.3 마스크도 함께 저장해
기존 sam_bev_compare.jpg(@0.3)와 대조할 수 있게 한다.
"""

import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FRAMES = [30, 40, 50, 60, 70, 80, 90, 100, 110]
TARGET_IDX = 4                     # frame_000070 (기존 그림과 같은 프레임)
from dinov2_lss import DEFAULT_SAM_GATE_THRESHOLD
GATE_THRESHOLD = DEFAULT_SAM_GATE_THRESHOLD  # Lee 고정값 (균형형)
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_INDEX_KR = 1                  # Noto Sans CJK KR Bold


# ---------------------------------------------------------------- 서버 단계
def run_server(args):
    import time

    import torch
    from depth_anything_3.api import DepthAnything3

    import bev as bev_mod
    from da3_depth import CAMERAS, RIG
    from da3_multiview import VIEWS, unfold_view
    from dinov2_lss import (BEV_N, CLASS_NAMES, GRID_H, GRID_W, LSS_VIEWS,
                            build_bev_modes, build_dinov2_vits14,
                            depth_distribution, load_frame, merge_bev,
                            fill_empty, pca_project, pca_rgb, process_frame, splat_bev)
    from sam2_busy13 import (load_sam2, mask_fraction_grid,
                             ridge_fit_predict, sam_masks, select_grid_masks)

    assert torch.cuda.is_available(), "CUDA 필요"
    os.makedirs(args.out, exist_ok=True)
    data = os.path.expanduser(args.data_dir)
    frame_dirs = [os.path.join(data, f"frame_{i:06d}") for i in FRAMES]
    t_start = time.time()

    sam, sam_info = load_sam2(os.path.expanduser(args.checkpoint))
    dino, _ = build_dinov2_vits14(os.path.expanduser(args.dino_weights))
    da3 = DepthAnything3.from_pretrained(
        os.path.expanduser(args.da3_model)).to("cuda").eval()
    print("모델 로드 완료", flush=True)

    # 1) DINO+DA3 9프레임 (기존 파이프라인 재사용)
    results = [process_frame(fd, dino, da3) for fd in frame_dirs]
    all_feat = np.concatenate(
        [r["feat"] for res in results for r in res["view_records"]], axis=0)
    proj_all, _m, _c, _e = pca_project(all_feat)
    offset = 0
    for res in results:
        for r in res["view_records"]:
            n = len(r["feat"])
            r["feat64"] = proj_all[offset:offset + n]
            offset += n
        res["bev_by_mode"] = build_bev_modes(res["view_records"])

    target = results[TARGET_IDX]
    veh_idx = CLASS_NAMES.index("vehicle")

    # 2) DINO 차량 예측: 반대 패리티 프레임 학습 (sam2_busy13과 동일)
    xs, ys = [], []
    for i in (1, 3, 5, 7):
        feat, weight = results[i]["bev_by_mode"]["da3_gauss"]
        lab = results[i]["label"]
        mask = (lab >= 0) & (weight > 0.01)
        xs.append(feat[mask])
        ys.append(lab[mask])
    x_tr, y_tr = np.concatenate(xs), np.concatenate(ys)
    classes = [c for c in sorted(set(y_tr.tolist()))
               if (y_tr == c).sum() >= 30]
    feat_t, weight_t = target["bev_by_mode"]["da3_gauss"]
    pred = ridge_fit_predict(
        x_tr, y_tr, feat_t.reshape(-1, feat_t.shape[2]), classes)
    dino_pred = (pred.reshape(BEV_N, BEV_N) == veh_idx)

    # 3) SAM 격자 객체 마스크: frame_000070 12뷰만 (sam2_busy13 grid와 동일)
    images, sems, _gt = load_frame(frame_dirs[TARGET_IDX])
    parts = []
    rec_i = 0
    for name in CAMERAS:
        sem_full = np.asarray(Image.fromarray(sems[name]).resize(
            (images[name].shape[1], images[name].shape[0]), Image.NEAREST))
        for view_name in LSS_VIEWS:
            yaw, pitch = VIEWS[view_name]
            view = unfold_view(images[name], sem_full, name, yaw, pitch)
            rec = target["view_records"][rec_i]
            rec_i += 1
            assert rec["cam"] == name and rec["view"] == view_name
            gx = np.linspace(20, 620, 24)
            gy = np.linspace(15, 465, 18)
            grid_pts = [(float(x), float(y)) for y in gy for x in gx]
            gmasks, gscores = sam_masks(sam, view["image"], grid_pts)
            da3_patch = rec["da3_depth"].reshape(GRID_H, GRID_W)
            da3_full = np.asarray(Image.fromarray(
                da3_patch.astype(np.float32)).resize(
                (640, 480), Image.BILINEAR))
            height_full = RIG[name]["pos"][2] \
                + view["dirs"][..., 2] * da3_full
            heights = []
            for m in gmasks:
                hv = height_full[m & np.isfinite(height_full)]
                heights.append((float(np.median(hv)) if len(hv) else -9,
                                float(np.percentile(hv, 90))
                                if len(hv) else -9))
            grid_object, kept = select_grid_masks(gmasks, gscores, heights)
            frac = mask_fraction_grid(grid_object).ravel()
            prob = depth_distribution(rec["da3_depth"], "da3_gauss")
            vw = ((rec["cos_axis"] + 1.0) / 2.0) ** 2
            prob = prob * vw[:, None]
            parts.append(splat_bev(
                frac[:, None].astype(np.float32), rec["dirs"],
                np.array(RIG[name]["pos"]), prob))
            print(f"frame_000070 {name}/{view_name} grid_kept={len(kept)}",
                  flush=True)
    score_map, _w = merge_bev(parts)
    score_map, _w = fill_empty(score_map, _w)  # A안 기본: 점수 맵도 채움
    score_map = score_map[:, :, 0]

    # 4) 실제 BEV 화면 (B안 BEV condition과 같은 make_bev, 차체 렌더링 포함)
    cams = bev_mod.load_rig(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "rig.yaml"))
    bev_img, _cov, _xx, _yy, _fp = bev_mod.make_bev(
        images, cams, extent=15.0, res=0.05, body_render=True)
    Image.fromarray(bev_img).save(os.path.join(args.out, "bev_body.png"))
    Image.fromarray(pca_rgb(feat_t, weight_t)).save(
        os.path.join(args.out, "pca.png"))

    lab = target["label"]
    gt_vehicle = lab == veh_idx
    valid = (lab >= 0) & (weight_t > 0.01)
    gated = {thr: dino_pred & (score_map > thr)
             for thr in (GATE_THRESHOLD, 0.3)}

    def counts(p):
        return {"cells": int(p.sum()),
                "tp": int((p & gt_vehicle & valid).sum()),
                "fp": int((p & ~gt_vehicle & valid).sum()),
                "fn": int((~p & gt_vehicle & valid).sum())}

    meta = {
        "frame": "frame_000070",
        "frames_pca_probe": [f"frame_{i:06d}" for i in FRAMES],
        "probe_train_frames": ["frame_000040", "frame_000060",
                               "frame_000080", "frame_000100"],
        "gate_threshold": GATE_THRESHOLD,
        "gt_vehicle_cells": int(gt_vehicle.sum()),
        "gt_vehicle_cells_valid": int((gt_vehicle & valid).sum()),
        "dino_pred": counts(dino_pred),
        "gated_0.05": counts(gated[GATE_THRESHOLD]),
        "gated_0.3": counts(gated[0.3]),
        "sam": sam_info,
        "elapsed_s": round(time.time() - t_start, 1),
        "vram_peak_mib": round(torch.cuda.max_memory_allocated() / 1024 ** 2),
    }
    np.savez_compressed(
        os.path.join(args.out, "masks.npz"),
        gt_vehicle=gt_vehicle, dino_pred=dino_pred,
        gated_005=gated[GATE_THRESHOLD], gated_03=gated[0.3],
        sam_score=score_map, label=lab, weight=weight_t, valid=valid)
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


# ---------------------------------------------------------------- 로컬 합성
def font(size):
    return ImageFont.truetype(FONT_PATH, size, index=FONT_INDEX_KR)


def overlay(base_rgb, mask120, color, alpha=0.55):
    """120x120 셀 마스크를 실제 BEV 화면 위에 반투명+윤곽선으로 겹친다."""
    size = base_rgb.shape[0]
    m = np.asarray(Image.fromarray(
        (mask120 * 255).astype(np.uint8)).resize(
        (size, size), Image.NEAREST)) > 0
    out = base_rgb.astype(float)
    out[m] = (1 - alpha) * out[m] + alpha * np.array(color, dtype=float)
    # 윤곽선: 마스크 경계 셀만 진하게
    eroded = m.copy()
    eroded[1:, :] &= m[:-1, :]
    eroded[:-1, :] &= m[1:, :]
    eroded[:, 1:] &= m[:, :-1]
    eroded[:, :-1] &= m[:, 1:]
    edge = m & ~eroded
    out[edge] = 0.25 * out[edge] + 0.75 * np.array(color, dtype=float)
    return np.clip(out, 0, 255).astype(np.uint8)


def ego_outline(img, extent=15.0):
    """PCA 패널처럼 차체가 안 보이는 패널에 ego 위치 사각형을 그린다."""
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    s = im.width
    cx = cy = s / 2
    hw = 0.925 / extent * cx
    hl = 2.347 / extent * cy
    d.rectangle([cx - hw, cy - hl, cx + hw, cy + hl],
                outline=(255, 255, 255), width=3)
    return np.asarray(im)



def make_sheet(tiles, guide_sub, guide_lines, out_path, footer):
    panel = 600
    cols, rows = 3, 2
    gap, title_h, header_h, footer_h = 14, 92, 96, 54
    sheet_w = cols * panel + (cols + 1) * gap
    sheet_h = header_h + rows * (title_h + panel) + (rows + 1) * gap + footer_h
    sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 18, 22))
    d = ImageDraw.Draw(sheet)
    d.text((gap + 4, 18),
           "A안 BEV — 실제 화면 위에 겹쳐 보기 (busy13 frame_000070)",
           font=font(42), fill=(255, 255, 255))
    d.text((gap + 4, 68),
           "위쪽이 전방 · 가운데 흰 차가 내 차(ego) · 반경 ±15m · 한 칸 0.25m",
           font=font(24), fill=(190, 195, 205))
    for i, (title, sub, img) in enumerate(tiles):
        x = gap + (i % cols) * (panel + gap)
        y = header_h + gap + (i // cols) * (title_h + panel + gap)
        d.text((x + 2, y), title, font=font(36), fill=(255, 230, 120))
        d.text((x + 2, y + 50), sub, font=font(23), fill=(200, 205, 215))
        sheet.paste(Image.fromarray(img), (x, y + title_h))
        d.rectangle([x, y + title_h, x + panel - 1, y + title_h + panel - 1],
                    outline=(90, 95, 105), width=2)
    x = gap + 2 * (panel + gap)
    y = header_h + gap + (title_h + panel + gap)
    d.text((x + 2, y), "⑥ 읽는 법과 수치", font=font(36),
           fill=(255, 230, 120))
    d.text((x + 2, y + 50), guide_sub, font=font(23), fill=(200, 205, 215))
    box_y = y + title_h
    d.rectangle([x, box_y, x + panel - 1, box_y + panel - 1],
                fill=(30, 32, 40), outline=(90, 95, 105), width=2)
    ly = box_y + 30
    for text, size, color in guide_lines:
        if text:
            d.text((x + 28, ly), text, font=font(size), fill=color)
        ly += size + 15
    d.text((gap + 4, sheet_h - footer_h + 12), footer,
           font=font(22), fill=(150, 155, 165))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    sheet.save(out_path, quality=92)
    print(f"saved {out_path} {sheet.size}")


GUIDE_TAIL = [
    ("", 14, (255, 255, 255)),
    ("주의: ①의 옆 차량이 길게 늘어져 보이는 건", 25, (255, 205, 130)),
    ("지면 평면 투영(IPM)의 한계입니다.", 25, (255, 205, 130)),
    ("②의 동심원은 거리 정보가 섞인 흔적입니다.", 25, (255, 205, 130)),
    ("예측 칸은 실제 차량보다 넓게 번집니다", 25, (255, 205, 130)),
    ("(깊이 분포 번짐이 남은 병목).", 25, (255, 205, 130)),
]
FOOTER = ("DINOv2 ViT-S/14 동결 특징 + DA3 깊이 LSS BEV · SAM2.1 격자 객체 게이팅 · "
          "정답/예측 칸은 라벨·특징이 닿은 셀 기준")


def compose(args):
    """서버 단계 산출물(정확한 배열)로 합성. 게이팅 @0.05."""
    src = args.src
    bev = np.asarray(Image.open(
        os.path.join(src, "bev_body.png")).convert("RGB"))
    pca = np.asarray(Image.open(
        os.path.join(src, "pca.png")).convert("RGB"))
    masks = np.load(os.path.join(src, "masks.npz"))
    panel = 600
    bev600 = np.asarray(Image.fromarray(bev).resize(
        (panel, panel), Image.LANCZOS))
    pca600 = ego_outline(np.asarray(Image.fromarray(pca).resize(
        (panel, panel), Image.NEAREST)))
    red, green = (255, 45, 45), (40, 230, 90)
    tiles = [
        ("① 실제 BEV 화면", "어안 4대를 위에서 본 지도로 편 화면 (B안 입력과 동일)",
         bev600),
        ("② DINO 특징 BEV (PCA 색상)", "비슷한 색 = 모델이 비슷하게 본 영역",
         pca600),
        ("③ 정답(GT) 차량 위치", "초록 = 실제 차량이 있는 칸",
         overlay(bev600, masks["gt_vehicle"], green)),
        ("④ DINO 차량 예측 (게이팅 전)", "빨강 = 차량으로 예측한 칸 (오탐 많음)",
         overlay(bev600, masks["dino_pred"], red)),
        ("⑤ SAM 게이팅 후 차량 예측 (@0.05)", "객체가 있는 곳만 남긴 빨강 (Lee 고정값)",
         overlay(bev600, masks["gated_005"], red)),
    ]
    lines = [
        ("④→⑤에서 빨강이 확 줄어드는 게", 30, (255, 255, 255)),
        ("SAM 게이팅 효과입니다.", 30, (255, 255, 255)),
        ("", 14, (255, 255, 255)),
        ("· 게이팅 전: 오탐 3,240칸, 재현율 0.956", 27, (220, 225, 235)),
        ("· @0.05 (Lee 고정): 오탐 1,066칸 (-67%)", 27, (220, 225, 235)),
        ("   재현율 0.902, IoU 0.416", 27, (220, 225, 235)),
        ("· @0.3: 오탐 734칸 (-77%), 재현율 0.824", 27, (170, 175, 185)),
    ] + GUIDE_TAIL
    make_sheet(tiles, "9프레임 합산 기준 (frame 30~110)", lines,
               args.out, FOOTER)


def extract_red_mask(tile360):
    """sam_bev_compare.jpg 타일(360px, 셀당 3px)에서 빨간 셀 마스크 복원.

    셀 블록(3x3) 안 최대 적색도(R-max(G,B))>120이고 R>190인 셀로 판정한다.
    frame_000070 정답 타일 기준 241/244칸 복원, 게이팅⊆예측 관계도 유지됨.
    """
    b = tile360.astype(int).reshape(120, 3, 120, 3, 3)
    redness = b[..., 0] - np.maximum(b[..., 1], b[..., 2])
    return (redness.max(axis=(1, 3)) > 120) & (b[..., 0].max(axis=(1, 3)) > 190)


def compose_existing(args):
    """기존 결과 이미지 재사용 합성 (서버 GPU 미사용). 게이팅은 기존 @0.3.

    - 실제 BEV: sdxl_compare.jpg 왼쪽 위 BEV condition(512x288로 눌린
      정사각 BEV)을 정사각으로 복원. make_bev+차체 렌더링 원본과 같은 장면.
    - PCA: lss_compare_frame_000070.jpg의 da3_gauss 타일.
    - 정답/예측/게이팅 마스크: sam_bev_compare.jpg 타일에서 복원.
    세 그림 모두 busy13 frame_000070, ±15m, 120x120 셀 격자로 정렬이 맞는다.
    """
    base = args.results_dir
    sdxl = Image.open(os.path.join(
        base, "2026-12-16_sdxl_prep/sdxl_compare.jpg")).convert("RGB")
    bev600 = np.asarray(sdxl.crop((0, 20, 512, 308)).resize(
        (600, 600), Image.LANCZOS))
    lss = Image.open(os.path.join(
        base, "2026-12-16_dino_busy13/lss_compare_frame_000070.jpg")
    ).convert("RGB")
    pca600 = ego_outline(np.asarray(
        lss.crop((600, 20, 900, 320)).resize((600, 600), Image.NEAREST)))
    sam = np.asarray(Image.open(os.path.join(
        base, "2026-12-16_sam2_busy13/sam_bev_compare.jpg")).convert("RGB"))

    def tile(i):
        x, y = (i % 3) * 360, (i // 3) * 384
        return sam[y + 24:y + 384, x:x + 360]

    gt, pred, gated = (extract_red_mask(tile(i)) for i in (0, 1, 2))
    print(f"복원 셀 수: GT {gt.sum()}/244, 예측 {pred.sum()}, "
          f"게이팅@0.3 {gated.sum()}, 게이팅⊄예측 {(gated & ~pred).sum()}")
    red, green = (255, 45, 45), (40, 230, 90)
    tiles = [
        ("① 실제 BEV 화면", "어안 4대를 위에서 본 지도로 편 화면 (B안 입력과 동일)",
         bev600),
        ("② DINO 특징 BEV (PCA 색상)", "비슷한 색 = 모델이 비슷하게 본 영역",
         pca600),
        ("③ 정답(GT) 차량 위치", "초록 = 실제 차량이 있는 칸",
         overlay(bev600, gt, green)),
        ("④ DINO 차량 예측 (게이팅 전)", "빨강 = 차량으로 예측한 칸 (오탐 많음)",
         overlay(bev600, pred, red)),
        ("⑤ SAM 게이팅 후 차량 예측 (@0.3)", "객체가 있는 곳만 남긴 빨강 (기존 그림)",
         overlay(bev600, gated, red)),
    ]
    lines = [
        ("④→⑤에서 빨강이 확 줄어드는 게", 30, (255, 255, 255)),
        ("SAM 게이팅 효과입니다.", 30, (255, 255, 255)),
        ("", 14, (255, 255, 255)),
        ("· 게이팅 전: 오탐 3,240칸, 재현율 0.956", 27, (220, 225, 235)),
        ("· @0.3 (이 그림 ⑤): 오탐 734칸 (-77%)", 27, (220, 225, 235)),
        ("   재현율 0.824, IoU 0.457", 27, (220, 225, 235)),
        ("· @0.05 (Lee 고정값): 오탐 1,066칸 (-67%)", 27, (255, 230, 120)),
        ("   재현율 0.902 — ⑤보다 빨강이 조금 더 남음", 25, (255, 230, 120)),
        ("   (서버 수집 중이라 @0.05 그림은 미생성)", 25, (255, 230, 120)),
    ] + GUIDE_TAIL
    make_sheet(tiles, "9프레임 합산 기준 (frame 30~110)", lines,
               args.out, FOOTER + " · 기존 결과 이미지 재합성")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("server")
    s.add_argument("--data-dir", default="~/carla-work/busy13-data/async-default")
    s.add_argument("--out", required=True)
    s.add_argument("--checkpoint", default="~/carla-work/sam2.1-weights/sam2.1_hiera_small.pt")
    s.add_argument("--dino-weights", default="~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth")
    s.add_argument("--da3-model", default="~/carla-work/da3-weights/DA3-BASE")
    s.set_defaults(fn=run_server)
    c = sub.add_parser("compose")
    c.add_argument("--src", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(fn=compose)
    e = sub.add_parser("compose-existing")
    e.add_argument("--results-dir", default="results")
    e.add_argument("--out", required=True)
    e.set_defaults(fn=compose_existing)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
