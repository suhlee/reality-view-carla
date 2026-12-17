#!/usr/bin/env python3
"""bev_depth_empty 결과 그림 합성 (로컬, GPU 불필요).

입력: results/2026-12-17_bev_depth_empty/server/{metrics.json,masks.npz,
bev_body.png,pca_sigma010_fill.png}
출력: 같은 폴더 상위 bev_depth_metrics.png, a_bev_compare_frame_000070_fill.jpg
"""

import json
import os

import numpy as np
from PIL import Image, ImageDraw

from a_bev_render import ego_outline, font, make_sheet, overlay

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "results", "2026-12-17_bev_depth_empty")
LABELS = {"point": "point\n(한 점)", "sigma005": "σ=0.05\n(좁게)",
          "sigma010": "σ=0.10\n(기존)", "sigma020": "σ=0.20\n(넓게)",
          "sigma010_fill": "σ=0.10+채움\n(빈 셀 1칸)"}


def chart(metrics, out_path):
    names = list(LABELS)
    series = [
        ("BEV 커버리지 (빈 셀 아님 비율)", (70, 110, 180),
         lambda e: e["coverage_mean"]["bev_coverage_pct"] / 100),
        ("게이팅 IoU (자기 커버리지 분모)", (240, 140, 40),
         lambda e: e["counts"]["own_gated@0.05"]["iou"]),
        ("게이팅 IoU (전체 라벨 분모)", (70, 170, 90),
         lambda e: e["counts"]["all_gated@0.05"]["iou"]),
        ("게이팅+점수채움 IoU (전체 분모)", (180, 80, 160),
         lambda e: e["counts"]["all_gated_fillscore@0.05"]["iou"]),
    ]
    W, H = 1500, 820
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((30, 20), "깊이 분포 폭·빈 셀 채움 후보 비교 (busy13 9프레임, SAM 게이팅 @0.05)",
           font=font(34), fill=(0, 0, 0))
    for j, (label, color, _f) in enumerate(series):
        x = 30 + (j % 2) * 740
        y = 78 + (j // 2) * 40
        d.rectangle([x, y, x + 26, y + 26], fill=color)
        d.text((x + 34, y - 2), label, font=font(24), fill=(0, 0, 0))
    base_y, top_y = 680, 200
    d.line([60, base_y, W - 40, base_y], fill=(0, 0, 0), width=2)
    group_w = (W - 120) / len(names)
    bw = 52
    for i, name in enumerate(names):
        e = metrics["results"][name]
        x0 = 80 + i * group_w
        for j, (_label, color, f) in enumerate(series):
            v = f(e)
            x = x0 + j * (bw + 6)
            d.rectangle([x, base_y - v * (base_y - top_y), x + bw, base_y],
                        fill=color)
            d.text((x - 2, base_y - v * (base_y - top_y) - 34),
                   f"{v:.2f}", font=font(24), fill=(0, 0, 0))
        for k, line in enumerate(LABELS[name].split("\n")):
            d.text((x0 + 30, base_y + 14 + k * 34), line,
                   font=font(27), fill=(0, 0, 0))
    img.save(out_path)
    print("saved", out_path)


def sheet(metrics, out_path):
    src = os.path.join(BASE, "server")
    bev = np.asarray(Image.open(os.path.join(src, "bev_body.png"))
                     .convert("RGB"))
    pca = np.asarray(Image.open(
        os.path.join(src, "pca_sigma010_fill.png")).convert("RGB"))
    masks = np.load(os.path.join(src, "masks.npz"))
    panel = 600
    bev600 = np.asarray(Image.fromarray(bev).resize(
        (panel, panel), Image.LANCZOS))
    pca600 = ego_outline(np.asarray(Image.fromarray(pca).resize(
        (panel, panel), Image.NEAREST)))
    red, green = (255, 45, 45), (40, 230, 90)
    base = metrics["results"]["sigma010"]["counts"]
    fill = metrics["results"]["sigma010_fill"]["counts"]
    cov_b = metrics["results"]["sigma010"]["coverage_mean"]
    cov_f = metrics["results"]["sigma010_fill"]["coverage_mean"]
    tiles = [
        ("① 실제 BEV 화면", "어안 4대를 위에서 본 지도로 편 화면", bev600),
        ("② DINO 특징 BEV (빈 셀 채움 후)", "비슷한 색 = 모델이 비슷하게 본 영역",
         pca600),
        ("③ 정답(GT) 차량 위치", "초록 = 실제 차량이 있는 칸",
         overlay(bev600, masks["gt_vehicle"], green)),
        ("④ 차량 예측 (채움 후, 게이팅 전)", "빨강 = 차량으로 예측한 칸",
         overlay(bev600, masks["pred_sigma010_fill"], red)),
        ("⑤ SAM 게이팅 후 (@0.05, 점수 채움)", "객체가 있는 곳만 남긴 빨강",
         overlay(bev600, masks["gated_fill_sigma010_fill"], red)),
    ]
    lines = [
        ("빈 셀 채움 효과 (9프레임 합산)", 30, (255, 255, 255)),
        ("", 14, (255, 255, 255)),
        (f"· BEV 커버리지 {cov_b['bev_coverage_pct']:.0f}% → "
         f"{cov_f['bev_coverage_pct']:.0f}%", 27, (220, 225, 235)),
        (f"  (빈 셀 {cov_b['empty_pct']:.0f}% → {cov_f['empty_pct']:.0f}%)",
         27, (220, 225, 235)),
        (f"· 전체 분모 게이팅 IoU {base['all_gated@0.05']['iou']:.3f} → "
         f"{fill['all_gated_fillscore@0.05']['iou']:.3f}",
         27, (220, 225, 235)),
        (f"· 전체 분모 재현율 {base['all_gated@0.05']['recall']:.3f} → "
         f"{fill['all_gated_fillscore@0.05']['recall']:.3f}",
         27, (220, 225, 235)),
        ("", 14, (255, 255, 255)),
        ("주의: 채움은 이웃 특징 복사라", 25, (255, 205, 130)),
        ("새 관측이 아닙니다. 멀리 떨어진", 25, (255, 205, 130)),
        ("빈 영역은 여전히 비어 있습니다.", 25, (255, 205, 130)),
    ]
    make_sheet(tiles, "σ=0.10 + 빈 셀 1칸 채움 (frame_000070)", lines,
               out_path,
               "DINOv2 ViT-S/14 + DA3 깊이 LSS BEV · SAM2.1 게이팅 @0.05 · "
               "전체 분모 = 라벨 있는 모든 차량 셀")


if __name__ == "__main__":
    with open(os.path.join(BASE, "server", "metrics.json")) as f:
        m = json.load(f)
    chart(m, os.path.join(BASE, "bev_depth_metrics.png"))
    sheet(m, os.path.join(BASE, "a_bev_compare_frame_000070_fill.jpg"))
