#!/usr/bin/env python3
"""pinhole_bev 결과 그림 합성 (로컬, GPU 불필요)."""

import json
import os

import numpy as np
from PIL import Image, ImageDraw

from a_bev_render import font, overlay

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "results", "2026-12-17_pinhole_vs_fisheye")
RIGS = [("fisheye4", "어안 4대 190°\n(12뷰 펼침)"),
        ("pin8", "핀홀 8대 120°\n(전방위)"),
        ("pin6", "핀홀 6대 140°"),
        ("pin4", "핀홀 4대 140°")]


def chart(metrics, out_path):
    series = [
        ("BEV 커버리지 (채움 후)", (70, 110, 180),
         lambda e: e["variants"]["sigma010_fill"]["coverage_mean"]
         ["bev_coverage_pct"] / 100),
        ("근거리 0-3m 커버리지 (채움 후)", (120, 180, 220),
         lambda e: e["variants"]["sigma010_fill"]["near_mean"]
         ["near_0_3m_coverage_pct"] / 100),
        ("게이팅 IoU 전체 분모 (채움 후)", (70, 170, 90),
         lambda e: e["variants"]["sigma010_fill"]["counts"]
         ["all_gated@0.05"]["iou"]),
        ("게이팅 IoU 전체 분모 (채움 전)", (240, 140, 40),
         lambda e: e["variants"]["sigma010"]["counts"]
         ["all_gated@0.05"]["iou"]),
    ]
    W, H = 1500, 840
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((30, 20), "어안 4대 vs 핀홀 8/6/4대 BEV 비교 (같은 장면 9프레임, SAM 게이팅 @0.05)",
           font=font(33), fill=(0, 0, 0))
    for j, (label, color, _f) in enumerate(series):
        x = 30 + (j % 2) * 740
        y = 78 + (j // 2) * 40
        d.rectangle([x, y, x + 26, y + 26], fill=color)
        d.text((x + 34, y - 2), label, font=font(24), fill=(0, 0, 0))
    base_y, top_y = 690, 210
    d.line([60, base_y, W - 40, base_y], fill=(0, 0, 0), width=2)
    group_w = (W - 120) / len(RIGS)
    bw = 52
    for i, (rig, label) in enumerate(RIGS):
        e = metrics["rigs"][rig]
        x0 = 80 + i * group_w
        for j, (_l, color, f) in enumerate(series):
            v = f(e)
            x = x0 + j * (bw + 6)
            d.rectangle([x, base_y - v * (base_y - top_y), x + bw, base_y],
                        fill=color)
            d.text((x - 2, base_y - v * (base_y - top_y) - 34),
                   f"{v:.2f}", font=font(24), fill=(0, 0, 0))
        for k, line in enumerate(label.split("\n")):
            d.text((x0 + 20, base_y + 14 + k * 34), line,
                   font=font(27), fill=(0, 0, 0))
    img.save(out_path)
    print("saved", out_path)


def sheet(metrics, out_path):
    src = os.path.join(BASE, "server")
    bev = np.asarray(Image.open(os.path.join(src, "bev_body.png"))
                     .convert("RGB"))
    masks = np.load(os.path.join(src, "masks.npz"))
    panel = 600
    bev600 = np.asarray(Image.fromarray(bev).resize(
        (panel, panel), Image.LANCZOS))
    red, green = (255, 45, 45), (40, 230, 90)

    def view(name):
        im = Image.open(os.path.join(src, name)).convert("RGB")
        return np.asarray(im.resize((panel, panel * 9 // 16), Image.LANCZOS))

    fish = metrics["rigs"]["fisheye4"]["variants"]["sigma010_fill"]
    pin8 = metrics["rigs"]["pin8"]["variants"]["sigma010_fill"]
    tiles = [
        ("① 어안 front (190°)", "한 대로 전방+측면+근거리까지", view("view_fisheye_front.jpg")),
        ("② 핀홀8 front (120°)", "왜곡 적고 선명, 화각은 좁음", view("view_pin8_front.jpg")),
        ("③ 핀홀8 대각선 (45°)", "어안에는 없는 전용 카메라", view("view_pin8_diag.jpg")),
        ("④ 정답(GT) 차량 위치", "초록 = 실제 차량 칸 (frame_000070)",
         overlay(bev600, masks["gt_vehicle"], green)),
        ("⑤ 어안4 게이팅 후 (채움)", "빨강 = 차량 예측 (SAM @0.05)",
         overlay(bev600, masks["gated_fisheye4_sigma010_fill"], red)),
        ("⑥ 핀홀8 게이팅 후 (채움)", "빨강 덩어리가 더 좁고 정확",
         overlay(bev600, masks["gated_pin8_sigma010_fill"], red)),
    ]
    # 카메라 뷰 타일은 16:9라 검은 배경에 세로 중앙 배치
    norm = []
    for title, sub, img in tiles:
        if img.shape[0] != panel:
            canvas = np.zeros((panel, panel, 3), dtype=np.uint8)
            y0 = (panel - img.shape[0]) // 2
            canvas[y0:y0 + img.shape[0]] = img
            img = canvas
        norm.append((title, sub, img))
    cols, rows, gap, title_h, header_h, footer_h = 3, 2, 14, 92, 96, 54
    W = cols * panel + (cols + 1) * gap
    H = header_h + rows * (title_h + panel) + (rows + 1) * gap + footer_h
    sheet_img = Image.new("RGB", (W, H), (18, 18, 22))
    d = ImageDraw.Draw(sheet_img)
    d.text((gap + 4, 18), "어안 4대 vs 핀홀 8대 — 카메라 뷰와 BEV 차량 예측 (frame_000070)",
           font=font(40), fill=(255, 255, 255))
    d.text((gap + 4, 68),
           f"9프레임 전체 분모 게이팅 IoU 어안4 {fish['counts']['all_gated@0.05']['iou']:.3f} "
           f"vs 핀홀8 {pin8['counts']['all_gated@0.05']['iou']:.3f} · "
           f"커버리지 어안4 {fish['coverage_mean']['bev_coverage_pct']:.0f}% "
           f"vs 핀홀8 {pin8['coverage_mean']['bev_coverage_pct']:.0f}% (채움 후)",
           font=font(24), fill=(190, 195, 205))
    for i, (title, sub, img) in enumerate(norm):
        x = gap + (i % cols) * (panel + gap)
        y = header_h + gap + (i // cols) * (title_h + panel + gap)
        d.text((x + 2, y), title, font=font(36), fill=(255, 230, 120))
        d.text((x + 2, y + 50), sub, font=font(23), fill=(200, 205, 215))
        sheet_img.paste(Image.fromarray(img), (x, y + title_h))
        d.rectangle([x, y + title_h, x + panel - 1, y + title_h + panel - 1],
                    outline=(90, 95, 105), width=2)
    d.text((gap + 4, H - footer_h + 12),
           "같은 장면·같은 파이프라인(DINOv2 ViT-S + DA3 + LSS BEV + SAM 게이팅 @0.05) · "
           "위쪽이 전방 · 한 칸 0.25m",
           font=font(22), fill=(150, 155, 165))
    sheet_img.save(out_path, quality=92)
    print("saved", out_path, sheet_img.size)


if __name__ == "__main__":
    with open(os.path.join(BASE, "server", "metrics.json")) as f:
        m = json.load(f)
    chart(m, os.path.join(BASE, "pinhole_compare_metrics.png"))
    sheet(m, os.path.join(BASE, "pinhole_vs_fisheye_frame_000070.jpg"))
