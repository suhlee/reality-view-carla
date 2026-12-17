#!/usr/bin/env python3
"""pinhole8_revalidate 결과 그림 합성 (로컬, GPU 불필요)."""

import json
import os

import numpy as np
from PIL import Image, ImageDraw

from a_bev_render import font, overlay

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "results", "2026-12-17_pinhole8_revalidate")
CONDS = [("town12_clear", "Town12 맑음"),
         ("town15_rain", "Town15 비")]
RIGS = [("fisheye4", "어안4"), ("pin8", "핀홀8")]


def gated(metrics, cond, rig):
    return metrics["conditions"][cond][rig]["variants"]["sigma010_fill"]


def chart(metrics, out_path):
    series = [
        ("게이팅 IoU 전체 분모", (70, 170, 90),
         lambda e: e["counts"]["all_gated@0.05"]["iou"]),
        ("precision", (240, 140, 40),
         lambda e: e["counts"]["all_gated@0.05"]["precision"]),
        ("재현율", (160, 90, 200),
         lambda e: e["counts"]["all_gated@0.05"]["recall"]),
        ("BEV 커버리지", (70, 110, 180),
         lambda e: e["coverage_mean"]["bev_coverage_pct"] / 100),
        ("근거리 0-3m 커버리지", (120, 180, 220),
         lambda e: e["near_mean"]["near_0_3m_coverage_pct"] / 100),
    ]
    groups = [(c, r) for c, _ in CONDS for r, _ in RIGS]
    W, H = 1700, 900
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((30, 20), "핀홀8 재검증 — 다른 맵·날씨에서 어안4 vs 핀홀8 "
                     "(빈 셀 채움 + SAM 게이팅 @0.05)",
           font=font(32), fill=(0, 0, 0))
    for j, (label, color, _f) in enumerate(series):
        x = 30 + (j % 3) * 560
        y = 78 + (j // 3) * 40
        d.rectangle([x, y, x + 26, y + 26], fill=color)
        d.text((x + 34, y - 2), label, font=font(24), fill=(0, 0, 0))
    base_y, top_y = 740, 230
    d.line([60, base_y, W - 40, base_y], fill=(0, 0, 0), width=2)
    group_w = (W - 120) / len(groups)
    bw = 52
    cond_label = dict(CONDS)
    rig_label = dict(RIGS)
    for i, (cond, rig) in enumerate(groups):
        e = gated(metrics, cond, rig)
        x0 = 80 + i * group_w
        for j, (_l, color, f) in enumerate(series):
            v = f(e)
            x = x0 + j * (bw + 6)
            d.rectangle([x, base_y - v * (base_y - top_y), x + bw, base_y],
                        fill=color)
            d.text((x - 2, base_y - v * (base_y - top_y) - 34),
                   f"{v:.2f}", font=font(24), fill=(0, 0, 0))
        d.text((x0 + 30, base_y + 14),
               f"{cond_label[cond]} {rig_label[rig]}",
               font=font(27), fill=(0, 0, 0))
        n = len(metrics["conditions"][cond]["frames"])
        d.text((x0 + 30, base_y + 50), f"({n}프레임)",
               font=font(23), fill=(90, 90, 90))
    img.save(out_path)
    print("saved", out_path)


def sheet(metrics, cond, out_path):
    src = os.path.join(BASE, "server")
    bev = np.asarray(Image.open(os.path.join(
        src, f"{cond}_bev_body.jpg")).convert("RGB"))
    masks = np.load(os.path.join(src, f"{cond}_masks.npz"))
    panel = 600
    bev600 = np.asarray(Image.fromarray(bev).resize(
        (panel, panel), Image.LANCZOS))
    red, green = (255, 45, 45), (40, 230, 90)

    def view(name):
        im = Image.open(os.path.join(src, name)).convert("RGB")
        return np.asarray(im.resize((panel, panel * 9 // 16), Image.LANCZOS))

    fish = gated(metrics, cond, "fisheye4")
    pin8 = gated(metrics, cond, "pin8")
    frame = metrics["conditions"][cond]["representative_frame"]
    cond_name = dict(CONDS)[cond]
    tiles = [
        ("① 어안 front (190°)", "한 대로 전방+측면+근거리까지",
         view(f"{cond}_view_fisheye_front.jpg")),
        ("② 핀홀8 front (120°)", "왜곡 적고 선명, 화각은 좁음",
         view(f"{cond}_view_pin8_front.jpg")),
        ("③ 핀홀8 대각선 (45°)", "어안에는 없는 전용 카메라",
         view(f"{cond}_view_pin8_diag.jpg")),
        ("④ 정답(GT) 차량 위치", f"초록 = 실제 차량 칸 (frame_{frame:06d})",
         overlay(bev600, masks["gt_vehicle_fisheye4"], green)),
        ("⑤ 어안4 게이팅 후 (채움)", "빨강 = 차량 예측 (SAM @0.05)",
         overlay(bev600, masks["gated_fisheye4_sigma010_fill"], red)),
        ("⑥ 핀홀8 게이팅 후 (채움)", "빨강 = 차량 예측 (SAM @0.05)",
         overlay(bev600, masks["gated_pin8_sigma010_fill"], red)),
    ]
    norm = []
    for title, sub, im in tiles:
        if im.shape[0] != panel:
            canvas = np.zeros((panel, panel, 3), dtype=np.uint8)
            y0 = (panel - im.shape[0]) // 2
            canvas[y0:y0 + im.shape[0]] = im
            im = canvas
        norm.append((title, sub, im))
    cols, rows, gap, title_h, header_h, footer_h = 3, 2, 14, 92, 96, 54
    W = cols * panel + (cols + 1) * gap
    H = header_h + rows * (title_h + panel) + (rows + 1) * gap + footer_h
    sheet_img = Image.new("RGB", (W, H), (18, 18, 22))
    d = ImageDraw.Draw(sheet_img)
    d.text((gap + 4, 18),
           f"핀홀8 재검증 {cond_name} — 카메라 뷰와 BEV 차량 예측 "
           f"(frame_{frame:06d})",
           font=font(40), fill=(255, 255, 255))
    d.text((gap + 4, 68),
           f"조건 전체 분모 게이팅 IoU 어안4 "
           f"{fish['counts']['all_gated@0.05']['iou']:.3f} vs 핀홀8 "
           f"{pin8['counts']['all_gated@0.05']['iou']:.3f} · 커버리지 어안4 "
           f"{fish['coverage_mean']['bev_coverage_pct']:.0f}% vs 핀홀8 "
           f"{pin8['coverage_mean']['bev_coverage_pct']:.0f}% (채움 후)",
           font=font(24), fill=(190, 195, 205))
    for i, (title, sub, im) in enumerate(norm):
        x = gap + (i % cols) * (panel + gap)
        y = header_h + gap + (i // cols) * (title_h + panel + gap)
        d.text((x + 2, y), title, font=font(36), fill=(255, 230, 120))
        d.text((x + 2, y + 50), sub, font=font(23), fill=(200, 205, 215))
        sheet_img.paste(Image.fromarray(im), (x, y + title_h))
        d.rectangle([x, y + title_h, x + panel - 1, y + title_h + panel - 1],
                    outline=(90, 95, 105), width=2)
    d.text((gap + 4, H - footer_h + 12),
           "같은 장면·같은 파이프라인(DINOv2 ViT-S + DA3 + LSS BEV + "
           "빈 셀 채움 + SAM 게이팅 @0.05) · 위쪽이 전방 · 한 칸 0.25m",
           font=font(22), fill=(150, 155, 165))
    sheet_img.save(out_path, quality=92)
    print("saved", out_path, sheet_img.size)


if __name__ == "__main__":
    with open(os.path.join(BASE, "server", "metrics.json")) as f:
        m = json.load(f)
    chart(m, os.path.join(BASE, "pinhole8_revalidate_metrics.png"))
    for cond, _ in CONDS:
        sheet(m, cond, os.path.join(BASE, f"{cond}_compare.jpg"))
