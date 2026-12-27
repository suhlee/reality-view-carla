#!/usr/bin/env python3
"""B안 종료 판정 PPT 제작 (NuRec/VGGT 요약과 같은 다크 스타일, 서버명 없음)."""
import os, shutil, subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = os.path.expanduser("~/workspace/projects/reality-view-carla/results")
OUT = os.path.join(ROOT, "2026-12-27_b_termination")
BOOST = os.path.join(ROOT, "2026-12-27_sub2_b_boost")
PIN = os.path.join(ROOT, "2026-12-27_b_pinhole")
os.makedirs(OUT, exist_ok=True)

# 폰트
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = "Noto Sans CJK KR"
plt.rcParams["axes.unicode_minus"] = False
FONT = "Noto Sans CJK KR"

BG = RGBColor(0x0E, 0x16, 0x26)
CARD = RGBColor(0x1A, 0x27, 0x3D)
WHITE = RGBColor(0xF2, 0xF5, 0xFA)
MUTED = RGBColor(0xA9, 0xB8, 0xCC)
CYAN = RGBColor(0x38, 0xBD, 0xF8)
ORANGE = RGBColor(0xFB, 0x92, 0x3C)
GREEN = RGBColor(0x34, 0xD3, 0x99)
RED = RGBColor(0xF8, 0x71, 0x71)
YELLOW = RGBColor(0xFB, 0xBF, 0x24)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5


def slide(title=None, kicker=None):
    s = prs.slides.add_slide(BLANK)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = BG; bg.line.fill.background()
    bg.shadow.inherit = False
    if kicker:
        tb = s.shapes.add_textbox(Inches(0.6), Inches(0.32), Inches(12), Inches(0.4))
        p = tb.text_frame.paragraphs[0]; p.text = kicker
        p.font.size = Pt(13); p.font.color.rgb = CYAN; p.font.name = FONT; p.font.bold = True; p.alignment = PP_ALIGN.LEFT
    if title:
        tb = s.shapes.add_textbox(Inches(0.6), Inches(0.68), Inches(12.1), Inches(0.85))
        tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.text = title
        p.font.size = Pt(32); p.font.color.rgb = WHITE; p.font.name = FONT; p.font.bold = True
    # footer
    tb = s.shapes.add_textbox(Inches(0.6), Inches(7.08), Inches(12), Inches(0.3))
    p = tb.text_frame.paragraphs[0]
    p.text = "리얼리티뷰 · 깊이센서 조건 (어안 4대 + 깊이센서, 의미 정답 없음) · 대표15 SSIM 기준"
    p.font.size = Pt(10.5); p.font.color.rgb = MUTED; p.font.name = FONT
    return s


def text(s, x, y, w, h, body, size=17, color=WHITE, bold=False, align=PP_ALIGN.LEFT, spacing=1.15):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    lines = body.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ln; p.font.size = Pt(size); p.font.color.rgb = color
        p.font.name = FONT; p.font.bold = bold; p.alignment = align
        p.line_spacing = spacing; p.space_after = Pt(4)
    return tb


def card(s, x, y, w, h, fill=CARD):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill; sh.line.fill.background()
    sh.shadow.inherit = False
    try: sh.adjustments[0] = 0.06
    except Exception: pass
    return sh


def bullets(s, x, y, w, h, items, size=17.5):
    body = "\n".join("•  " + it for it in items)
    return text(s, x, y, w, h, body, size=size, spacing=1.25)


def table(s, x, y, w, rows, col_w, size=14.5, header=True, row_h=0.42):
    shp = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    tbl = shp.table
    total = sum(col_w)
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(w * cw / total)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.text = str(val)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_left = Inches(0.08); c.margin_right = Inches(0.05)
            c.margin_top = Inches(0.01); c.margin_bottom = Inches(0.01)
            c.fill.solid()
            c.fill.fore_color.rgb = RGBColor(0x24, 0x3A, 0x5C) if (header and i == 0) else (CARD if i % 2 else RGBColor(0x14, 0x20, 0x34))
            for p in c.text_frame.paragraphs:
                p.font.size = Pt(size); p.font.name = FONT
                p.font.color.rgb = CYAN if (header and i == 0) else WHITE
                p.font.bold = (header and i == 0)
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
    return shp


def crop(src, dst, box):
    im = Image.open(src)
    im.crop(box).save(dst, quality=90)
    return dst


# ---------- 차트 ----------
def chart_arms():
    labels = ["기준\n(윤곽만)", "색 윤곽", "깊이 윤곽", "의미 윤곽", "데이터 확장"]
    vals = [0.4417, 0.4532, 0.4478, 0.4448, 0.4409]
    colors = ["#94a3b8", "#38bdf8", "#34d399", "#fbbf24", "#fb923c"]
    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=200)
    fig.patch.set_facecolor("#0e1626"); ax.set_facecolor("#0e1626")
    bars = ax.bar(labels, vals, color=colors, width=0.58)
    ax.axhline(0.4383, color="#f87171", ls="--", lw=1.6)
    ax.text(4.45, 0.4395, "게이트선 0.4383", color="#f87171", fontsize=11, ha="right")
    ax.set_ylim(0.40, 0.47); ax.set_ylabel("대표15 SSIM", color="#f2f5fa", fontsize=12)
    ax.tick_params(colors="#f2f5fa", labelsize=12)
    for sp in ax.spines.values(): sp.set_color("#334155")
    ax.grid(axis="y", color="#1e293b", lw=0.7); ax.set_axisbelow(True)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.0012, f"{v:.4f}", ha="center", color="#f2f5fa", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p = os.path.join(OUT, "chart_arms.png"); plt.savefig(p, facecolor=fig.get_facecolor()); plt.close()
    return p


def chart_seeds():
    seeds = ["씨앗 0", "씨앗 1", "씨앗 2"]
    vals = [0.4532, 0.4285, 0.4304]
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200)
    fig.patch.set_facecolor("#0e1626"); ax.set_facecolor("#0e1626")
    bars = ax.bar(seeds, vals, color=["#38bdf8", "#64748b", "#64748b"], width=0.5)
    ax.axhline(0.4383, color="#f87171", ls="--", lw=1.6)
    ax.text(2.45, 0.4395, "게이트선 0.4383", color="#f87171", fontsize=11, ha="right")
    ax.axhline(0.4374, color="#fbbf24", ls=":", lw=1.6)
    ax.text(2.45, 0.4345, "평균 0.4374", color="#fbbf24", fontsize=11, ha="right")
    ax.set_ylim(0.40, 0.47); ax.set_ylabel("대표15 SSIM (색 윤곽)", color="#f2f5fa", fontsize=12)
    ax.tick_params(colors="#f2f5fa", labelsize=12)
    for sp in ax.spines.values(): sp.set_color("#334155")
    ax.grid(axis="y", color="#1e293b", lw=0.7); ax.set_axisbelow(True)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.0012, f"{v:.4f}", ha="center", color="#f2f5fa", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p = os.path.join(OUT, "chart_seeds.png"); plt.savefig(p, facecolor=fig.get_facecolor()); plt.close()
    return p


def chart_gap():
    labels = ["B안 기준", "B안 최고\n(씨앗 0)", "B안 평균\n(씨앗 3개)", "기하 본체\n(G안 계열)"]
    vals = [0.4283, 0.4532, 0.4374, 0.6240]
    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=200)
    fig.patch.set_facecolor("#0e1626"); ax.set_facecolor("#0e1626")
    bars = ax.bar(labels, vals, color=["#94a3b8", "#38bdf8", "#64748b", "#34d399"], width=0.55)
    ax.set_ylim(0, 0.70); ax.set_ylabel("대표15 SSIM", color="#f2f5fa", fontsize=12)
    ax.tick_params(colors="#f2f5fa", labelsize=12)
    for sp in ax.spines.values(): sp.set_color("#334155")
    ax.grid(axis="y", color="#1e293b", lw=0.7); ax.set_axisbelow(True)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.012, f"{v:.4f}", ha="center", color="#f2f5fa", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p = os.path.join(OUT, "chart_gap.png"); plt.savefig(p, facecolor=fig.get_facecolor()); plt.close()
    return p


arms_png = chart_arms(); seeds_png = chart_seeds(); gap_png = chart_gap()

# 이미지 크롭 (세로로 긴 비교 사진에서 위쪽 행들)
cmp_boost = crop(os.path.join(BOOST, "compare_b_boost.jpg"), os.path.join(OUT, "crop_compare_b_boost.jpg"), (0, 0, 1920, 1440))
cmp_seeds = crop(os.path.join(BOOST, "compare_seeds.jpg"), os.path.join(OUT, "crop_compare_seeds.jpg"), (0, 0, 1920, 1440))
cmp_cond = crop(os.path.join(BOOST, "compare_conditions.jpg"), os.path.join(OUT, "crop_compare_conditions.jpg"), (0, 0, 1920, 1080))

# 영상 포스터
def poster(video, name):
    p = os.path.join(OUT, name)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "2", "-i", video, "-frames:v", "1", p], check=True)
    return p

vid_color = os.path.join(BOOST, "gt_vs_b_boost_color_disp50.mp4")
vid_base = os.path.join(BOOST, "gt_vs_b_boost_base_disp50.mp4")
post_color = poster(vid_color, "poster_color.jpg")
post_base = poster(vid_base, "poster_base.jpg")

# ---------- 1 표지 ----------
s = slide()
text(s, 0.6, 0.7, 12, 0.5, "리얼리티뷰 · 깊이센서 재실험", size=15, color=CYAN, bold=True)
text(s, 0.6, 1.35, 12.1, 1.6, "B안 종료 판정", size=54, bold=True)
text(s, 0.6, 2.55, 12.1, 1.0, "윤곽 조건 생성(SDXL) — 추가 보강 없이 종료", size=24, color=MUTED)
card(s, 0.6, 3.85, 3.9, 1.85)
text(s, 0.9, 4.05, 3.4, 1.5, "최고 기록 (씨앗 0)\n0.4532", size=20, color=CYAN, bold=True)
card(s, 4.75, 3.85, 3.9, 1.85)
text(s, 5.05, 4.05, 3.4, 1.5, "씨앗 3개 평균\n0.4374", size=20, color=YELLOW, bold=True)
card(s, 8.9, 3.85, 3.85, 1.85)
text(s, 9.2, 4.05, 3.4, 1.5, "게이트선\n0.4383", size=20, color=RED, bold=True)
text(s, 0.6, 6.0, 12.1, 0.9,
     "색 윤곽이 한 번은 게이트를 넘었지만, 씨앗을 바꾸면 평균이 게이트 아래로 떨어집니다.\n잔여 깊이·의미 윤곽 실험을 마친 뒤 종료를 확정하고, B안은 다시 열지 않습니다.",
     size=17, color=MUTED)

# ---------- 2 B안이란 ----------
s = slide("B안은 무엇이었나", "대안 소개")
steps = [("어안 4대\n+ 깊이센서", CYAN), ("위에서 본\n윤곽 그림", GREEN), ("윤곽을 읽는\n부품 (ControlNet)", YELLOW),
         ("SDXL 생성\n(뒤에서 본 화면)", ORANGE), ("최종 화면", WHITE)]
for i, (label, col) in enumerate(steps):
    x = 0.6 + i * 2.52
    card(s, x, 2.0, 2.25, 1.7)
    text(s, x + 0.15, 2.35, 1.95, 1.1, label, size=17, color=col, bold=True, align=PP_ALIGN.CENTER)
    if i < 4:
        text(s, x + 2.22, 2.65, 0.35, 0.5, "›", size=28, color=MUTED, align=PP_ALIGN.CENTER)
bullets(s, 0.6, 4.15, 12.1, 2.6, [
    "기하로 직접 그리는 방식과 달리, 윤곽선만 주고 생성 모델이 화면을 상상해서 그립니다.",
    "장점: 구멍이 없고 사진처럼 부드럽게 나옵니다.  단점: 도로 배치·차량 위치를 틀리게 상상할 수 있습니다.",
    "핵심 질문은 하나였습니다 — 조건(윤곽)을 실제로 얼마나 쓰는가.",
], size=18)

# ---------- 3 해본 것 ----------
s = slide("지금까지 해본 것", "실험 이력")
rows = [
    ["단계", "내용", "대표15 SSIM", "판정"],
    ["기준", "윤곽만 조건 (깊이센서 조건)", "0.4283", "기준값"],
    ["부품 비교", "핀홀 입력 · ControlNet / Adapter / Union", "0.4291 / 0.4087 / 0.3976", "ControlNet 유지"],
    ["색 조건", "윤곽에 색 추가 (작은 추가 학습)", "0.4115", "기각"],
    ["전체학습 궁합", "본체까지 학습 + 가이던스 7→2", "0.4458", "게이트 통과, 검증 필요"],
    ["보강 4종", "색 · 깊이 · 의미 윤곽, 데이터 확장", "최고 0.4532 (씨앗 0)", "씨앗 검증에서 무너짐"],
]
table(s, 0.6, 1.85, 12.13, rows, [2.2, 5.2, 3.0, 2.4], size=15.5, row_h=0.62)
text(s, 0.6, 5.95, 12.1, 0.9,
     "부품 교체, 색 추가, 전체학습, 조건 종류 변경까지 — 바꿀 수 있는 축은 대부분 바꿔봤습니다.",
     size=17, color=MUTED)

# ---------- 4 보강 4종 표 ----------
s = slide("마지막 보강 4종 결과", "최종 검증")
rows = [
    ["팔 (한 가지만 변경)", "SSIM", "기준 대비", "표시50", "조건 기여"],
    ["기준 (윤곽만, 재학습)", "0.4417", "—", "0.3757", "+0.0073"],
    ["색 윤곽", "0.4532", "+0.0115", "0.3898", "+0.0087"],
    ["깊이 윤곽", "0.4478", "+0.0061", "0.3806", "+0.0060"],
    ["의미 윤곽", "0.4448", "+0.0031", "0.3831", "+0.0132"],
    ["데이터 확장 (501쌍)", "0.4409", "−0.0008", "0.3846", "+0.0149"],
]
table(s, 0.6, 1.85, 12.13, rows, [4.2, 1.8, 1.8, 1.8, 2.0], size=16, row_h=0.6)
bullets(s, 0.6, 5.6, 12.1, 1.3, [
    "씨앗 0에서는 색·깊이·의미 모두 기준보다 높았습니다.",
    "조건 기여(조건을 끈 대조와의 차이)는 전 팔 +0.006~+0.015로 작습니다 — 조건을 실제로 쓰는 정도가 병목입니다.",
], size=17)

# ---------- 5 차트 ----------
s = slide("보강 4종 — 한눈에", "최종 검증")
s.shapes.add_picture(arms_png, Inches(1.65), Inches(1.65), height=Inches(4.6))
text(s, 0.6, 6.55, 12.1, 0.5, "전 팔이 게이트선을 넘지만, 기준 재학습 자체도 이미 넘은 상태라 차이와 씨앗 흔들림으로 판정해야 합니다.",
     size=15.5, color=MUTED, align=PP_ALIGN.CENTER)

# ---------- 6 사진 ----------
s = slide("사진으로 본 보강 결과", "최종 검증")
s.shapes.add_picture(cmp_boost, Inches(2.55), Inches(1.65), height=Inches(4.95))
text(s, 0.6, 6.7, 12.1, 0.45, "정답의 교차로 격자·옆 차량·곡선 도로 배치를 재현하지 못하고 일반 직선 도로를 그립니다.",
     size=15.5, color=MUTED, align=PP_ALIGN.CENTER)

# ---------- 7 씨앗 검증 ----------
s = slide("씨앗 검증 — 우위가 무너졌습니다", "종료 근거 ①")
s.shapes.add_picture(seeds_png, Inches(0.6), Inches(1.75), width=Inches(7.6))
card(s, 8.55, 1.85, 4.2, 4.4)
text(s, 8.9, 2.1, 3.6, 4.0,
     "씨앗 = 학습 시작점의\n무작위값\n\n평균 0.4374 ± 0.0137\n흔들림 범위 0.0247\n\n게이트 폭(+0.01)보다\n흔들림이 2.5배 큽니다.\n\n씨앗 1·2에서는 조건 기여가\n사실상 0입니다.",
     size=17, color=WHITE)

# ---------- 8 씨앗 사진 ----------
s = slide("씨앗별 사진 비교", "종료 근거 ①")
s.shapes.add_picture(cmp_seeds, Inches(2.55), Inches(1.65), height=Inches(4.95))
text(s, 0.6, 6.7, 12.1, 0.45, "같은 방법, 같은 데이터 — 시작점만 바꿨는데 결과가 달라집니다. 방법의 우위와 운을 분리할 수 없습니다.",
     size=15.5, color=MUTED, align=PP_ALIGN.CENTER)

# ---------- 9 격차 ----------
s = slide("기하 본체와의 격차", "종료 근거 ②")
s.shapes.add_picture(gap_png, Inches(1.65), Inches(1.65), height=Inches(4.55))
text(s, 0.6, 6.45, 12.1, 0.6,
     "B안 최고 기록조차 기하 본체 0.6240보다 0.17 낮습니다. 보강 폭(+0.01 수준)으로는 좁힐 수 없는 격차입니다.",
     size=16, color=MUTED, align=PP_ALIGN.CENTER)

# ---------- 10 왜 종료인가 ----------
s = slide("왜 종료인가", "판정 이유")
items = [
    ("1. 씨앗 운과 분리 안 됨", "최고 팔 평균 0.4374로 게이트 아래. 채택 근거가 없습니다."),
    ("2. 조건을 실제로 안 씀", "조건 기여 +0.006~+0.015. 윤곽을 줘도 배치를 틀리게 상상합니다."),
    ("3. 격차가 너무 큼", "기하 본체 0.6240 대비 −0.17. 미세 보강으로 뒤집힐 수준이 아닙니다."),
    ("4. 바꿀 축을 다 바꿔봄", "부품 3종, 색·깊이·의미 조건, 데이터 확장, 전체학습, 가이던스까지 검증 완료."),
]
for i, (t, d) in enumerate(items):
    y = 1.8 + i * 1.22
    card(s, 0.6, y, 12.13, 1.02)
    text(s, 0.95, y + 0.14, 11.5, 0.45, t, size=19, color=CYAN, bold=True)
    text(s, 0.95, y + 0.55, 11.5, 0.45, d, size=16, color=MUTED)

# ---------- 11 영상 ----------
s = slide("영상 — 기준 vs 색 윤곽 (연속 50프레임)", "표시50")
s.shapes.add_movie(vid_base, Inches(0.6), Inches(2.0), Inches(5.95), Inches(1.67),
                   poster_frame_image=post_base, mime_type="video/mp4")
s.shapes.add_movie(vid_color, Inches(6.8), Inches(2.0), Inches(5.95), Inches(1.67),
                   poster_frame_image=post_color, mime_type="video/mp4")
text(s, 0.6, 3.8, 5.95, 0.4, "기준 (윤곽만) — 표시50 0.3757", size=15, color=MUTED, align=PP_ALIGN.CENTER)
text(s, 6.8, 3.8, 5.95, 0.4, "색 윤곽 (씨앗 0) — 표시50 0.3898", size=15, color=MUTED, align=PP_ALIGN.CENTER)
bullets(s, 0.6, 4.6, 12.1, 2.0, [
    "왼쪽이 정답, 오른쪽이 생성 결과입니다. 도로 폭과 차선 배치가 정답과 어긋나는 구간이 반복됩니다.",
    "연속 구간 점수도 씨앗 1·2에서는 0.3673 / 0.3617로 떨어집니다.",
], size=17)

# ---------- 12 최종 판정 ----------
s = slide("최종 판정", "B안 종료")
card(s, 0.6, 1.8, 12.13, 1.5, fill=RGBColor(0x3B, 0x1D, 0x24))
text(s, 0.95, 2.0, 11.5, 1.2, "B안 추가 보강 종료 — 채택 팔 없음", size=26, color=RED, bold=True)
bullets(s, 0.6, 3.7, 12.1, 3.0, [
    "잔여 깊이·의미 윤곽 실험은 중단 없이 마치고, 결과를 종료 판정에 보충 기록합니다.",
    "그 결과가 나와도 B안은 다시 열지 않습니다. 재개는 별도 결정이 있을 때만 합니다.",
    "자원은 C안(학습 조건 인코더) · F안(기하 고정 + 빈 곳만 생성) · G안(기하 본체 개선)에 집중합니다.",
    "남긴 것: 최고 체크포인트와 전 실험 기록·사진·영상은 보존됩니다.",
], size=18)

pptx_path = os.path.join(OUT, "b-summary.pptx")
prs.save(pptx_path)
print("saved", pptx_path, len(prs.slides.__iter__.__self__._sldIdLst), "slides")

# 미디어 사본
for src in [os.path.join(BOOST, "compare_b_boost.jpg"), os.path.join(BOOST, "compare_seeds.jpg"),
            os.path.join(BOOST, "compare_conditions.jpg"), vid_color, vid_base,
            os.path.join(BOOST, "gt_vs_b_boost_depth_disp50.mp4"),
            os.path.join(BOOST, "gt_vs_b_boost_semantic_disp50.mp4"),
            os.path.join(BOOST, "gt_vs_b_boost_expand_disp50.mp4")]:
    shutil.copy(src, os.path.join(OUT, os.path.basename(src)))
print("media copied")
