#!/usr/bin/env python3
# F안 종료 문서 PPT 생성 (2026-12-28)
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(BASE)
MEDIA = os.path.join(BASE, "media")
FONT = "Noto Sans CJK KR"

NAVY = RGBColor(0x14, 0x2B, 0x4A)
TEAL = RGBColor(0x0E, 0x7C, 0x86)
RED = RGBColor(0xB3, 0x26, 0x1E)
GREEN = RGBColor(0x1E, 0x7A, 0x34)
GRAY = RGBColor(0x44, 0x4A, 0x52)
LIGHT = RGBColor(0xEE, 0xF2, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
AMBER = RGBColor(0x9A, 0x67, 0x00)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = 13.333, 7.5
pageno = [0]

def slide(title, sub=None):
    pageno[0] += 1
    s = prs.slides.add_slide(BLANK)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = WHITE; bg.line.fill.background()
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.92))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    tb = s.shapes.add_textbox(Inches(0.45), Inches(0.10), Inches(11.6), Inches(0.72))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; r = p.add_run(); r.text = title
    r.font.size = Pt(25); r.font.bold = True; r.font.color.rgb = WHITE; r.font.name = FONT
    if sub:
        tb2 = s.shapes.add_textbox(Inches(0.45), Inches(0.98), Inches(12.4), Inches(0.42))
        tf2 = tb2.text_frame; tf2.word_wrap = True
        p2 = tf2.paragraphs[0]; r2 = p2.add_run(); r2.text = sub
        r2.font.size = Pt(13.5); r2.font.color.rgb = TEAL; r2.font.bold = True; r2.font.name = FONT
    ft = s.shapes.add_textbox(Inches(11.9), Inches(7.08), Inches(1.0), Inches(0.3))
    pf = ft.text_frame.paragraphs[0]; pf.alignment = PP_ALIGN.RIGHT
    rf = pf.add_run(); rf.text = str(pageno[0]); rf.font.size = Pt(11); rf.font.color.rgb = GRAY; rf.font.name = FONT
    return s

def bullets(s, items, x=0.55, y=1.55, w=12.2, size=16, gap=7):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(5.4))
    tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        lvl = 0
        if isinstance(it, tuple):
            it, lvl = it
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap); p.level = lvl
        # **bold** parsing
        parts = it.split("**")
        for j, part in enumerate(parts):
            if not part:
                continue
            r = p.add_run(); r.text = ("• " if j == 0 and lvl == 0 else ("– " if j == 0 else "")) + part
            r.font.size = Pt(size - lvl * 1.5); r.font.name = FONT
            r.font.bold = (j % 2 == 1)
            r.font.color.rgb = NAVY if j % 2 == 1 else RGBColor(0x1C, 0x1C, 0x1C)
    return tb

def table(s, rows, x=0.45, y=1.55, w=12.43, colw=None, size=12.5, rowh=0.34, highlight=()):
    n, m = len(rows), len(rows[0])
    shp = s.shapes.add_table(n, m, Inches(x), Inches(y), Inches(w), Inches(rowh * n))
    t = shp.table
    if colw:
        for i, cw in enumerate(colw):
            t.columns[i].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(rowh)
        for j, val in enumerate(row):
            c = t.cell(i, j); c.text = ""
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_left = Inches(0.07); c.margin_right = Inches(0.05)
            c.margin_top = Inches(0.01); c.margin_bottom = Inches(0.01)
            if i == 0:
                c.fill.solid(); c.fill.fore_color.rgb = NAVY
            elif i in highlight:
                c.fill.solid(); c.fill.fore_color.rgb = RGBColor(0xFD, 0xE8, 0xE6)
            elif i % 2 == 0:
                c.fill.solid(); c.fill.fore_color.rgb = LIGHT
            else:
                c.fill.solid(); c.fill.fore_color.rgb = WHITE
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val)
            r.font.size = Pt(size); r.font.name = FONT
            r.font.bold = (i == 0)
            r.font.color.rgb = WHITE if i == 0 else RGBColor(0x1C, 0x1C, 0x1C)
    return shp

def note(s, text, y=6.55, color=RED):
    tb = s.shapes.add_textbox(Inches(0.55), Inches(y), Inches(12.2), Inches(0.55))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; r = p.add_run(); r.text = text
    r.font.size = Pt(14.5); r.font.bold = True; r.font.color.rgb = color; r.font.name = FONT

def picture(s, path, x, y, w, h):
    im = Image.open(path); iw, ih = im.size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    s.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y), Inches(pw), Inches(ph))
    return ph

def caption(s, text, x, y, w):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(0.6))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = text; r.font.size = Pt(12); r.font.color.rgb = GRAY; r.font.name = FONT

# ---------- 차트 준비 ----------
font_manager.fontManager.addfont("/tmp/NotoSansKR-Regular.otf")
plt.rcParams["font.family"] = "Noto Sans CJK KR"
plt.rcParams["axes.unicode_minus"] = False

# 오라클 vs 실현 차트
labels = ["규칙 본체\nSDXL 주 팔", "헤드 본체\nSDXL s0.15", "헤드 본체\n학습복원(메인)", "교정 5팔\n최고 hole_a25",
          "데이터 991장\n최고", "해상도 1920\n채움(씨앗평균)"]
real = [-0.0314, -0.0010, -0.0073, 0.0004, 0.0006, -0.0005]
oracle = [0.0267, 0.0305, 0.0305, 0.0276, 0.0276, 0.0250]
fig, ax = plt.subplots(figsize=(11.6, 4.6), dpi=200)
xs = range(len(labels))
ax.bar([x - 0.2 for x in xs], oracle, width=0.4, color="#0e7c86", label="오라클 상한 (구멍만 정답 채움)")
ax.bar([x + 0.2 for x in xs], real, width=0.4, color="#b3261e", label="실현 ΔSSIM (대표15, 본체 대비)")
ax.axhline(0.01, color="#142b4a", ls="--", lw=1.6)
ax.text(len(labels) - 0.5, 0.0115, "채택 게이트 Δ +0.01", ha="right", fontsize=11, color="#142b4a", weight="bold")
ax.axhline(0, color="black", lw=0.9)
for x, v in zip(xs, real):
    ax.text(x + 0.2, v + (0.0012 if v >= 0 else -0.0028), f"{v:+.4f}", ha="center", fontsize=10.5, weight="bold")
for x, v in zip(xs, oracle):
    ax.text(x - 0.2, v + 0.0012, f"+{v:.4f}", ha="center", fontsize=10.5)
ax.set_xticks(list(xs)); ax.set_xticklabels(labels, fontsize=11)
ax.set_ylabel("ΔSSIM (본체 대비)", fontsize=12)
ax.set_ylim(-0.038, 0.040)
ax.legend(fontsize=11, loc="lower left"); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(BASE, "chart_oracle.png")); plt.close(fig)

# 검증 vs 대표 전이 차트
labels2 = ["메인 학습복원\n구멍만 4000", "서브2 hole_a25", "서브2 holelow\n+시간메모리", "데이터 991장\nhole_a25_big", "해상도 1920\n채움"]
val = [0.0065, 0.0097, 0.0178, 0.0038, 0.0041]
eval15 = [-0.0073, 0.0004, -0.0019, 0.0006, -0.0002]
disp = [-0.0028, -0.0036, -0.0117, -0.0045, -0.0037]
fig, ax = plt.subplots(figsize=(11.6, 4.6), dpi=200)
xs = range(len(labels2))
ax.bar([x - 0.26 for x in xs], val, width=0.26, color="#1e7a34", label="검증(학습 런 held-out) Δ")
ax.bar([x for x in xs], eval15, width=0.26, color="#b3261e", label="대표15(미학습 Town15+비) Δ")
ax.bar([x + 0.26 for x in xs], disp, width=0.26, color="#9a6700", label="표시50 Δ")
ax.axhline(0.01, color="#142b4a", ls="--", lw=1.6)
ax.text(len(labels2) - 0.5, 0.011, "게이트 +0.01", ha="right", fontsize=11, color="#142b4a", weight="bold")
ax.axhline(0, color="black", lw=0.9)
ax.set_xticks(list(xs)); ax.set_xticklabels(labels2, fontsize=11)
ax.set_ylabel("ΔSSIM (본체 대비)", fontsize=12); ax.set_ylim(-0.016, 0.022)
ax.legend(fontsize=11, loc="upper left"); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(BASE, "chart_transfer.png")); plt.close(fig)

# ---------- 1 표지/결론 ----------
s = prs.slides.add_slide(BLANK); pageno[0] += 1
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
tb = s.shapes.add_textbox(Inches(0.7), Inches(0.75), Inches(11.9), Inches(2.2))
tf = tb.text_frame; tf.word_wrap = True
for i, (t, sz, bold, col) in enumerate([
    ("F안 종료 문서", 44, True, WHITE),
    ("기하 고정 + 미관측·저신뢰만 채움 — 전 실험 뜯어보기와 종료 판정", 20, False, RGBColor(0xB9, 0xD6, 0xE2)),
    ("리얼리티뷰 CARLA · 깊이센서 모드 중심, 원본 모드 포함 · 2026-12-28", 15, False, RGBColor(0x8F, 0xA8, 0xBC)),
]):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.space_after = Pt(10)
    r = p.add_run(); r.text = t; r.font.size = Pt(sz); r.font.bold = bold; r.font.color.rgb = col; r.font.name = FONT
box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.7), Inches(3.35), Inches(11.93), Inches(3.35))
box.fill.solid(); box.fill.fore_color.rgb = WHITE; box.line.fill.background()
tb = s.shapes.add_textbox(Inches(1.05), Inches(3.6), Inches(11.25), Inches(2.9))
tf = tb.text_frame; tf.word_wrap = True
lines = [
    ("결론: F안 종료. 뒷단 채움/수리 투자는 여기서 멈춘다.", 21, True, RED),
    ("천장은 높았다 — 구멍만 완벽히 채우면 +0.025~+0.031, 구멍+저신뢰면 +0.075~+0.083 (게이트 +0.01의 2.5~8배).", 16, False, None),
    ("그러나 실현은 여섯 번 연속 0 근처였다: SDXL 제로샷, 디퓨전 약강도, 학습 복원, 마스크 교정 5팔, 데이터 546→991장, 해상도 1280→1920. 최고 실현 +0.0006, 표시50은 전부 음수.", 16, False, None),
    ("병목은 데이터 양도 해상도도 아니었다. 채움 방식 자체 — 엣지는 오르고 내용은 틀리는 교환, 검증 이득이 미학습 장면으로 전이되지 않는 패턴이 네 번 재현됐다.", 16, False, None),
    ("남기는 것: 어안 1920×1080은 본체 개선으로 유효(대표15 +0.0092, 표시50 +0.0160) — 기하 본선 조건 승격 후보. 워핑(자세 기반 이전 프레임 정렬)은 미검증으로 남는다.", 16, False, None),
]
for i, (t, sz, bold, col) in enumerate(lines):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.space_after = Pt(8)
    r = p.add_run(); r.text = t; r.font.size = Pt(sz); r.font.bold = bold; r.font.name = FONT
    r.font.color.rgb = col if col else RGBColor(0x1C, 0x1C, 0x1C)

# ---------- 2 F 정의 ----------
s = slide("F안이란 무엇인가", "정의 · 왜 만들었나 · 다른 안과 무엇이 다른가")
bullets(s, [
    "**정의**: 기하 렌더(깊이로 점을 3D에 놓고 관전 시점 뒤8m·위5m에서 다시 그린 화면)가 관측한 영역은 픽셀 단위로 고정하고, 못 본 영역(구멍)과 흐릿하게 본 영역(저신뢰)만 생성/학습 모델이 채우는 구조. 자차(Model3)는 알려진 모델을 따로 렌더해 마지막에 불투명 합성 — 추정 대상이 아니다.",
    "**왜 만들었나 (2026-12-23 Lee 추가)**: 전체 화면 생성(B·C안)은 관측 내용까지 지어내 색·자차·옆차가 틀어졌다. 반대로 기하만으로는 하늘·원거리·가림 뒤가 비거나 뭉개진다. \"본 것은 건드리지 말고, 못 본 것만 채우자\"가 F안의 가설이다.",
    "**핵심 장치 셋**: ① 관측 마스크(렌더 알파 = 가우시안이 픽셀을 덮은 정도)로 채울 영역을 한정 ② 마스크 밖 바이트 동일 assert로 관측 보존을 강제·검증 ③ 시간 메모리(과거 프레임에서 본 지면/장면을 가져와 채움)를 결합 후보로 둠.",
    "**원본 모드와 깊이센서 모드**: 원본(어안4만, DA3 추정 깊이)에서는 구멍이 1.17%뿐이라 천장이 +0.0010 — 구조가 성립할 자리가 없었다. 깊이센서 모드(어안4+깊이센서, 시맨틱 GT 없음)에서는 센서가 하늘·원거리를 실제로 못 봐 구멍 6%+저신뢰 ~10%가 남고 천장이 +0.025 이상으로 열렸다. 그래서 F안의 본 판정은 깊이센서 모드에서 이뤄졌다.",
    "**용어**: SSIM = 정답 화면과 구조가 닮은 정도(1 만점). 오라클 = 마스크 영역만 정답으로 바꿔본 도달 불가 상한. 팔(arm) = 같은 조건에서 바꾼 한 가지 변형. 게이트 = 채택 기준(다음 장들 참조).",
], size=15.5)

# ---------- 3 파이프라인 다이어그램 ----------
s = slide("파이프라인 전체 그림", "어안4+깊이 → 점구름 → 헤드 본체 → 관측 마스크 → 구멍/저신뢰 채움 → 시간 메모리 → 합성 → 평가")
steps = [
    ("① 수집", "어안4 RGB\n+ 깊이센서\n(시맨틱 없음)", TEAL),
    ("② 점구름", "깊이로 점 3D 배치\n프레임당 ~35만 점\n(1920: ~92만)", TEAL),
    ("③ 헤드 본체", "가우시안 헤드 렌더\ncolor025_edge4\n대표15 0.6240", NAVY),
    ("④ 관측 마스크", "렌더 알파\n구멍 α<0.05\n저신뢰 α<0.5 등", AMBER),
    ("⑤ 채움/수리", "마스크 안에서만\nSDXL·UNet·조화\n밖은 바이트 동일", RED),
    ("⑥ 시간 메모리", "과거 프레임 점/\n이전 렌더 입력\n(워핑은 미검증)", AMBER),
    ("⑦ 합성", "자차 Model3\n불투명 합성\n관측 영역 고정", NAVY),
    ("⑧ 평가", "대표15·표시50\nSSIM/엣지/커버리지\n게이트 판정", TEAL),
]
bw, bh, gap, x0, y0 = 1.42, 1.85, 0.13, 0.42, 2.05
for i, (t, d, col) in enumerate(steps):
    x = x0 + i * (bw + gap)
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y0), Inches(bw), Inches(bh))
    shp.fill.solid(); shp.fill.fore_color.rgb = col; shp.line.fill.background()
    tf = shp.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = t; r.font.size = Pt(14.5); r.font.bold = True; r.font.color.rgb = WHITE; r.font.name = FONT
    p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run(); r2.text = d; r2.font.size = Pt(11); r2.font.color.rgb = WHITE; r2.font.name = FONT
    if i < len(steps) - 1:
        ar = s.shapes.add_textbox(Inches(x + bw - 0.04), Inches(y0 + 0.72), Inches(0.24), Inches(0.4))
        pa = ar.text_frame.paragraphs[0]; pa.alignment = PP_ALIGN.CENTER
        ra = pa.add_run(); ra.text = "▶"; ra.font.size = Pt(13); ra.font.color.rgb = NAVY; ra.font.name = FONT
bullets(s, [
    "**읽는 법**: ①~③은 기하 본체(관측 내용), ④는 \"어디를 채워도 되는가\"의 경계, ⑤~⑥이 F안이 새로 얹은 뒷단, ⑦~⑧은 고정과 판정. F안 실험은 전부 ⑤⑥만 바꿔 ③ 본체 대비 Δ로 판정했다.",
    "**본체 변천**: 규칙 3DGS(0.603) → 센서 깊이용 가우시안 헤드 재학습 color025_edge4(0.6240, 색 진폭 0.25+엣지 손실 가중 4). 본체가 좋아질수록 구멍이 작아져 채움의 몫(오라클 천장)도 함께 줄었다 — +0.027→+0.025.",
    "**실패 지점**: ④ 마스크와 ⑦ 고정은 매번 검증 통과(assert). 무너진 곳은 일관되게 ⑤ 채움 내용과 ⑥ 시간 입력의 전이였다.",
], y=4.35, size=15)

# ---------- 4 단계별 I/O 표 1 ----------
s = slide("단계별 입력 / 출력 / 궁합 ① 앞단 (수집~마스크)", "각 단계가 무엇을 받아 무엇을 내는지, 어디서 어긋났는지")
table(s, [
    ["단계", "입력", "출력", "궁합·주의점 (실측)"],
    ["① 수집", "CARLA 어안4 RGB 1280×720\n(후반 1920×1080)", "RGB + 깊이센서 depth_fisheye\n640×360 (후반 960×540)", "시맨틱 GT는 수집·입력 모두 없음.\n동적 제외는 지면 높이 z<0.5m 기하 규칙"],
    ["② 점구름", "RGB 색 + 센서 깊이 + 카메라 자세", "프레임당 ~35만 점\n(1920: 평균 917,594점)", "센서 깊이는 하늘·원거리·가림 뒤가 없음\n→ 구멍의 원천. 추정 깊이(DA3)와 분포 다름"],
    ["③ 헤드 본체", "점구름 (+DINO 점 특징)", "관전 시점 렌더 + 렌더 알파\n대표15 0.6240 / 표시50 0.589", "DA3용 헤드를 센서 깊이에 그대로 쓰면\n분포 어긋남 → 센서 깊이로 재학습해 교체"],
    ["④ 관측 마스크", "렌더 알파, 깊이 경계, 자차 실루엣", "구멍 α<0.05 (대표15 ~6%)\n구멍+저신뢰 ~15.6~17%", "α<0.5를 전부 구멍으로 잡으면 31%로 부풂.\n반투명 픽셀도 색이 있어 지우면 관측 손실"],
], colw=[1.75, 3.35, 3.35, 3.98], size=12.5, rowh=0.92)
note(s, "마스크 교정: 학습·평가 마스크 정의가 달랐던 것(규칙 렌더 알파 vs 헤드 렌더 알파)을 서브2에서 통일 — 검증 이득은 커졌으나 대표 전이는 여전히 실패.", y=6.35, color=AMBER)

# ---------- 5 단계별 I/O 표 2 ----------
s = slide("단계별 입력 / 출력 / 궁합 ② 뒷단 (채움~평가)", "F안이 실제로 시험한 것은 이 뒷단이다")
table(s, [
    ["단계", "입력", "출력", "궁합·주의점 (실측)"],
    ["⑤ 채움/수리", "본체 화면+마스크+알파\n(UNet 5채널 / SDXL img2img)", "마스크 안 잔차 합성\ntanh×진폭 0.25/0.5", "제로샷 생성은 이 렌더 질감을 모름.\n학습 채움은 학습 장면 질감을 외워 전이 실패"],
    ["⑥ 시간 메모리", "과거 4프레임 지면 점 /\n이전 프레임 렌더+알파", "구멍 스플랫 / 9채널 입력", "지면 점은 구멍의 2.5%만 덮음(하늘·건물 불가).\n워핑 없는 이전 입력은 표시50 최하위"],
    ["⑦ 합성", "채운 화면 + 자차 Model3 렌더", "자차 불투명 합성 최종 화면\n마스크 밖 바이트 동일", "전 실험 assert 통과 — 관측 보존 자체는\n한 번도 깨지지 않았다"],
    ["⑧ 평가", "최종 화면 vs GT(뒤8m·위5m)", "대표15·맑음9·비6·표시50·검증\nSSIM/엣지F1/커버리지/승수", "검증(학습 런)과 대표(미학습 Town15+비)의\n방향이 갈리는 것이 F안의 핵심 증상"],
], colw=[1.75, 3.35, 3.35, 3.98], size=12.5, rowh=0.92)
note(s, "속도: 학습 채움 추론 29~44ms/프레임으로 빠르다. SDXL 수리는 장당 8~19초 — 속도 이전에 품질에서 탈락.", y=6.35, color=GRAY)

# ---------- 6 게이트 ----------
s = slide("채택 게이트와 평가 조건", "모든 F안 팔은 같은 자로 쟀다")
bullets(s, [
    "**게이트 셋을 모두 통과해야 채택**: ① ΔSSIM ≥ +0.01 (본체 대비, 대표15) ② 엣지 유지 ≥ 80% (본체 엣지 F1 대비) ③ 커버리지 ≥ 0.85 (알파≥0.05 픽셀 비율, 자차 포함). 사진 확인 병행.",
    "**결과 패턴**: 엣지 유지(104~162%)와 커버리지(0.91~0.98)는 전 실험 통과. **ΔSSIM만 여섯 번 연속 실패**했다. 엣지가 오르는 것은 가짜 윤곽을 그은 대가라 채택 근거가 되지 못했다.",
    "**평가 집합**: 대표15 = 미학습 Town15 6 + 비 6 + train 3 (주 판정). 표시50 = town10_disp 연속 50프레임(시간 연속성). 맑음9/비6 부분집합, 검증29/53 = 학습 런 held-out(체크포인트 선택용, 판정 아님).",
    "**공정성 장치**: 주 팔 사전 선언, 마스크 밖 바이트 동일 assert, 학습-평가 프레임 겹침 ±6 assert, 씨앗 재학습으로 흔들림 확인(±0.0002 수준 — 결론은 씨앗 무관), 본체 재렌더 기준 Δ 쌍 비교.",
    "**오라클의 역할**: 도달 목표가 아니라 \"이 구조로 얻을 수 있는 최대치\" 진단. 오라클이 게이트를 크게 넘는데 실현이 0 근처라는 간극 자체가 종료 판단의 근거다.",
], size=15.5)

# ---------- 7 연표 ----------
s = slide("실험 연표 — 해본 것 전부", "2026-12-23 F안 신설부터 12-28 종료까지")
table(s, [
    ["날짜", "실험", "한 것", "대표 결과 Δ", "판정"],
    ["12-23", "F안 신설 (Lee)", "기하 고정+미관측만 생성+시간 메모리 정의", "—", "방향 채택"],
    ["12-24", "원본: 커버리지 마스크+학습 채움", "진짜 마스크 저장, UNet 채움 17팔+후속 14팔", "오라클 +0.0010, 채움 −0.0009", "천장 없음, 기각"],
    ["12-24", "원본: 전체 파이프라인", "신뢰도 선택자·오류예측·시간 입력 3종", "최고 +0.0037 (상한 +0.0214)", "게이트 실패"],
    ["12-24", "원본: Difix 마스크 / Cosmos", "제로샷 수리·생성, 관측 보존 시도", "−0.0143 / 음수대", "기각"],
    ["12-25", "깊이센서 재실험 (메인)", "규칙 본체+SDXL·시간·조화·고전 수리", "주 팔 −0.0314 (0/15승)", "현 구현 기각"],
    ["12-26", "헤드 본체+디퓨전 (메인)", "color025_edge4 뒤 SDXL 약강도 4팔", "최고 −0.0010 (1/15승)", "기각"],
    ["12-26", "헤드 본체+학습 복원 (메인)", "UNet 복원, 구멍/구멍+저신뢰×1500/4000", "최고 −0.0054 (0/15승)", "기각"],
    ["12-27", "서브2 교정 5팔", "마스크 통일+546장+진폭+시간 메모리", "최고 +0.0004, 표시50 음수", "기각"],
    ["12-27", "서브2 데이터 확장", "학습 546→991장, 스텝 비례 팔 분리", "최고 +0.0006, 표시50 −0.0045", "기각"],
    ["12-27~28", "서브2 해상도 1920", "어안 1.5배 재수집+991장 재학습, 씨앗 3", "채움 −0.0005, 본체 +0.0092", "F 종료"],
], colw=[1.25, 3.55, 4.15, 2.35, 1.13], size=12, rowh=0.46)

# ---------- 8 원본 모드 ----------
s = slide("원본 모드 (12-24): 천장 자체가 없었다", "어안4만 · DA3 추정 깊이 · 본선 0.6061")
bullets(s, [
    "**구멍이 1.17%뿐**: 키프레임 진짜 구멍(알파<0.5, 자차 제외) 1.17%, 커버리지 96.24%. 완벽히 채워도 오라클 +0.0010, 반투명(α<0.8)까지 넓혀도 +0.0030 — 게이트 +0.01의 30%가 상한.",
    "**학습 채움은 구멍 색 오차를 줄이고도** 화면 SSIM −0.0009. 병목은 구멍이 아니라 관측됐지만 틀린 영역(옆차 번짐 등)이었다. 구멍은 전체 오차 질량의 1.41%, 옆차 3.14%, 오차 상위10% 픽셀이 39.21%.",
    "**선택자를 넓히면 상한은 열린다**: 오류예측 상위10% 오라클 +0.0214, 학습수리+정답 마스크 +0.0121. 그러나 실제 최고 수리(시간손실 seed1)는 +0.0037로 상한 회수율 약 17%. 알파 낮음 신호의 오차 포착률은 9.6%(상관 −0.006) — 알파는 \"틀린 곳\"을 알려주지 않는다.",
    "**제로샷 수리도 같은 벽**: Difix 마스크 안만 −0.0143(전체 화면 −0.0887보다는 낫다 — 관측 고정 구조 자체는 옳다는 증거), Cosmos는 색·자차·옆차를 지어내 음수대. 약하게 걸수록 본체에 가까워질 뿐 넘지는 못했다.",
    "**원본 모드의 교훈**: F안이 성립하려면 \"실제로 못 본 영역\"이 있어야 한다. 그 조건을 만든 것이 깊이센서 모드였다.",
], size=15)

# ---------- 9 깊이 재실험 ----------
s = slide("깊이센서 재실험 (12-25, 메인): 천장은 열리고 수리는 무너졌다", "규칙 3DGS 본체 0.603 · 대표15")
table(s, [
    ["팔", "SSIM", "Δ vs 기하", "엣지 F1", "마스크/비고"],
    ["기하 본체 (센서 깊이 규칙 3DGS)", "0.603", "—", "0.187", "구멍 6.4%, 커버리지 0.912"],
    ["오라클 구멍만", "0.629", "+0.027", "0.310", "6.4%"],
    ["오라클 구멍+저신뢰1", "0.677", "+0.075", "0.521", "~17%"],
    ["오라클 구멍+저신뢰2 / 오차>30 진단", "0.789 / 0.758", "+0.186 / +0.155", "0.748 / 0.742", "~52% / 21.9%"],
    ["F 시간 메모리 (과거 지면 점)", "0.602", "−0.0003", "0.188", "구멍 커버 2.5%뿐"],
    ["F 저신뢰 조화 채움", "0.605", "+0.0025", "0.179 ↓", "뭉개기 이득, 엣지 하락"],
    ["F SDXL 구멍만 s0.35 / s0.65", "0.598 / 0.593", "−0.004 / −0.010", "0.202 / 0.223", "7.0%"],
    ["F SDXL 구멍+저신뢰 s0.65 (주 팔)", "0.571", "−0.031", "0.303", "19.4%, 0/15승"],
    ["고전 언샤프/대비/채도", "0.600~0.603", "≤0", "0.19~0.20", "전부 본체 이하"],
], colw=[4.3, 1.9, 1.9, 1.6, 2.73], size=13, rowh=0.44, highlight=(8,))
note(s, "강도를 올릴수록, 마스크를 넓힐수록 나빠졌다. 저신뢰는 '없는 정보'가 아니라 '흐릿한 정보'라 지우고 다시 그리면 원래보다 나쁘다.", y=6.15)

# ---------- 10 헤드+디퓨전 ----------
s = slide("헤드 본체 뒤 디퓨전 (12-26, 메인): 약하게 걸어도 못 넘는다", "본체 color025_edge4 0.6240 · SDXL img2img 마스크 내 합성")
table(s, [
    ["팔", "SSIM", "Δ vs 헤드", "엣지 F1", "승/15"],
    ["헤드 본체 color025_edge4", "0.6240", "—", "0.2003", "—"],
    ["오라클 구멍만 / 구멍+저신뢰", "0.6545 / 0.7069", "+0.0305 / +0.0829", "0.3293 / 0.5610", "15 / 15"],
    ["SDXL 구멍만 s0.15 (주 팔)", "0.6230", "−0.0010", "0.2017", "1"],
    ["SDXL 구멍+저신뢰 s0.15", "0.6200", "−0.0040", "0.2052", "0"],
    ["SDXL 구멍만 s0.25", "0.6216", "−0.0024", "0.2067", "0"],
    ["SDXL 구멍+저신뢰 s0.25", "0.6160", "−0.0080", "0.2206", "0"],
], colw=[4.6, 2.4, 2.4, 1.7, 1.33], size=13.5, rowh=0.48, highlight=(3,))
bullets(s, [
    "규칙 본체 s0.35 −0.004와 같은 패턴이 헤드 본체·약강도에서도 재현 — **강도 축은 소진**됐다고 판정, 제로샷 재시도 중단.",
    "엣지는 오르지만(0.2003→0.2206) SSIM은 내린다. 그럴듯한 윤곽을 지어내는 대가로 내용이 틀리는 교환.",
    "다음 투자는 학습된 수리로 이동했다. 추론도 SDXL 장당 8~15초 vs 학습 채움 30~44ms로 150배 이상 차이.",
], y=4.85, size=15)

# ---------- 11 학습복원 메인 ----------
s = slide("학습 복원 (12-26, 메인): 검증은 오르고 대표는 내렸다", "UNet base32 · 입력 5채널 · 잔차 tanh×0.5 · 쌍 137장")
table(s, [
    ["팔", "대표15", "Δ", "엣지", "승/15", "표시50", "검증29"],
    ["헤드 본체", "0.6240", "—", "0.2003", "—", "0.5890", "0.6462"],
    ["학습복원 구멍만 1500스텝", "0.6186", "−0.0054", "0.2135", "0", "0.5862", "0.6499"],
    ["학습복원 구멍만 4000스텝 (주 팔)", "0.6167", "−0.0073", "0.2282", "0", "0.5862", "0.6527"],
    ["학습복원 구멍+저신뢰 1500", "0.6136", "−0.0104", "0.2169", "1", "0.5801", "0.6490"],
    ["학습복원 구멍+저신뢰 4000", "0.6088", "−0.0152", "0.2412", "0", "0.5715", "0.6561"],
    ["오라클 구멍만 / 구멍+저신뢰", "0.6545 / 0.7069", "+0.031 / +0.083", "0.329 / 0.561", "15", "0.6029 / 0.6644", "—"],
], colw=[3.7, 1.55, 1.45, 1.15, 1.0, 1.9, 1.68], size=13, rowh=0.47, highlight=(3,))
bullets(s, [
    "학습을 늘릴수록 검증은 단조 상승(+0.0065/+0.0099)하고 대표는 하락 — **과적합 방향 확인**. 원인 후보: ① 분포 이동(검증은 학습 런, 대표는 미학습 Town15+비가 절반 이상) ② 마스크 정의 불일치(학습=헤드 알파, 평가=규칙 알파).",
    "이 두 원인을 교정하는 것이 다음 서브2 실험의 설계가 됐다.",
], y=5.15, size=15)

# ---------- 12 서브2 교정 5팔 ----------
s = slide("서브2 교정 5팔 (12-27): 원인을 고쳐도 전이는 안 됐다", "마스크 통일 + 쌍 137→546장 + 진폭 0.25/0.5 + 시간 메모리 · 본체 재렌더 0.6222")
table(s, [
    ["팔", "대표15 Δ", "맑음9", "비6", "표시50 Δ", "엣지유지", "승/15", "검증29"],
    ["헤드 본체 (재렌더)", "0.6222 —", "0.6442", "0.5892", "0.5893 —", "1.000", "—", "0.6279"],
    ["hole_a25 구멍만·진폭0.25", "+0.0004", "0.6450", "0.5889", "−0.0036", "1.088", "3", "0.6376"],
    ["hole_a50 구멍만·진폭0.5", "+0.0004", "0.6450", "0.5889", "−0.0041", "1.082", "4", "0.6390"],
    ["holelow_a25 구멍+저신뢰", "−0.0025", "0.6425", "0.5856", "−0.0106", "1.210", "2", "0.6453"],
    ["holelow_a50 구멍+저신뢰", "−0.0013", "0.6445", "0.5857", "−0.0100", "1.198", "1", "0.6452"],
    ["holelow_a25_temp 시간 메모리", "−0.0019", "0.6433", "0.5857", "−0.0117", "1.185", "2", "0.6457"],
    ["오라클 구멍만 / +저신뢰", "+0.0276 / +0.0804", "0.6846", "0.5976", "+0.0096 / +0.0882", "1.554", "15", "—"],
], colw=[3.35, 1.75, 1.15, 1.05, 1.85, 1.15, 0.95, 1.18], size=12.5, rowh=0.46)
bullets(s, [
    "교정은 작동했다: 검증 이득 +0.0099→**+0.0178**, 대표 하락폭 −0.0152→+0.0004로 축소. 그러나 표시50은 전 팔 음수, 구멍+저신뢰는 검증 최고·대표/표시 최하위.",
    "**진폭**: 0.25와 0.5가 사실상 동일(+0.0004) — 진폭 축도 병목이 아니다. **씨앗**: hole_a25 재학습 Δ +0.0004/+0.0003/+0.0001, 흔들림 ±0.0002.",
    "시간 메모리 팔은 표시50(이전 프레임 실재)에서 −0.0117 최하위 — 워핑 없는 이전 입력은 도움이 안 됐다.",
], y=5.05, size=14.5)

# ---------- 13 데이터 확장 ----------
s = slide("데이터 확장 546→991장 (12-27, 서브2): 양의 문제가 아니었다", "Town15 비/흐림/노을·Town10 폭우·Town12 다른 경로 등 새 수집 445장 추가")
table(s, [
    ["팔", "대표15", "Δ", "맑음9", "비6", "표시50 Δ", "검증29", "승/15"],
    ["헤드 본체", "0.6222", "—", "0.6442", "0.5892", "0.5893 —", "0.6645", "—"],
    ["hole_a25_big 6000스텝", "0.6228", "+0.0006", "0.6452", "0.5893", "−0.0045", "0.6683", "8"],
    ["holelow_a25_big 6000스텝", "0.6223", "+0.0001", "0.6446", "0.5887", "−0.0097", "0.6719", "6"],
    ["hole_a25_bigprop 10890스텝", "0.6211", "−0.0011", "0.6427", "0.5888", "−0.0037", "0.6699", "2"],
    ["기존 hole_a25 (546장)", "0.6226", "+0.0004", "0.6450", "0.5889", "−0.0036", "—", "3"],
    ["오라클 구멍만", "0.6498", "+0.0276", "0.6846", "0.5976", "+0.0096", "0.6983", "15"],
], colw=[3.35, 1.35, 1.15, 1.2, 1.1, 1.65, 1.35, 1.28], size=13, rowh=0.47)
bullets(s, [
    "Town15·비를 학습 분포에 실제로 넣고 쌍이 1.8배가 됐는데 대표 이득은 +0.0004→**+0.0006** 제자리, 표시50은 계속 음수. 스텝을 데이터에 비례해 늘리면(10890) 오히려 악화.",
    "**데이터 부족 가설 기각.** 씨앗 Δ +0.0006/+0.0003/+0.0001로 결론 무관. 워핑은 Lee 제한으로 넣지 않아 미검증으로 남음.",
], y=5.0, size=15)

# ---------- 14 해상도 ----------
s = slide("해상도 1280→1920 (12-27~28, 서브2): 본체는 좋아지고 채움은 그대로", "어안 RGB 1.5배 · 깊이 640×360→960×540 · 같은 레시피 재학습 991장 · 씨앗 3")
table(s, [
    ["팔", "대표15", "Δ", "맑음9", "비6", "표시50 Δ", "검증29", "승/15"],
    ["헤드 본체 1280 (기존)", "0.6222", "—", "0.6442", "0.5892", "0.5893 —", "0.6645", "—"],
    ["hole_a25_big 1280 (기존)", "0.6228", "+0.0006", "0.6452", "0.5893", "−0.0045", "0.6683", "8"],
    ["헤드 본체 1920", "0.6314", "+0.0092†", "0.6550", "0.5961", "+0.0160†", "0.6734", "—"],
    ["hole_a25_hires 씨앗평균", "0.6309", "−0.0005", "0.6541", "0.5960", "−0.0042", "0.6774", "5.0"],
    ["오라클 구멍만 1920", "0.6564", "+0.0250", "0.6920", "0.6031", "+0.0072", "0.7060", "15"],
], colw=[3.35, 1.35, 1.25, 1.2, 1.1, 1.65, 1.35, 1.18], size=13, rowh=0.47)
bullets(s, [
    "†1280 본체 대비. 해상도는 본체 점군 밀도를 올려 대표15 **+0.0092**, 표시50 **+0.0160**, 엣지 F1 0.199→0.244(+23%), 원경 SSIM +0.0098~+0.0224 — 게이트선에 본체 개선만으로 거의 닿는다.",
    "그러나 채움은 씨앗 평균 −0.0005/표시50 −0.0042로 여전히 음수. 본체가 좋아질수록 구멍이 작아져 오라클 천장도 +0.0276→+0.0250으로 줄었다. 구멍 영역 SSIM은 오르지만(0.403→0.419) 전체로는 본체 아래.",
    "궤적 검사: 대표15 최대 0.011m·표시50 0.0m로 판정 집합은 섞이지 않음. town10_sunset 검증 5장 어긋남은 제외 재계산(검증24 +0.0059)으로도 결론 동일. 비용: 점 91.8만 개, 쌍 생성 4.48초/장.",
], y=4.55, size=14.5)

# ---------- 15 오라클 차트 ----------
s = slide("오라클 상한 vs 실현 — 간극이 종료 근거다", "대표15 ΔSSIM, 본체 대비. 천장은 매번 게이트의 2.5배 이상, 실현은 0 근처")
picture(s, os.path.join(BASE, "chart_oracle.png"), 0.7, 1.5, 11.9, 4.75)
note(s, "여섯 번의 서로 다른 수리 방식이 전부 같은 자리(0 근처)에 착지했다. 방식 교체로 넘을 벽이 아니다.", y=6.45)

# ---------- 16 전이 차트 ----------
s = slide("검증 이득은 대표·표시로 전이되지 않았다 (4회 재현)", "학습 런 held-out에서는 오르고, 미학습 Town15·비·연속 구간에서는 사라진다")
picture(s, os.path.join(BASE, "chart_transfer.png"), 0.7, 1.5, 11.9, 4.75)
note(s, "채움망은 '구멍을 어떻게 채우는가'가 아니라 '학습 장면의 질감'을 배웠다. 장면이 바뀌면 이득이 증발한다.", y=6.45)

# ---------- 17 사진 1 ----------
s = slide("사진 ① 깊이센서 재실험과 디퓨전 수리", "GT | 본체 | 수리 — 마스크 경계가 평면 색 덩어리와 가짜 윤곽으로 드러난다")
picture(s, os.path.join(MEDIA, "01_depth_redo_contact.jpg"), 0.45, 1.5, 6.1, 4.9)
caption(s, "12-25 규칙 본체+SDXL 주 팔 (대표 프레임)", 0.45, 6.45, 6.1)
picture(s, os.path.join(MEDIA, "02_head_diffusion_contact.jpg"), 6.8, 1.5, 6.1, 4.9)
caption(s, "12-26 헤드 본체+SDXL s0.15 (약강도)", 6.8, 6.45, 6.1)

# ---------- 18 사진 2 ----------
s = slide("사진 ② 학습 채움 — 교정 후와 데이터 확장 후", "겉보기엔 매끈해지지만 미학습 장면에서는 내용이 틀려 SSIM이 본체 아래로 간다")
picture(s, os.path.join(MEDIA, "contact_hole_a25.jpg"), 0.45, 1.5, 6.1, 4.9)
caption(s, "12-27 서브2 hole_a25 (546장, 대표15 Δ+0.0004)", 0.45, 6.45, 6.1)
picture(s, os.path.join(MEDIA, "contact_hole_a25_big.jpg"), 6.8, 1.5, 6.1, 4.9)
caption(s, "12-27 서브2 hole_a25_big (991장, Δ+0.0006)", 6.8, 6.45, 6.1)

# ---------- 19 사진 3 ----------
s = slide("사진 ③ 해상도 1920과 관측 마스크", "본체는 선명해졌고(좌), 마스크 구조 자체는 정확히 작동했다(우)")
picture(s, os.path.join(MEDIA, "contact_hole_a25_hires.jpg"), 0.45, 1.5, 6.1, 4.9)
caption(s, "GT | 본체1920 | 채움 (대표 6장, 채움 Δ−0.0005)", 0.45, 6.45, 6.1)
picture(s, os.path.join(MEDIA, "mask_panel.jpg"), 6.8, 1.5, 6.1, 4.9)
caption(s, "원본 모드 커버리지 마스크 패널 (구멍 1.17%)", 6.8, 6.45, 6.1)

# ---------- 20 실패 원인 ----------
s = slide("실패 원인 종합 — 왜 여섯 번 다 0 근처였나", "구조가 아니라 채움 내용, 그리고 전이의 벽")
bullets(s, [
    "**① 채울 내용이 장면마다 다르다**: 구멍은 하늘·원거리·건물 상부·가림 뒤 — 주변 픽셀만으로 결정되지 않는다. 제로샷 생성은 평면 색 덩어리·가짜 윤곽을, 학습 채움은 학습 장면 질감을 가져온다. 엣지↑·내용↓ 교환이 SDXL·학습복원·서브2 채움에서 세 번 재현됐다.",
    "**② 저신뢰는 지우면 손해다**: 알파<0.5 픽셀도 정규화된 색을 갖고 있다. 구멍+저신뢰 팔은 검증에서 가장 좋고 대표·표시에서 가장 나빴다 — 넓게 다시 그릴수록 미학습 장면 내용이 틀린다.",
    "**③ 전이 실패가 본질이다**: 검증(학습 런) 이득 +0.004~+0.018이 대표(미학습 Town15+비)·표시50에서 사라지거나 음수가 되는 패턴 4회. 마스크 통일·데이터 1.8배·해상도 1.5배 어느 것도 이 간극을 줄이지 못했다.",
    "**④ 시간 메모리의 물리적 한계**: 과거 지면 점은 구멍의 2.5%만 덮는다(하늘·건물은 과거에도 안 보임). 워핑 없는 이전 프레임 입력은 표시50 최하위였다.",
    "**⑤ 본체가 좋아질수록 몫이 준다**: 규칙 0.603→헤드 0.624→1920 본체 0.631로 오르는 동안 오라클 천장은 +0.027→+0.025로 축소. 뒷단 채움은 본선 개선과 경쟁하는 구조였다.",
    "**아닌 것들**: 데이터 양(991장 기각), 해상도(1920 기각), 진폭 0.25/0.5, 씨앗(±0.0002), 마스크 정의(통일 완료), 강도 축(s0.15~0.65 전 구간 음수) — 전부 분리 검증해 배제했다.",
], size=14.5)

# ---------- 21 남은 방법 ----------
s = slide("남은 방법과 가능성 — 왜 그래도 종료인가", "미검증 항목은 정직하게 남기되, 기대값은 낮다")
table(s, [
    ["남은 방법", "내용", "기대 근거 / 반대 근거", "판정"],
    ["워핑 시간 메모리", "자세 기반 이전 프레임 정렬 후 시간 입력", "미검증(Lee 제한). 단 지면 커버 2.5%,\n워핑 없는 시간 입력은 최하위", "별도 승인 시에만"],
    ["더 큰 채움망/사전학습", "대형 인페인팅 모델 파인튜닝", "제로샷 계열 전 구간 음수,\n학습 채움 전이 실패 4회", "가능성 낮음"],
    ["의미·깊이 조건 강화", "채움 입력에 깊이/의미 지도 추가", "C안 조건 전달 벽과 같은 계열,\n저신뢰 재그리기 자체가 손해", "가능성 낮음"],
    ["구멍만·초보수 진폭", "대상 축소+진폭 추가 축소", "이미 +0.0006이 최고, 진폭 축 무효 확인", "게이트 도달 불가"],
    ["본체 쪽 투자 (대안)", "1920 조건 승격, 헤드/점군 개선(G안 등)", "본체 +0.0092/+0.0160 실측,\n오라클 간극은 본체가 메우는 중", "이쪽이 맞다"],
], colw=[2.6, 3.6, 3.9, 2.33], size=12.5, rowh=0.78)
note(s, "워핑만 미검증으로 남는다. 나머지는 분리 실험으로 배제됐거나 같은 벽의 반복이라, F안 재개는 워핑 단독 승인 없이는 하지 않는다.", y=6.3, color=AMBER)

# ---------- 22 종료 결론 ----------
s = slide("종료 결론", "F안은 멈추고, 얻은 것은 본선으로 넘긴다")
bullets(s, [
    "**F안 종료**: 뒷단 채움/수리(생성·학습·시간·고전) 투자를 여기서 멈춘다. 최고 실현 +0.0006(게이트 +0.01의 6%), 표시50 전 팔 음수, 여섯 방식·네 번의 전이 실패로 충분히 검증됐다.",
    "**구조 가설의 평가**: \"관측 고정+미관측만 채움\" 자체는 옳았다 — 마스크·assert는 한 번도 깨지지 않았고, 전체 화면 생성보다 항상 나았다. 무너진 것은 채움 내용의 품질과 전이였다.",
    "**본선으로 넘기는 것**: ① 어안 1920×1080+깊이 960×540 조건(대표15 +0.0092, 표시50 +0.0160 — 점 91.8만 개·생성 4.48초/장 비용 판정은 본선 몫) ② 관측 마스크(알파) 저장·활용 구조 ③ 헤드 본체 color025_edge4 기준선 0.6240(1280)/0.6314(1920).",
    "**재개 조건**: 자세 기반 워핑 시간 메모리를 단독으로 시험하자는 별도 승인이 있을 때만. 그 외 채움 변형 재시도는 하지 않는다.",
    "**기록**: 이 문서와 대표 사진·영상이 종료 기록이다. 원본 실험 폴더·수치·코드는 그대로 보존한다(삭제 없음).",
], size=15.5)

# ---------- 23 부록 ----------
s = slide("부록 — 출처와 파일", "수치는 각 폴더 report.md·summary.json 실측값. 본체 기준이 다르면 Δ 쌍 비교로 읽을 것")
bullets(s, [
    "**깊이센서 F안**: 2026-12-25_f_depth_redo / 2026-12-26_f_head_diffusion / 2026-12-26_f_head_learned_repair / 2026-12-27_sub2_f_fill / 2026-12-27_sub2_f_fill_bigdata / 2026-12-27_sub2_f_fill_hires (각 report.md+summary.json).",
    "**원본 F안**: 2026-12-24_main_f_coverage_fill / 2026-12-24_f_full_pipeline / 2026-12-24_difix_masked / 2026-12-24_sub2_cosmos_fix / 2026-12-24_f_diagram (이유 도식 PDF).",
    "**본체 기준 주의**: 메인 헤드 0.6240, 서브2 재렌더 0.6222(−0.0018, gsplat 재렌더 차이 추정), 1920 본체 0.6314. Δ는 각 실험 내부 쌍 비교값이다.",
    "**이 폴더(2026-12-28_f_termination)**: f-summary.pptx / f-summary.pdf / report.md / media/(대표 사진 10장·영상 6개) / chart_oracle.png / chart_transfer.png. 메인 서버 Desktop/f 에 동일 파일 복사.",
    "**영상**: gt_vs_f_depth / gt_vs_head_diffusion / gt_vs_repair_hole / gt_vs_hole_a25 / gt_vs_hole_a25_big / gt_vs_hole_a25_hires (전부 GT|결과 2분할).",
], size=14.5)

out = os.path.join(BASE, "f-summary.pptx")
prs.save(out)
print("slides:", len(prs.slides.__iter__.__self__._sldIdLst), "saved:", out)
