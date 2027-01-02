#!/usr/bin/env python3
from PIL import Image, ImageDraw, ImageFont

W, H = 2400, 1720
img = Image.new("RGB", (W, H), (247, 250, 252))
d = ImageDraw.Draw(img)
B = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
R = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
def f(sz, bold=False):
    return ImageFont.truetype(B if bold else R, sz)
INK = (38, 50, 64); MUT = (96, 112, 128)

def box(x, y, w, h, fill, outline, r=28, width=3):
    d.rounded_rectangle([x, y, x+w, y+h], radius=r, fill=fill, outline=outline, width=width)

def text(x, y, s, sz=34, bold=False, color=INK, anchor="la", spacing=10):
    d.multiline_text((x, y), s, font=f(sz, bold), fill=color, anchor=anchor, spacing=spacing)

def arrow(x1, y1, x2, y2, color=(120, 140, 160)):
    d.line([x1, y1, x2, y2], fill=color, width=6)
    d.polygon([(x2, y2), (x2-22, y2-13), (x2-22, y2+13)], fill=color)

# header
text(70, 55, "AD안 설계 — 과거 관측 메모리 + 못 본 영역만 생성", 58, True)
text(70, 135, "재실험: 메모리만 / 생성만 / 합본 × 층 주입 ON·OFF 6팔  ·  서브2 2027-01-02  ·  768×432 캐시 (native 1920 아님)", 34, False, MUT)

# column headings
for x, s in [(70, "① 입력"), (585, "② 공통 처리"), (1210, "③ 세 팔 분리 실험 → 결과")]:
    text(x, 205, s, 38, True, (70, 110, 150))

# left inputs
inputs = [
    ("어안 RGB 4대 + 깊이 센서", "현재 프레임 색상·깊이\n본선 입력 (진단3종은\n정렬 캐시 없어 BLOCKED)", (219, 238, 255), (120, 180, 225)),
    ("과거 관측 메모리", "같은 주행 과거 8프레임\n관측 화면을 자차 움직임에\n맞춰 warp 정렬해 누적", (255, 238, 205), (232, 190, 110)),
    ("관측 / 구멍 마스크", "카메라가 본 영역과\n못 본 구멍·경계 구분\nnever-seen 비율 기록", (225, 245, 225), (140, 200, 150)),
]
y = 265
for title, body, fill, out in inputs:
    box(70, y, 440, 300, fill, out)
    text(100, y+32, title, 36, True)
    text(105, y+105, body, 34, False, (60, 74, 88), spacing=14)
    y += 340

# middle common
box(585, 265, 520, 980, (238, 232, 255), (165, 150, 220))
text(625, 300, "공통 원칙", 44, True)
common = [
    "관측 영역은 고정 복사",
    "생성은 구멍 + 경계만",
    "자차 Model3 따로 합성",
    "harmonic 보간 · feather 제거",
    "메모리 전용 인코더",
    "  warp RGB + 유효 마스크",
    "  + never-seen + 구멍 6채널",
    "기하 dense FiLM 주입",
    "층 주입 ON / OFF 비교",
    "remove · far-shuffle 대조군",
]
yy = 385
for line in common:
    text(620, yy, ("• " + line) if not line.startswith("  ") else line, 33, False, (60, 74, 88))
    yy += 58
box(625, 1025, 440, 190, (255, 255, 255), (190, 175, 230))
text(655, 1048, "구멍 대비 비율 (평균)", 34, True)
text(655, 1105, "메모리 채움 31.52%\nnever-seen 68.48%", 36, False, (60, 74, 88), spacing=10)

for yy in (415, 755, 1095):
    arrow(515, yy, 580, yy)
# middle to arms
for yy in (415, 755, 1095):
    arrow(1110, yy, 1205, yy)

# arms
arms = [
    ("팔 1 · 메모리만", "생성 끔\n과거 관측 채움만 고정 복사\nnever-seen은 회색 127로 남김",
     "대표15 0.6239 · 표시50 0.6115\nON = OFF (생성 꺼져 주입 무효)",
     "채움이 회색보다 해악\nremove 0.6343 > fusion", (255, 238, 205), (232, 190, 110)),
    ("팔 2 · 생성만  ★ 최고", "메모리 없음\n구멍 전체를 생성만으로 채움\nnever-seen = 구멍 전체",
     "ON 대표15 0.6609 · 표시50 0.6466\nOFF 0.6527 · 구멍 MAE 22.11",
     "게이트 미달, 입력 0.6788 아래\nshuffle 동점 → 증거 없음", (219, 238, 255), (120, 180, 225)),
    ("팔 3 · 합본 (원래 AD)", "메모리로 먼저 채우고\n한 번도 못 본 영역만 생성\n채움 31.52% + 생성 68.48%",
     "ON 대표15 0.6537 · 표시50 0.6121\nOFF 0.6321 · 표시50 하락 큼",
     "생성만보다 낮음\nwarp 정렬 오차 누적 오염", (255, 225, 232), (230, 150, 175)),
]
y = 265
for title, body, score, verdict, fill, out in arms:
    box(1210, y, 1120, 300, fill, out)
    text(1250, y+30, title, 44, True)
    text(1250, y+105, body, 34, False, (60, 74, 88), spacing=13)
    # score badge
    box(1725, y+35, 560, 125, (255, 255, 255), out)
    text(1750, y+55, score, 31, True, (45, 70, 95), spacing=12)
    text(1750, y+185, verdict, 32, False, (150, 70, 70), spacing=12)
    y += 340

# bottom verdict
box(70, 1310, 2260, 340, (255, 244, 214), (232, 190, 110))
text(110, 1345, "판정 — 게이트 대표15 0.6888 · edge 80% · 표시50 하락 없음  →  전 팔 미달 (입력 0.6788보다도 낮음)", 42, True)
lines = [
    "분리는 됐고 방향은 예상과 반대: 메모리 채움이 도움이 아니라 해악. 과거 관측 warp 정렬 오차와 오래된 프레임이 누적 오염으로 작용.",
    "생성만 팔이 AD 계열 최고(0.6609)지만 채택 수준 아님. edge 유지율은 전 팔 80% 통과라 흐림으로 산 점수는 아님.",
    "의견: AD 메모리 채움은 지금 형태로는 접기. 다시 한다면 채움 신뢰도 게이트, 오래된 프레임 제외, 생성기가 덮을 수 있는 soft hint 전환 필요.",
]
yy = 1425
for line in lines:
    text(110, yy, "• " + line, 35, False, (60, 74, 88))
    yy += 62

out = "/home/hatch/workspace/projects/reality-view-carla/results/2027-01-02_ad_design_latest/ad_design_latest.png"
img.save(out)
print(out, img.size)
