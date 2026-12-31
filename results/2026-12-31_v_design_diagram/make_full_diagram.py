from PIL import Image, ImageDraw, ImageFont
import os

W, H = 2560, 1720
img = Image.new('RGB', (W, H), (247, 249, 252))
d = ImageDraw.Draw(img)
FB = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
FR = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'

INK = (24, 32, 45)
MUTED = (82, 96, 114)
LINE = (73, 88, 108)
BLUE = (29, 78, 216)
TEAL = (13, 128, 116)
ORANGE = (194, 91, 20)
PURPLE = (116, 72, 190)
GREEN = (22, 132, 83)

def font(size, bold=True):
    return ImageFont.truetype(FB if bold else FR, size)

def text(x, y, s, size=28, color=INK, bold=True, anchor='la', spacing=6, align=None):
    if align is None:
        align = 'center' if anchor in ('ma', 'mm') else 'left'
    d.multiline_text((x, y), s, font=font(size, bold), fill=color,
                     anchor=anchor, spacing=spacing, align=align)

def box(x, y, w, h, fill, outline=LINE, radius=22, width=3, dashed=False):
    if not dashed:
        d.rounded_rectangle([x, y, x+w, y+h], radius=radius, fill=fill,
                            outline=outline, width=width)
        return
    # dashed rounded-ish rectangle: fill first, then dashed straight edges
    d.rounded_rectangle([x, y, x+w, y+h], radius=radius, fill=fill)
    dash, gap = 16, 10
    for xx in range(x+radius, x+w-radius, dash+gap):
        d.line([xx, y, min(xx+dash, x+w-radius), y], fill=outline, width=width)
        d.line([xx, y+h, min(xx+dash, x+w-radius), y+h], fill=outline, width=width)
    for yy in range(y+radius, y+h-radius, dash+gap):
        d.line([x, yy, x, min(yy+dash, y+h-radius)], fill=outline, width=width)
        d.line([x+w, yy, x+w, min(yy+dash, y+h-radius)], fill=outline, width=width)

def arrow(x1, y1, x2, y2, color=LINE, width=5):
    d.line([x1, y1, x2, y2], fill=color, width=width)
    if abs(x2-x1) >= abs(y2-y1):
        s = 1 if x2 > x1 else -1
        d.polygon([(x2, y2), (x2-19*s, y2-11), (x2-19*s, y2+11)], fill=color)
    else:
        s = 1 if y2 > y1 else -1
        d.polygon([(x2, y2), (x2-11, y2-19*s), (x2+11, y2-19*s)], fill=color)

def card(x, y, w, h, title, desc, fill, outline, title_size=29, desc_size=22, dashed=False):
    box(x, y, w, h, fill, outline, 20, 3, dashed=dashed)
    text(x+w/2, y+13, title, title_size, INK, True, 'ma')
    text(x+w/2, y+58, desc, desc_size, (58, 72, 90), False, 'ma', spacing=4)

# Title
text(55, 34, 'V안 전체 구조 — ORV(Open Reality View) 참고 + CARLA 병렬 인코더 적용', 45)
text(55, 96, '핵심: 여러 입력을 순서대로 얹지 않고 병렬 branch로 읽어 하나의 공유 장면 표현으로 합친 뒤, 생성·Gaussian·Planner head가 동시에 읽는다.',
     27, MUTED, False)

# Legend
box(55, 138, 2450, 58, (255,255,255), (190,200,214), 16, 2)
d.rounded_rectangle([82,154,122,180], radius=6, fill=(30,64,175))
text(134, 150, '공식 ORV 핵심', 23, INK, True)
d.rounded_rectangle([360,154,400,180], radius=6, fill=(219,234,254), outline=BLUE, width=2)
text(412, 150, '우리 CARLA 적용·병렬 branch', 23, INK, True)
box(820, 154, 40, 26, (243,232,255), PURPLE, 6, 2, dashed=True)
text(872, 150, '진단 입력: 본선 채택 증거 아님', 23, INK, True)
text(2455, 150, '목표 화면: 후방 8m · 상방 5m', 23, ORANGE, True, 'ra')

# Column headings
cols = [
    (55, '① 입력'),
    (505, '② 병렬 branch 인코더'),
    (1010, '③ Spatial Adapter'),
    (1430, '④ 공유 장면 표현'),
    (1860, '⑤ 병렬 head'),
    (2235, '⑥ 출력'),
]
for x, s in cols:
    text(x, 220, s, 30, BLUE if x < 1800 else ORANGE)

inputs = [
    ('어안 카메라 4대 RGB', '190° · 현재 + 과거 프레임\n원본 화면을 직접 사용', (219,234,254), BLUE, False),
    ('깊이 센서 + 기하 정보', '깊이 · 카메라 보정 · ego pose\n관측/구멍 위치 계산', (220,252,231), TEAL, False),
    ('시간 정보', '이전 프레임 · 이전 생성 화면\nego 움직임으로 정렬', (254,243,199), (180,120,20), False),
    ('진단 입력 (선택)', 'semantic · map/waypoint\ninstance · actor box', (243,232,255), PURPLE, True),
    ('목표 시점 · 시간', '후방 8m · 상방 5m\n어느 위치·시각을 만들지 지정', (255,237,213), ORANGE, False),
]
encoders = [
    ('DINOv2-S + RGB CNN', 'DINO 토큰: 장면 의미·물체\nCNN: 색·질감·세부 경계', (239,246,255), BLUE, False),
    ('깊이/기하 인코더', '3D 투영 latent + 마스크\nobserved / hole / ego · 신뢰도', (240,253,244), TEAL, False),
    ('시간 인코더', '과거 특징 warp + age/overlap\n가려졌던 영역 보완', (255,251,235), (180,120,20), False),
    ('진단 전용 인코더', '입력 종류마다 따로 token화\n본선에서는 제외 또는 예측으로 대체', (250,245,255), PURPLE, True),
    ('시점·위치 인코더', 'camera ray · 3D 좌표 · 시간\nmodality 종류를 token에 표시', (255,247,237), ORANGE, False),
]

y0, bh, gap = 270, 132, 18
for i, ((it, idesc, ifill, iout, idash), (et, edesc, efill, eout, edash)) in enumerate(zip(inputs, encoders)):
    y = y0 + i*(bh+gap)
    card(55, y, 390, bh, it, idesc, ifill, iout, 28, 21, idash)
    arrow(445, y+bh/2, 505, y+bh/2)
    card(505, y, 445, bh, et, edesc, efill, eout, 28, 21, edash)
    # converge to adapter
    arrow(950, y+bh/2, 1010, 585, (100,116,139), 4)

# Spatial Adapter
box(1010, 300, 360, 570, (255,255,255), BLUE, 26, 5)
text(1190, 326, 'Spatial Adapter', 34, BLUE, True, 'ma')
text(1190, 374, '공간 융합 어댑터', 24, MUTED, False, 'ma')
d.line([1045, 425, 1335, 425], fill=(203,213,225), width=3)
text(1190, 448,
     '출력 격자 / atlas cell이\nquery가 되어\n모든 branch token을\ncross-attention으로 읽음',
     27, INK, False, 'ma', spacing=8)
d.line([1045, 650, 1335, 650], fill=(203,213,225), width=3)
text(1190, 674,
     '다중 해상도 condition map\n+ 장면 context token\n초기·중간·후기 층에 반복 주입',
     24, (58,72,90), False, 'ma', spacing=7)
text(1190, 805, 'branch dropout으로\n특정 입력 의존 방지', 23, ORANGE, True, 'ma', spacing=5)

arrow(1370, 585, 1430, 585, BLUE, 6)

# Shared representation
box(1430, 300, 370, 570, (30,64,175), (30,64,175), 26, 5)
text(1615, 330, '공유 장면 표현', 36, (255,255,255), True, 'ma')
text(1615, 382, '4D foundation model', 25, (191,219,254), False, 'ma')
d.line([1470, 435, 1760, 435], fill=(96,140,220), width=3)
text(1615, 462,
     '공간 + 시간 + 객체를\n하나의 장면 token으로 융합',
     28, (255,255,255), False, 'ma', spacing=9)
text(1615, 575,
     '카메라가 본 곳과\n못 본 곳을 함께 표현',
     26, (219,234,254), False, 'ma', spacing=8)
d.line([1470, 700, 1760, 700], fill=(96,140,220), width=3)
text(1615, 728, '세 head가 같은 표현을\n병렬로 읽음', 27, (255,255,255), True, 'ma', spacing=7)
text(1615, 818, '공식 ORV의 핵심 구조', 23, (191,219,254), False, 'ma')

heads = [
    ('생성 head', 'MeanFlow\n가상 시점 화면을\n빠르게 생성', (255,237,213), ORANGE),
    ('Gaussian head', '4DGS\n시간에 따라 변하는\n3D Gaussian 장면', (220,252,231), TEAL),
    ('Planner head', '미래 주행 경로 예측\nwaypoint / trajectory', (243,232,255), PURPLE),
]
outputs = [
    ('최종 RGB 화면·영상', '후방 8m · 상방 5m\nego 모델 별도 렌더 후 합성', (255,247,237), ORANGE),
    ('렌더 가능한 3D 장면', '시점을 바꿔 다시 렌더\n월드 고정 표현', (240,253,244), TEAL),
    ('주행 경로', '차량이 갈 길 표시\n화면 품질 평가와 별도', (250,245,255), PURPLE),
]
hy = [300, 500, 700]
for (ht, hdesc, hfill, hout), (ot, odesc, ofill, oout), y in zip(heads, outputs, hy):
    arrow(1800, 585, 1860, y+75, (100,116,139), 4)
    card(1860, y, 320, 170, ht, hdesc, hfill, hout, 30, 22)
    arrow(2180, y+85, 2235, y+85)
    card(2235, y, 270, 170, ot, odesc, ofill, oout, 27, 21)

# Training / evaluation strip
box(55, 1035, 2450, 112, (255,255,255), (170,184,201), 20, 3)
text(85, 1055, '학습·검증 신호', 29, BLUE)
text(85, 1098,
     'GT 화면 손실 + 구멍·차선·경계 가중 손실 + hard-negative 대조 손실(틀린 branch를 넣으면 더 나빠져야 함) + branch별 remove/shuffle 대조',
     25, (58,72,90), False)
text(2475, 1055, '입력 사용 인정 조건', 27, ORANGE, True, 'ra')
text(2475, 1098, 'fusion > remove  그리고  fusion > shuffle', 27, INK, True, 'ra')

# Bottom panels
box(55, 1175, 1195, 485, (255,251,235), (217,164,65), 24, 4)
text(90, 1202, '지금 한 것: V 병렬 probe (축소 검증)', 34, (146,64,14))
text(90, 1262,
     '• 공식 ORV 코드·가중치·논문은 아직 미공개 → 구조만 참고한 축소 probe\n'
     '• 병렬 branch 연결이 실제로 도는지 확인했고 화면은 괜찮았음\n'
     '• 결과: SSIM 0.6896\n'
     '• remove / shuffle도 0.6895~0.6896으로 거의 동일\n'
     '• 해석: 최종 화면 점수는 나왔지만, 각 입력 branch를 실제로 썼다는 증거는 없음\n'
     '• 이유 후보: 기하 화면 shortcut이 강해 다른 branch가 없어도 손실이 안 커짐',
     26, (55,65,80), False, spacing=10)

box(1280, 1175, 1225, 485, (236,253,245), GREEN, 24, 4)
text(1315, 1202, '다음: V 본실험 조건 (제대로 검증)', 34, (6,95,70))
text(1315, 1262,
     '• 원본 어안 4대 DINO 특징을 직접 입력하고 geometry shortcut을 약하게 둠\n'
     '• Spatial Adapter를 생성기 초기·중간·후기 층에 반복 주입\n'
     '• branch dropout + hard-negative 대조 손실 + branch별 remove/shuffle\n'
     '• 모든 branch에서 fusion이 remove·shuffle보다 높아야 입력 사용 인정\n'
     '• 게이트: ΔSSIM +0.01 이상 · edge 유지 80% 이상 · coverage 0.85 이상 · 표시50 하락 없음\n'
     '• 감독/렌더/생성 1920 축은 분리 기록하고, 진단 입력 결과는 본선 채택 증거로 쓰지 않음',
     26, (55,65,80), False, spacing=10)

out = os.path.expanduser('~/workspace/projects/reality-view-carla/results/2026-12-31_v_design_diagram/v_full_structure_diagram.png')
img.save(out)
print(out, img.size, os.path.getsize(out))
