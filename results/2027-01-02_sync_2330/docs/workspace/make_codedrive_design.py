#!/usr/bin/env python3
"""CodeDrive 설계 그림 + 우리 실험 대응 (2027-01-02)."""
from PIL import Image, ImageDraw, ImageFont

W, H = 2400, 1750
BG = (250, 248, 243)
INK = (45, 50, 65)
MUTED = (105, 112, 130)
REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else REG, size)

img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)

def text_center(cx, y, s, f, color=INK):
    d.text((cx, y), s, font=f, fill=color, anchor="ma")

def wrap(s, f, maxw):
    lines, cur = [], ""
    for word in s.split(" "):
        t = (cur + " " + word).strip()
        if d.textlength(t, font=f) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur); cur = word
    if cur:
        lines.append(cur)
    return lines

def box(x, y, w, h, fill, edge, title, lines, title_size=34, body_size=27):
    d.rounded_rectangle([x, y, x + w, y + h], radius=28, fill=fill, outline=edge, width=4)
    cx = x + w // 2
    ty = y + 22
    for ln in wrap(title, font(title_size, True), w - 44):
        text_center(cx, ty, ln, font(title_size, True))
        ty += title_size + 10
    ty += 6
    for s in lines:
        for ln in wrap(s, font(body_size), w - 44):
            text_center(cx, ty, ln, font(body_size), (70, 76, 95))
            ty += body_size + 9
        ty += 4
    return (x, y, x + w, y + h)

def arrow(x1, y1, x2, y2, color=(120, 128, 150), width=5):
    d.line([x1, y1, x2, y2], fill=color, width=width)
    d.polygon([(x2, y2), (x2 - 18, y2 - 11), (x2 - 18, y2 + 11)], fill=color)

def varrow(x, y1, y2, color=(150, 140, 190)):
    # dashed vertical connector
    yy = y1
    while yy < y2 - 16:
        d.line([x, yy, x, min(yy + 14, y2 - 16)], fill=color, width=4)
        yy += 26
    d.polygon([(x, y2), (x - 11, y2 - 18), (x + 11, y2 - 18)], fill=color)

# ---- title ----
text_center(W // 2, 42, "CodeDrive 설계 — 구조는 코드로, 겉모습은 생성으로", font(54, True))
text_center(W // 2, 118, "arXiv:2612.48247v1 (2026-12-30) · 3D 장면 구조와 픽셀 렌더링 분리 · 아래 점선 = 우리 실험 대응",
            font(30), MUTED)

# ---- lane labels ----
def lane_label(y, s, color):
    d.rounded_rectangle([40, y, 300, y + 56], radius=16, fill=color)
    text_center(170, y + 10, s, font(30, True), (255, 255, 255))

lane_label(196, "CodeDrive 원본", (110, 130, 190))
lane_label(752, "우리 실험 대응", (90, 160, 130))

# ---- top lane: CodeDrive ----
Y1, BH = 280, 400
cols_x = [60, 445, 830, 1215, 1600, 1985]
BW = 355
top = [
    ((222, 233, 250), (110, 140, 205), "① 실제 주행 로그",
     ["다중 뷰 주행 영상", "기록된 장면"]),
    ((222, 233, 250), (110, 140, 205), "② 구조 추출",
     ["멀티모달 LLM이", "시맨틱 관측 추출", "투영 오차로 검사할", "뷰 선택·추가 관측", "3D 레이아웃 정제"]),
    ((255, 238, 205), (215, 165, 70), "③ 장면 코드",
     ["실행 가능한 코드가", "객체 위치 · 형태 ·", "움직임을 기술", "편집 가능한 3D 상태"]),
    ((255, 226, 220), (215, 120, 100), "④ 코드 편집",
     ["객체 배치 변경", "이동 경로 변경", "카메라 시점 변경", "= 반사실 상태 구성"]),
    ((226, 242, 226), (100, 175, 120), "⑤ 생성 렌더러",
     ["구조 조건을 받아", "겉모습만 합성", "구조는 코드가 고정"]),
    ((232, 226, 248), (145, 125, 205), "⑥ 주행 영상",
     ["편집과 일치하는", "현실적 영상 출력", "nuScenes FVD-16", "평가 최저"]),
]
top_boxes = []
for x, (fill, edge, title, lines) in zip(cols_x, top):
    top_boxes.append(box(x, Y1, BW, BH, fill, edge, title, lines))
for i in range(5):
    arrow(cols_x[i] + BW + 4, Y1 + BH // 2, cols_x[i + 1] - 6, Y1 + BH // 2)

# refinement loop note under box 2-3
text_center(cols_x[1] + BW // 2 + 190, Y1 + BH + 18,
            "반복: 투영 오차가 크면 다시 관측해 레이아웃을 고친다", font(27), MUTED)

# ---- middle lane: our mapping ----
Y2 = 836
mid = [
    ((222, 242, 235), (90, 170, 140), "어안 RGB 4대 + 깊이",
     ["본선 입력", "진단3종은 실차", "가정 팔로 분리"]),
    ((222, 242, 235), (90, 170, 140), "진단3종 전용 인코더",
     ["시맨틱 · 인스턴스 ·", "actor box 각각", "전용 인코더 경유"]),
    ((255, 238, 205), (215, 165, 70), "Zzz 장면 그래프",
     ["장면 그래프 노드", "+ 점유 격자", "= 우리 장면 코드", "미관측만 생성"]),
    ((255, 226, 220), (215, 120, 100), "perturbation 편집",
     ["객체를 일부러 옮김", "출력도 옮겨야", "읽었다는 증거"]),
    ((226, 242, 226), (100, 175, 120), "공간 채널 강제",
     ["위치 지도 형태로", "생성기 층에 직접 주입", "전역 토큰 금지", "관측 고정 · 구멍만", "자차 분리 유지"]),
    ((232, 226, 248), (145, 125, 205), "GT 화면 판정",
     ["뒤 8m · 위 5m 화면", "구멍 SSIM · 경계", "원거리 sharpness"]),
]
for x, (fill, edge, title, lines) in zip(cols_x, mid):
    box(x, Y2, BW, BH, fill, edge, title, lines)
for i in range(5):
    arrow(cols_x[i] + BW + 4, Y2 + BH // 2, cols_x[i + 1] - 6, Y2 + BH // 2,
          color=(110, 165, 140))
for x in cols_x:
    varrow(x + BW // 2, Y1 + BH + 58, Y2 - 8)

# ---- bottom: verdict / caution ----
Y3 = 1300
box(60, Y3, 1120, 360, (255, 243, 214), (215, 170, 80),
    "검증으로 쓸 점 — perturbation 대조군",
    ["코드를 고쳐 객체를 옮겼는데 출력에서도 옮겨지면",
     "생성기가 구조 조건을 진짜 읽는다는 증거",
     "remove · far-shuffle보다 강한 증거 (방향까지 맞아야 함)",
     "분류: 새 대안 아님 — 부품 후보 (Zzz · 진단3종 대조군에 반영)"],
    title_size=36, body_size=29)
box(1220, Y3, 1120, 360, (250, 230, 228), (205, 125, 115),
    "주의 — 그대로 가져오면 안 되는 점",
    ["지표가 다름: nuScenes FVD(영상 품질) ≠ 우리 구멍 SSIM",
     "코드 · 가중치 · 데이터 공개 예정 — 아직 미검증",
     "어안 190° · 깊이 센서 입력 자리 미확인",
     "라이선스 미검증 — 상업 사용 가능 여부 확인 전 채택 금지"],
    title_size=36, body_size=29)

out = "/home/hatch/workspace/projects/reality-view-carla/results/2027-01-02_codedrive_design/codedrive_design.png"
img.save(out)
print(out, img.size)
