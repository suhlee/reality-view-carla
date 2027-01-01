from PIL import Image, ImageDraw, ImageFont

W, H = 1600, 900
img = Image.new("RGB", (W, H), (18, 22, 32))
d = ImageDraw.Draw(img)
FB = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
FR = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
title = ImageFont.truetype(FB, 44)
head = ImageFont.truetype(FB, 30)
body = ImageFont.truetype(FR, 25)
small = ImageFont.truetype(FR, 22)

def box(x, y, w, h, fill, lines, fonts=None):
    d.rounded_rectangle([x, y, x + w, y + h], 18, fill=fill, outline=(200, 210, 230), width=2)
    ty = y + 16
    for i, ln in enumerate(lines):
        f = (fonts or [head] + [body] * 9)[i]
        d.text((x + w / 2, ty), ln, font=f, fill=(240, 244, 252), anchor="ma")
        ty += f.size + 12

def arrow(x1, y1, x2, y2, label=None):
    d.line([x1, y1, x2, y2], fill=(255, 205, 90), width=5)
    d.polygon([(x2, y2), (x2 - 16, y2 - 8), (x2 - 16, y2 + 8)], fill=(255, 205, 90))
    if label:
        d.text(((x1 + x2) / 2, (y1 + y2) / 2 - 34), label, font=small,
               fill=(255, 225, 150), anchor="ma")

d.text((W / 2, 36), "Y안  ControlNet식 additive dual branch", font=title,
       fill=(255, 255, 255), anchor="ma")
d.text((W / 2, 98), "정렬 조건은 attention으로 찾게 하지 말고 층에 직접 더한다",
       font=body, fill=(180, 195, 220), anchor="ma")

box(40, 180, 340, 190, (38, 74, 120),
    ["raw branch", "원본 어안 RGB", "출력 격자 warp/splat", "DINOv2 + RGB CNN"])
box(40, 430, 340, 210, (30, 96, 84),
    ["geometry branch", "출력 정렬 깊이 투영", "관측/구멍 마스크 · 거리", "진단 통과 조합 적용", "InfoNCE 0.5만"])
box(560, 290, 380, 220, (110, 70, 130),
    ["multi-scale additive ★", "dense residual 직접 더하기", "zero convolution", "층 주입 ON/OFF 둘 다"])
box(1120, 290, 420, 220, (130, 84, 40),
    ["생성기 (주변만)", "관측 고정 · 구멍/경계 집중", "ego Model3 따로 합성", "attention은 비정렬 보조만"])

arrow(380, 275, 560, 360)
arrow(380, 535, 560, 450)
arrow(940, 400, 1120, 400, "additive")

box(40, 700, 1520, 150, (44, 52, 72),
    ["대조: 같은 인코더 cross-attention vs additive vs FiLM · condition scale sweep · remove/far-shuffle/hard-shuffle",
     "판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거 · 게이트 ΔSSIM ≥ +0.01, 엣지 ≥ 80%",
     "상태: 등록만 완료 (2027-01-01) · 큐 투입/서버 배정은 Lee 지시 대기"],
    fonts=[body, body, body])

img.save("/home/hatch/workspace/projects/reality-view-carla/results/2027-01-01_y_alternative/y_design_diagram.png")
print("ok")
