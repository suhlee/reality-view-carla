from PIL import Image, ImageDraw, ImageFont

W, H = 1600, 1180
img = Image.new("RGB", (W, H), (18, 20, 26))
d = ImageDraw.Draw(img)
F = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
def font(s): return ImageFont.truetype(F, s, index=2)  # KR
title, big, mid, small = font(44), font(30), font(25), font(22)

d.text((50, 36), "T안 — 3D 공간 생성 (기하+생성)", font=title, fill=(240,240,245))
d.text((50, 96), "화면 픽셀이 아니라 3D 자체를 생성 → 시점 자유 · 자글거림 구조 해결", font=mid, fill=(170,180,200))

def box(x, y, w, h, head, lines, color):
    d.rounded_rectangle([x, y, x+w, y+h], 16, fill=(30,34,44), outline=color, width=3)
    d.text((x+20, y+14), head, font=big, fill=color)
    for i, ln in enumerate(lines):
        d.text((x+20, y+62+i*34), ln, font=small, fill=(225,228,235))

def arrow(x1, y1, x2, y2):
    d.line([x1, y1, x2, y2], fill=(200,205,220), width=4)
    d.polygon([(x2, y2), (x2-16, y2-9), (x2-16, y2+9)], fill=(200,205,220))

GREEN, PURPLE, BLUE, ORANGE = (90,210,140), (190,140,255), (110,180,255), (255,180,90)

box(50, 170, 330, 190, "입력 (측정)", ["어안 4대 RGB 1920", "깊이 센서 1920", "자차 자세 (정확)"], GREEN)
arrow(385, 265, 445, 265)
box(450, 170, 380, 190, "월드 정렬 아틀라스", ["±15m 지면 격자 투영", "관측 색·높이·마스크", "과거 프레임 누적"], BLUE)
arrow(835, 265, 895, 265)
box(900, 170, 380, 190, "3D 생성 (미관측만)", ["FLUX 인페인팅 / 학습 완성", "관측 셀은 원본 고정", "구멍 가우시안 (T-G)"], PURPLE)
arrow(1285, 265, 1345, 265)
box(1350, 170, 200, 190, "완성 3D", ["월드 좌표", "고정", "증분 갱신"], ORANGE)

# render viewpoints
d.text((50, 420), "결정론적 렌더러 — 같은 완성 3D를 임의 시점으로 실시간 렌더", font=big, fill=(240,240,245))
for i, (t, s) in enumerate([("후방 8m · 상방 5m", "기본 화면 (대표15 판정)"),
                            ("옆 시점", "질감이 자리에 붙어 있음"),
                            ("높은 시점 / 궤적 영상", "시점 자유 육안 검증")]):
    x = 50 + i*510
    box(x, 480, 470, 130, t, [s], GREEN)
    d.line([1450, 365, 1450, 405, x+235, 405, x+235, 475], fill=(120,128,145), width=3)

box(50, 660, 720, 200, "기존 화면 생성 (O2/G2 FLUX · F안)", [
    "완성 화면 2D 픽셀을 보정 → 그 시점 전용",
    "시점 이동 묶임 · 프레임마다 재생성 → 자글거림",
    "O2 FLUX 최고 0.6790 (+0.0044, 게이트 미달)"], (255,120,120))
box(830, 660, 720, 200, "T안", [
    "3D 아틀라스·가우시안을 생성 → 월드 고정",
    "시점 자유 · 생성은 증분, 렌더만 실시간",
    "비지면(옆차 등)은 관측 그대로, 지면만 생성"], PURPLE)

d.text((50, 900), "실행 순서: 0 데이터 감사 → 1 오라클 상한 → 2 FLUX 아틀라스 → 3 학습 완성 → 4 구멍 가우시안 → 5 시점·속도 검증",
       font=mid, fill=(240,240,245))
d.text((50, 950), "게이트: 대표15 +0.01 · 엣지 80% · 표시50 하락 없음 + 시점 이동 고정 · 자글거림 감소",
       font=mid, fill=(170,180,200))
d.text((50, 1000), "O2 큐 Q7(UV 인페인팅)은 T안 2단계로 흡수 권고 · 등록 2026-12-30 02:41 KST Lee 승인",
       font=small, fill=(150,158,175))
img.save("/home/hatch/workspace/projects/reality-view-carla/results/2026-12-30_t_3d_space_generation/t_diagram.png")
print("ok")
