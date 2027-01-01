from PIL import Image, ImageDraw, ImageFont
import math

W, H = 1920, 1250
img = Image.new("RGB", (W, H), (18, 22, 32))
d = ImageDraw.Draw(img)
FB = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
FR = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
title = ImageFont.truetype(FB, 46)
head = ImageFont.truetype(FB, 29)
body = ImageFont.truetype(FR, 24)
small = ImageFont.truetype(FR, 21)

def box(x, y, w, h, fill, lines, fonts=None, outline=(200,210,230)):
    d.rounded_rectangle([x,y,x+w,y+h],18,fill=fill,outline=outline,width=2)
    ty=y+14
    for i,ln in enumerate(lines):
        f=(fonts or [head]+[body]*9)[i]
        d.text((x+w/2,ty),ln,font=f,fill=(240,244,252),anchor="ma")
        ty+=f.size+10

def arrow(x1,y1,x2,y2,color=(255,205,90)):
    d.line([x1,y1,x2,y2],fill=color,width=5)
    ang=math.atan2(y2-y1,x2-x1)
    for da in (2.7,-2.7):
        d.line([x2,y2,x2+18*math.cos(ang+da),y2+18*math.sin(ang+da)],fill=color,width=5)

d.text((W/2,30),"W2안  W + 미관측 분리 · 정보 많이 입력",font=title,fill=(255,255,255),anchor="ma")
d.text((W/2,92),"W(UVE식 시각 특징 생성)에 관측 고정·구멍/경계만 생성을 적용  ·  Lee 지시 2027-01-01 11:07 KST",font=body,fill=(180,195,220),anchor="ma")

box(40,170,400,150,(38,74,120),["입력 (본선)","어안 RGB 4대 + 깊이 센서","이전 생성 구간8"])
box(40,350,400,170,(30,96,84),["시각 특징 branch ★","DINOv2 토큰 + RGB CNN","깊이 CNN · 시간 특징열","patch xy · ray · modality"])
box(40,550,400,170,(120,60,60),["시맨틱 진단 branch","어디에 무엇이 있나","차선·도로·차·보행자","★ 진단 arm 전용"],outline=(255,150,150))
box(40,750,400,170,(90,80,30),["geometry · pose · 시간","출력 정렬 투영+마스크","pose 전역 token 별도","Δt · ego-motion"])

box(560,300,420,220,(70,90,130),["마스크로 분리 ★","관측 영역: 고정 복사","미관측 구멍+경계 띠만","생성 대상으로 표시"])
box(560,580,420,260,(110,70,130),["조건 분리 주입 ★","시각 특징 → Spatial Adapter","geometry → dense residual","시맨틱 → 전용 인코더 dense","pose/시간 → 전역 token"])

box(1120,300,360,220,(130,84,40),["생성기 (FLUX 계열)","구멍 + 경계 띠만 생성","이전 구간8 warp+노이즈","= 생성기 시작점만"])
box(1120,580,360,180,(50,110,90),["합성","고정 관측 + 생성 구멍","ego Model3 따로 합성"])
box(1580,430,300,220,(60,60,100),["최종 화면","뒤 8m · 높이 5m","대표15 / 표시50","구멍·경계 지표 분리"])

arrow(440,245,560,360)
arrow(440,435,560,650)
arrow(440,635,560,700,(255,150,150))
arrow(440,835,560,760)
arrow(980,410,1120,410)
arrow(980,700,1180,520)
arrow(1300,520,1300,580)
arrow(1480,650,1580,560)

box(40,970,1840,230,(44,52,72),[
 "대조: 시각 특징만 / +geometry / +시맨틱 / +시간 / 전부 · branch별 remove·far-shuffle · prev remove/shuffle/nowarp · 층 주입 ON vs OFF",
 "판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거 · 게이트 F2 0.6230+0.01, 엣지 유지 80%, 표시50 하락 없음 (W 탐침 0.3543 대비도 보고)",
 "주의: 시맨틱은 CARLA 진단 정보라 진단 arm 전용 — 본선 채택 근거 아님. 이전 구간은 adapter가 아니라 생성기 시작점만. atlas 미사용 유지",
 "상태: W2 등록 + 서브1 큐 맨 뒤 투입 (기존 W 재실험·심층 리서치·T2/G3 뒤) · 해상도 축별 표기, native 1920 아니면 명시"],
 fonts=[body,body,body,body])

img.save("/home/hatch/workspace/projects/reality-view-carla/results/2027-01-01_w2_alternative/w2_design_diagram.png")
print("ok")
