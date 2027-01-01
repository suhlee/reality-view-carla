from PIL import Image, ImageDraw, ImageFont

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
    # simple head toward direction
    import math
    ang=math.atan2(y2-y1,x2-x1)
    for da in (2.7,-2.7):
        d.line([x2,y2,x2+18*math.cos(ang+da),y2+18*math.sin(ang+da)],fill=color,width=5)

d.text((W/2,30),"T2안  아틀라스 + 시맨틱 진단 · 시간 · geometry",font=title,fill=(255,255,255),anchor="ma")
d.text((W/2,92),"T안(관측 고정·구멍만 생성)에 조건별 전용 통로로 정보를 더한다  ·  Lee 지시 2027-01-01 11:00 KST",font=body,fill=(180,195,220),anchor="ma")

# inputs left
box(40,170,400,150,(38,74,120),["입력 (본선)","어안 RGB 4대 + 깊이 센서","카메라 위치/자세 · ray"])
box(40,350,400,170,(30,96,84),["geometry branch ★","아틀라스 정렬 투영 RGB","관측/구멍 마스크 · 거리","xy·LayerNorm·centering"])
box(40,550,400,170,(120,60,60),["시맨틱 진단 branch","어디에 무엇이 있나","차선·도로·차·보행자","★ 진단 arm 전용"],outline=(255,150,150))
box(40,750,400,170,(90,80,30),["시간 branch","프레임 시각 · Δt","ego-motion 변화","이전 아틀라스 memory"])

# middle atlas + adapter
box(560,300,420,220,(70,90,130),["아틀라스 (위에서 본 지도)","1536×1536 · ±15m","관측 칸 고정 복사","구멍 칸만 비워 둠"])
box(560,580,420,260,(110,70,130),["조건 분리 주입 ★","geometry → dense residual","시맨틱 → 전용 인코더 dense","시간/pose → 전역 token","층 주입 ON/OFF 둘 다"])

# right unet + render
box(1120,300,360,220,(130,84,40),["아틀라스 UNet","구멍 + 경계 띠만 생성","집중: 구멍·경계","관측 칸은 안 건드림"])
box(1120,580,360,180,(50,110,90),["완성 아틀라스","관측 + 생성 구멍 합성","ego Model3 따로 합성"])
box(1580,430,300,220,(60,60,100),["렌더링","뒤 8m · 높이 5m","최종 화면","대표15 / 표시50"])

arrow(440,245,560,360)
arrow(440,435,560,650)
arrow(440,635,560,700,(255,150,150))
arrow(440,835,560,760)
arrow(980,410,1120,410)
arrow(980,700,1180,520)
arrow(1300,520,1300,580)
arrow(1480,650,1580,560)

box(40,970,1840,230,(44,52,72),[
 "대조: geometry만 / +시맨틱 / +시간 / 전부 · branch별 remove·far-shuffle · pose 교란(RoboGeo) · 층 주입 ON vs OFF",
 "판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거 · 게이트 T 0.7285+0.01, 엣지 유지 80%, 표시50 하락 없음",
 "주의: 시맨틱은 CARLA 진단 정보라 진단 arm 전용 — 본선 채택 근거 아님. 본선은 geometry+시간만으로 따로 판정",
 "상태: T2 등록만 완료 · 큐 투입/서버 배정은 Lee 지시 대기 (서브1 T 계열 뒤 후보)"],
 fonts=[body,body,body,body])

img.save("/home/hatch/workspace/projects/reality-view-carla/results/2027-01-01_t2_alternative/t2_design_diagram.png")
print("ok")
