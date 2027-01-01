from PIL import Image, ImageDraw, ImageFont
import math
W,H=1920,1350
img=Image.new("RGB",(W,H),(18,22,32)); d=ImageDraw.Draw(img)
FB="/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"; FR="/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
title=ImageFont.truetype(FB,46); head=ImageFont.truetype(FB,29); body=ImageFont.truetype(FR,24)
def box(x,y,w,h,fill,lines,fonts=None,outline=(200,210,230)):
    d.rounded_rectangle([x,y,x+w,y+h],18,fill=fill,outline=outline,width=2); ty=y+14
    for i,ln in enumerate(lines):
        f=(fonts or [head]+[body]*9)[i]; d.text((x+w/2,ty),ln,font=f,fill=(240,244,252),anchor="ma"); ty+=f.size+10
def arrow(x1,y1,x2,y2,color=(255,205,90)):
    d.line([x1,y1,x2,y2],fill=color,width=5); ang=math.atan2(y2-y1,x2-x1)
    for da in (2.7,-2.7): d.line([x2,y2,x2+18*math.cos(ang+da),y2+18*math.sin(ang+da)],fill=color,width=5)
d.text((W/2,30),"X2안 · Y2안  관측/미관측 분리 · 미관측에 정보 많이 입력",font=title,fill=(255,255,255),anchor="ma")
d.text((W/2,92),"관측은 고정 복사, 구멍+경계 띠만 생성  ·  Lee 지시 2027-01-01 11:11 KST  ·  X2는 서브2 큐, Y2는 서브1 큐 맨 뒤",font=body,fill=(180,195,220),anchor="ma")
# X2 left half
box(40,170,880,110,(70,50,110),["X2안 = X + 미관측 분리 (서브2)","깊이·기하·시간·진단 최대, 어안 RGB 비중 낮음"])
box(40,320,400,190,(30,96,84),["geometry · 깊이 branch ★","출력 정렬 투영+관측/구멍 마스크","거리 · xy·LayerNorm·centering","→ dense residual"])
box(520,320,400,190,(90,80,30),["시간 · pose branch","Δt · ego-motion · pose 변화","카메라 자세 · ray · yaw sin/cos","→ 전역 token 별도"])
box(40,550,400,190,(120,60,60),["시맨틱 진단 branch","어디에 무엇이 있나","semantic · map · waypoint · box","★ 진단 arm 전용"],outline=(255,150,150))
box(520,550,400,190,(38,74,120),["어안 RGB 전용 인코더","DINOv2 + RGB CNN","낮은 비중 (0/낮음/기존 축)","→ local / register"])
box(240,790,480,170,(110,70,130),["생성기 (구멍+경계만)","이전 화면 warp+노이즈","= 생성기 시작점만, adapter 아님","층 주입 ON/OFF 둘 다"])
# Y2 right half
box(1000,170,880,110,(50,90,110),["Y2안 = Y + 미관측 분리 (서브1)","ControlNet식 additive dual branch 유지"])
box(1000,320,400,190,(38,74,120),["raw branch ★","어안 RGB 출력 격자 warp/splat","DINOv2 토큰 + RGB CNN","→ additive residual"])
box(1480,320,400,190,(30,96,84),["geometry branch ★","출력 정렬 깊이 투영+마스크+거리","진단 통과 조합 (InfoNCE 0.5만)","→ additive residual"])
box(1000,550,400,190,(90,80,30),["pose · 시간 branch 추가","카메라 자세 · ray · yaw sin/cos","Δt · ego-motion","→ 전역 token 별도"])
box(1480,550,400,190,(120,60,60),["시맨틱 진단 branch 추가","어디에 무엇이 있나","전용 인코더 dense","★ 진단 arm 전용"],outline=(255,150,150))
box(1200,790,480,170,(110,70,130),["생성기 (구멍+경계만)","additive 층 주입 ON/OFF","cross-attention vs additive vs FiLM","condition scale sweep"])
for a in [(240,510,380,790),(720,510,580,790),(240,740,380,800),(720,740,580,800),
          (1200,510,1340,790),(1680,510,1540,790),(1200,740,1340,800),(1680,740,1540,800)]:
    arrow(*a)
arrow(440,740,480,800,(255,150,150)); arrow(1680,740,1600,800,(255,150,150))
box(40,1010,1840,290,(44,52,72),[
 "공통: 마스크로 관측/미관측 분리 — 관측 영역은 고정 복사해 생성기가 건드리지 않고, 미관측 구멍+경계 띠만 생성, ego Model3 따로 합성, 뒤 8m·높이 5m",
 "대조: branch별 remove·far-shuffle · pose 교란 · 관측 고정 ON/OFF(기존 X/Y와 비교) · 층 주입 ON/OFF · X2는 어안 RGB 비중 축, Y2는 additive/FiLM/cross-attention",
 "판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거 · 게이트 대표15 ΔSSIM ≥ +0.01, 엣지 유지 80%, 표시50 하락 없음, 구멍·경계 지표 분리 보고",
 "주의: 시맨틱 진단은 진단 arm 전용이라 본선 채택 근거 아님. 본선 판정은 진단 제외 팔로 따로. 해상도 축별 표기, native 1920 아니면 명시",
 "상태: X2 등록 + 서브2 큐 맨 뒤 (X 보강이 서브2) · Y2 등록 + 서브1 큐 맨 뒤 (Y안이 서브1) · 실행 중 항목 중단 없음"],
 fonts=[body,body,body,body,body])
img.save("/home/hatch/workspace/projects/reality-view-carla/results/2027-01-01_x2_y2_alternative/x2_y2_design_diagram.png")
print("ok")
