from PIL import Image, ImageDraw, ImageFont
import math
W,H=1920,1400
img=Image.new("RGB",(W,H),(18,22,32)); d=ImageDraw.Draw(img)
FB="/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"; FR="/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
title=ImageFont.truetype(FB,44); head=ImageFont.truetype(FB,28); body=ImageFont.truetype(FR,23); small=ImageFont.truetype(FR,21)
def box(x,y,w,h,fill,lines,outline=(200,210,230),fonts=None):
    d.rounded_rectangle([x,y,x+w,y+h],18,fill=fill,outline=outline,width=2); ty=y+12
    for i,ln in enumerate(lines):
        f=(fonts or [head]+[body]*9)[i]
        d.text((x+w/2,ty),ln,font=f,fill=(240,244,252),anchor="ma"); ty+=f.size+9
def arrow(x1,y1,x2,y2,color=(255,205,90)):
    d.line([x1,y1,x2,y2],fill=color,width=5); ang=math.atan2(y2-y1,x2-x1)
    for da in (2.7,-2.7): d.line([x2,y2,x2+18*math.cos(ang+da),y2+18*math.sin(ang+da)],fill=color,width=5)
d.text((W/2,28),"O3안 · G3안  미관측 분리 + 정보 많이 입력 (T2 방식)",font=title,fill=(255,255,255),anchor="ma")
d.text((W/2,88),"관측은 고정 복사, 구멍·경계만 생성 · 조건별 전용 통로 · Lee 지시 2027-01-01 11:03 KST",font=body,fill=(180,195,220),anchor="ma")
# O3 row
box(40,150,330,190,(38,74,120),["O3 바탕: O2","O 기하 화면 (2D)","기존: 전체 화면 보정","O3: 관측/미관측 분리 ★"])
box(430,150,430,190,(30,96,84),["관측 영역 고정 ★","실제로 본 픽셀은 복사","생성기가 안 건드림","ego Model3 따로 합성"])
box(920,150,430,190,(130,84,40),["미관측만 생성 ★","구멍 + 경계 띠만","FLUX 생성기 residual","구멍/경계 지표 따로"])
box(1410,150,470,190,(110,70,130),["정보 많이 입력 (T2처럼)","geometry dense · raw 전용","시맨틱 진단★ · 시간 · pose","층 주입 ON/OFF 둘 다"])
arrow(370,245,430,245); arrow(860,245,920,245); arrow(1350,245,1410,245)
# G3 row
box(40,410,330,190,(38,74,120),["G3 바탕: G2","G Gaussian 렌더 화면","G2: FLUX 전체 보정","G3: 관측/미관측 분리 ★"])
box(430,410,430,190,(30,96,84),["관측 영역 고정 ★","Gaussian 커버리지 높은 곳","alpha·깊이로 마스크","렌더 픽셀 그대로 복사"])
box(920,410,430,190,(130,84,40),["미관측만 생성 ★","커버리지 낮은 구멍·경계","FLUX 생성기 residual","정적/동적 분리 검토"])
box(1410,410,470,190,(110,70,130),["정보 많이 입력 (T2처럼)","geometry dense · raw 전용","시맨틱 진단★ · 시간 · pose","층 주입 ON/OFF 둘 다"])
arrow(370,505,430,505); arrow(860,505,920,505); arrow(1350,505,1410,505)
# common inputs
box(40,670,1840,250,(44,52,72),[
 "공통 입력 통로:  geometry(출력 정렬 투영 RGB+관측/구멍 마스크+거리, xy·LayerNorm·centering) → dense residual",
 "raw 어안 RGB 전용 인코더(DINOv2+CNN) → local/register  ·  pose(카메라 자세·ray·yaw sin/cos) → 전역 token",
 "시간(Δt·ego-motion·이전 화면 memory) → 전역 token, 이전 생성 화면은 warp+노이즈로 생성기 시작점만 (adapter 아님)",
 "시맨틱·map·waypoint·instance·actor box → 전용 인코더, ★진단 arm 전용 (본선 채택 근거 아님)"],
 fonts=[body,body,body,body])
box(40,960,1840,180,(52,44,72),[
 "대조: geometry만 / +시맨틱 / +시간 / 전부 · branch별 remove·far-shuffle · pose 교란 · 관측 고정 ON/OFF · 층 주입 ON/OFF",
 "판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거 · 게이트 ΔSSIM +0.01 · 엣지 유지 80% · 표시50 하락 없음",
 "O3 게이트 기준 O2 최고 0.6864+0.01  ·  G3 게이트 기준 max(G 0.6778, G2 결과)+0.01 (실행 시점 확정)"],
 fonts=[body,body,body])
box(40,1180,1840,170,(30,80,60),[
 "큐 분배 (기존 큐·심층 리서치 항목 뒤, 실행 중 항목 중단 없음)",
 "서브1 맨 뒤:  T2안 (아틀라스+시맨틱 진단·시간·geometry)  →  G3안   |   서브2 맨 뒤:  O3안",
 "근거: T·G 캐시는 서브1, O2 캐시는 서브2에 있어 이동 없이 바로 실행 가능"],
 fonts=[head,body,body])
img.save("/home/hatch/workspace/projects/reality-view-carla/results/2027-01-01_o3_g3_t2_queue/o3_g3_design_diagram.png")
print("ok")
