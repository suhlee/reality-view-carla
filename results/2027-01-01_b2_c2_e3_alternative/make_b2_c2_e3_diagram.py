from PIL import Image, ImageDraw, ImageFont
import math
W,H=1920,1250
img=Image.new("RGB",(W,H),(18,22,32)); d=ImageDraw.Draw(img)
FB="/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"; FR="/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
title=ImageFont.truetype(FB,44); head=ImageFont.truetype(FB,28); body=ImageFont.truetype(FR,23); small=ImageFont.truetype(FR,21)
def box(x,y,w,h,fill,lines,fonts=None,outline=(200,210,230)):
    d.rounded_rectangle([x,y,x+w,y+h],18,fill=fill,outline=outline,width=2); ty=y+14
    for i,ln in enumerate(lines):
        f=(fonts or [head]+[body]*9)[i]; d.text((x+w/2,ty),ln,font=f,fill=(240,244,252),anchor="ma"); ty+=f.size+9
def arrow(x1,y1,x2,y2,color=(255,205,90)):
    d.line([x1,y1,x2,y2],fill=color,width=5); ang=math.atan2(y2-y1,x2-x1)
    for da in (2.7,-2.7): d.line([x2,y2,x2+18*math.cos(ang+da),y2+18*math.sin(ang+da)],fill=color,width=5)
d.text((W/2,28),"B2 · C2 · E3안  미관측 분리 · 정보 많이 입력",font=title,fill=(255,255,255),anchor="ma")
d.text((W/2,88),"관측 고정, 구멍+경계만 생성  ·  E2는 기존 이전 화면 안이라 미관측 분리판은 E3로 구분  ·  Lee 지시 2027-01-01 11:08 KST",font=body,fill=(180,195,220),anchor="ma")
# three columns
cols=[(40,(38,74,120),"B2안 — B 기반",["윤곽/BEV ControlNet","SDXL 생성","관측 고정 복사","구멍+경계만 생성","게이트 B최고 0.4676+0.01"]),
(660,(30,96,84),"C2안 — C 기반",["위치손실 C 구조","SDXL 주변만 생성","관측 고정 복사","구멍+경계만 생성","게이트 C 0.5489+0.01"]),
(1280,(110,70,130),"E3안 — E/E2 기반",["E 병렬 + 이전 화면","이전 화면 warp+노이즈","= 생성기 시작점만","구멍+경계만 생성","게이트 E2 0.5662+0.01"])]
for x,fill,t,lines in cols:
    box(x,150,600,250,fill,[t]+lines)
    arrow(x+300,400,x+300,470)
box(40,470,1840,210,(70,90,130),["공통: 마스크로 관측 / 미관측 분리 ★","실제로 본 관측 영역은 고정 복사 — 생성기가 다시 만들지 않음","못 본 구멍 + 경계 띠만 생성 · ego Model3 따로 합성 · 최종 뒤 8m · 높이 5m"])
box(40,710,1840,230,(90,80,30),["정보 많이 입력 — 조건별 전용 통로 (조건 분리 주입)","geometry: 출력 정렬 깊이 투영 RGB+마스크+거리, xy·LayerNorm·centering → dense residual","raw 어안 RGB: 전용 인코더(DINOv2+CNN) local/register · 시간·pose: 전역 token 별도 branch","시맨틱 진단(어디에 무엇이 있나): 전용 인코더 dense, ★ 진단 arm 전용 — 본선 채택 근거 아님"])
box(40,970,1840,230,(44,52,72),["대조: geometry만 / +시맨틱 / +시간 / 전부 · branch별 remove·far-shuffle · pose 교란 · 층 주입 ON vs OFF","판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거 · 엣지 유지 80%, 표시50 하락 없음","구멍·경계 영역 SSIM/edge 따로 보고 · 대표15/표시50 사진·동영상 보고","상태: B2·C2·E3 등록 + 메인 큐 맨 뒤 투입 · 생성 768 먼저, 측정된 실패 시에만 512 fallback 표기"],fonts=[body,body,body,body])
img.save("/home/hatch/workspace/projects/reality-view-carla/results/2027-01-01_b2_c2_e3_alternative/b2_c2_e3_design_diagram.png")
print("ok")
