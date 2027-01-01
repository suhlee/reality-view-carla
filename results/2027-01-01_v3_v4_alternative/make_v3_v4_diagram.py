from PIL import Image, ImageDraw, ImageFont
W,H=1920,1500
img=Image.new("RGB",(W,H),(18,24,38)); d=ImageDraw.Draw(img)
FB="/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"; FR="/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
title=ImageFont.truetype(FB,42); head=ImageFont.truetype(FB,27); body=ImageFont.truetype(FR,22); small=ImageFont.truetype(FR,20)
def box(x,y,w,h,fill,lines,outline=(200,210,230)):
    d.rounded_rectangle([x,y,x+w,y+h],18,fill=fill,outline=outline,width=2)
    ty=y+14
    for i,ln in enumerate(lines):
        f=head if i==0 else body
        d.text((x+w/2,ty),ln,font=f,fill=(240,244,252),anchor="ma"); ty+=f.size+8
def arrow(x1,y1,x2,y2,color=(150,180,230)):
    d.line([x1,y1,x2,y2],fill=color,width=4)
    d.polygon([(x2,y2),(x2-14,y2-7),(x2-14,y2+7)],fill=color)

d.text((W/2,26),"V3안 · V4안  미관측만 생성 + 미관측에 정보 최대 입력",font=title,fill=(255,255,255),anchor="ma")
d.text((W/2,84),"관측은 고정 복사, 구멍·경계 띠만 생성 · Lee 지시 2027-01-01 11:06 KST",font=body,fill=(180,195,220),anchor="ma")

# 공통 입력 정보 (최대)
box(60,130,1800,190,(38,52,84),["미관측에 최대한 주는 정보 (조건별 전용 통로 분리)",
 "geometry: 출력 정렬 깊이 투영 RGB+관측/구멍 마스크+거리+4DGS 커버리지(alpha) → dense residual",
 "raw 어안 RGB 전용 인코더(DINOv2+CNN) → local/register   ·   pose branch 별도(자세·ray·yaw sin/cos) → 전역 token",
 "시간 branch(시각·Δt·ego-motion) → 전역 token   ·   시맨틱·map·waypoint·instance·actor box 전용 인코더 ★진단 arm 전용"])

# V3 row
d.text((60,345),"V3안 = V2 기반 (이전 생성 화면 있음)",font=head,fill=(140,220,170))
box(60,390,400,210,(30,70,55),["입력","어안 RGB 4대+깊이 센서","병렬 인코더+Spatial Adapter","공유 장면 표현"])
box(520,390,400,210,(30,70,55),["이전 생성 구간 8프레임","ego-motion warp 정렬","노이즈 섞어 생성기 시작점만","adapter로는 넣지 않음"])
box(980,390,420,210,(90,60,30),["관측 / 미관측 분리","관측 픽셀 고정 복사","구멍+경계 띠만","MeanFlow 생성 헤드 residual"],outline=(255,190,110))
box(1460,390,400,210,(30,70,55),["합성·출력","고정 관측+생성 구멍","4DGS 렌더+Planner 유지","ego Model3 따로 합성","뒤 8m·높이 5m"])
for x in (460,920,1400): arrow(x,495,x+60,495)
d.text((960,620),"층 주입 ON/OFF 둘 다 · 1프레임 vs 8프레임 vs 8+최신 층 주입 · prev remove/shuffle/nowarp 대조",font=small,fill=(180,195,220),anchor="ma")

# V4 row
d.text((60,675),"V4안 = V 기반 (이전 생성 화면 없음 — V3와 차이 이것뿐)",font=head,fill=(140,190,255))
box(60,720,400,210,(35,55,95),["입력","어안 RGB 4대+깊이 센서","병렬 인코더+Spatial Adapter","공유 장면 표현"])
box(520,720,400,210,(55,55,70),["이전 화면 없음","생성기 시작점 비움","시간·pose 정보만 전역 token","V3와 이전 화면 기여 분리"])
box(980,720,420,210,(90,60,30),["관측 / 미관측 분리","관측 픽셀 고정 복사","구멍+경계 띠만","MeanFlow 생성 헤드 residual"],outline=(255,190,110))
box(1460,720,400,210,(35,55,95),["합성·출력","고정 관측+생성 구멍","4DGS 렌더+Planner 유지","ego Model3 따로 합성","뒤 8m·높이 5m"])
for x in (460,920,1400): arrow(x,825,x+60,825)
d.text((960,950),"층 주입 ON/OFF 둘 다 · 그 외 조건 V3와 동일하게 맞춰 이전 화면 효과만 분리",font=small,fill=(180,195,220),anchor="ma")

box(60,1010,1800,300,(38,52,84),["대조·판정 (공통)",
 "geometry만 / +시맨틱(진단) / +시간 / 전부 · branch별 remove·far-shuffle · pose 교란 · 관측 고정 ON/OFF(기존 V/V2 전체 생성과 비교)",
 "fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거 · 구멍/경계 영역 SSIM·edge 분리 보고",
 "게이트: V/V2 최고 대표15 0.6802+0.01=0.6902 · edge retention 80% · 표시50 하락 없음 · 사진/동영상",
 "본선 판정은 진단 제외 팔로 따로, 시맨틱 포함 결과는 진단 상한 · 서브2 큐 맨 뒤 V3 → V4 순서"])
d.text((W/2,1360),"공식 MeanFlow 가중치 미확인 시 평균속도 목적함수 reduced로 표기 · 감독/렌더 해상도 축별 표기(native 1920 아니면 명시)",font=small,fill=(150,165,195),anchor="ma")
img.save("/home/hatch/workspace/projects/reality-view-carla/results/2027-01-01_v3_v4_alternative/v3_v4_design_diagram.png")
print("saved")
