from PIL import Image, ImageDraw, ImageFont
import os
W,H=2400,1700
img=Image.new('RGB',(W,H),(248,250,252)); d=ImageDraw.Draw(img)
F="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
def font(s): return ImageFont.truetype(F,s)
def box(x,y,w,h,fill,outline=(100,116,139),r=18):
    d.rounded_rectangle([x,y,x+w,y+h],r,fill=fill,outline=outline,width=3)
def text(x,y,s,size=30,color=(15,23,42),anchor="la"):
    d.multiline_text((x,y),s,font=font(size),fill=color,anchor=anchor,spacing=6)
def center(x,y,w,s,size=30,color=(15,23,42)):
    d.multiline_text((x+w/2,y),s,font=font(size),fill=color,anchor="ma",align="center",spacing=6)

text(W/2,28,"이전 설계 vs 보강된 설계 — 전체 보강 목록 포함 (v2)",44,anchor="ma")
# left
box(40,110,720,1080,(254,226,226),(185,28,28))
center(40,130,720,"이전 설계 (실패 구조)",38,(153,27,27))
left=[
"어안 RGB 4대 + 깊이 센서",
"↓",
"기하 화면 / 이전 화면 shortcut 바탕\n(정답 대부분을 이미 제공)",
"↓",
"조건 하나씩 순차 추가\n채널 concat (전용 인코더 없음)",
"↓",
"위치 약한 어댑터 토큰\npatch xy·ray·pose 없음/약함",
"↓",
"전체 화면 재생성\n관측 영역까지 다시 그림",
"↓",
"결과: remove/shuffle ≈ fusion\n입력 사용 증거 없음\nattention 균일, geometry cosine ≈0.999",
]
y=200
for s in left:
    if s=="↓": center(40,y,720,s,34); y+=48
    else:
        h=118 if "\n" in s else 64
        box(80,y,640,h,(255,255,255),(252,165,165)); center(80,y+12,640,s,29); y+=h+10

# right
box(800,110,1560,1080,(220,252,231),(22,163,74))
center(800,130,1560,"보강된 설계 (지금 큐에 적용)",38,(21,101,52))
# columns inside right: inputs -> encoders -> adapter -> generator -> composite
cols=[
 ("입력\n(조건별 분리)","raw 어안 RGB\ngeometry 깊이 투영\n+관측/구멍 마스크\npose·시간\n진단 semantic 등★\n이전 생성 화면"),
 ("병렬 전용 인코더\n(raw+geometry 중심)","raw: DINOv2+CNN\nlocal/register 통로\ngeometry: dense residual\npose: 전역 token\n진단: 전용 인코더★\n시간: 전역 token"),
 ("Spatial Adapter\n+ register token","patch xy·camera ray\ncamera pose·yaw sin/cos\n시간·modality embedding\n출력 화면 정렬 투영\nbranch dropout\nfar-shuffle 대조"),
 ("생성기\n층 주입 ON/OFF 둘 다","조건 분리 주입\nadditive/dense residual\n최신 특징 층 주입\n주입 RMS/hidden RMS 기록\nhard-negative·InfoNCE 0.5\n위치손실·flow loss"),
 ("합성\n관측 고정","관측 영역 고정 복사\n구멍+경계 띠만 생성\nego Model3 따로 합성\n이전 화면: warp+노이즈\n생성기 시작점만\n(adapter 아님)"),
]
x=830
for title,body in cols:
    box(x,200,288,620,(255,255,255),(134,239,172))
    center(x,215,288,title,27,(21,101,52))
    d.line([x+15,300,x+273,300],fill=(134,239,172),width=3)
    center(x,320,288,body,22)
    if x<2100:
        text(x+288,480,"›",44,(22,163,74),anchor="ma")
    x+=306

box(830,850,1500,300,(240,253,244),(134,239,172))
center(830,865,1500,"판정·진단 표준 (보강에 포함)",30,(21,101,52))
center(830,915,1500,"본학습 전: correct vs far-shuffle cosine · branch gradient · attention entropy · 8장면 overfit\n"
"geometry 진단 통과 조합: base RGB + xy embedding + LayerNorm + token centering + far-scene InfoNCE 0.5만 (aux 재구성 제외)\n"
"입력 사용 증거: fusion > remove 이고 fusion > far-shuffle  |  게이트 ΔSSIM ≥ +0.01 · 엣지 유지 80% · 표시50 하락 없음\n"
"★ 진단 semantic/map/waypoint/instance/actor box는 진단 arm 전용 — 본선 채택 근거 아님",25)

# bottom timeline all reinforcements
box(40,1220,2320,430,(239,246,255),(59,130,246))
center(40,1240,2320,"보강 순서 전체 (어제부터 지금까지)",36,(30,64,175))
steps=[
"1 전용 인코더\n(입력 종류마다)",
"2 병렬 인코더 +\nSpatial Adapter",
"3 raw+geometry\n두 branch 축소",
"4 어댑터 전달\nxy·ray·pose",
"5 geometry 진단\nInfoNCE 0.5",
"6 층 주입 ON/OFF\n둘 다 매번 비교",
"7 이전 화면 warp\n구간8·최신 층",
"8 관측 고정\n구멍·경계만 생성",
"9 pose branch +\n조건별 통로 분리",
"10 register token\n조건 분리 주입",
"11 flow·pose 교란\nBCC·Self-Forcing",
"12 ego 따로 합성\n1920 축 표기",
]
x=65
for s in steps:
    box(x,1320,175,190,(255,255,255),(147,197,253))
    center(x,1345,175,s,20)
    if x<2200: text(x+175,1395,"›",36,(59,130,246),anchor="ma")
    x+=190
center(40,1545,2320,"핵심: 조건을 읽지 않아도 점수가 유지되던 구조를, 관측 고정·구멍만 생성·통로 분리·층 주입 대조로 입력 사용을 강제·측정하는 구조로 바꿈",27,(30,64,175))

out=os.path.expanduser("~/workspace/projects/reality-view-carla/results/2027-01-01_before_after_design/before_after_design_v2.png")
img.save(out); print(out)
