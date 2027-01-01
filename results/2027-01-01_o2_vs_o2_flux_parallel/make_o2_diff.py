from PIL import Image, ImageDraw, ImageFont
W,H=1800,1150
img=Image.new("RGB",(W,H),(248,249,251)); d=ImageDraw.Draw(img)
F="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FB="/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
def f(s,b=False): return ImageFont.truetype(FB if b else F,s)
def box(x,y,w,h,fill,outline=(90,100,115),r=18):
    d.rounded_rectangle([x,y,x+w,y+h],r,fill=fill,outline=outline,width=3)
def txt(x,y,s,size=30,b=False,color=(25,30,40),anchor="la"):
    d.text((x,y),s,font=f(size,b),fill=color,anchor=anchor)
def center(x,y,s,size=30,b=False,color=(25,30,40)):
    d.text((x,y),s,font=f(size,b),fill=color,anchor="ma")
def arrow(x1,y1,x2,y2,color=(70,80,95)):
    d.line([x1,y1,x2,y2],fill=color,width=5)
    d.polygon([(x2,y2),(x2-14,y2-8),(x2-14,y2+8)],fill=color)
def varrow(x,y1,y2,color=(70,80,95)):
    d.line([x,y1,x,y2],fill=color,width=5)
    d.polygon([(x,y2),(x-8,y2-14),(x+8,y2-14)],fill=color)

txt(60,40,"O2와 O2 FLUX 병렬 — 무엇이 다른가",44,True)
txt(60,100,"O2는 대안(안) 이름, FLUX 병렬은 그 O2를 구현하는 생성기·구조 방식입니다. 별개 안이 아닙니다.",30,color=(80,90,105))

# left panel
box(50,160,820,640,(255,255,255))
txt(80,185,"O2안 (원래)",38,True,(30,90,160))
txt(80,235,"O 기하 화면을 마지막 2D 픽셀 단계에서 생성으로 보정",28)
# flow left
box(110,300,300,110,(225,238,252)); center(260,320,"어안 RGB 4대 + 깊이",30,True); center(260,360,"O안: 메시+텍스처 기하",26)
arrow(420,355,480,355)
box(490,300,320,110,(255,243,214)); center(650,320,"기하 화면 (2D)",30,True); center(650,360,"관측 영역은 이미 완성",26)
varrow(650,420,470)
box(490,480,320,110,(255,228,228)); center(650,500,"생성 보정 (2D)",30,True); center(650,540,"흐림·구멍·경계만 손봄",26)
arrow(480,535,420,535)
box(110,480,300,110,(226,245,226)); center(260,500,"최종 화면",30,True); center(260,540,"ego 차 따로 합성",26)
txt(80,630,"지금까지 최고: Q14 semlane 대표15 0.6864",30,True)
txt(80,675,"입력은 주로 기하 화면 한 장. 조건을",28)
txt(80,715,"하나씩 얹는 순차 방식이라 입력이",28)
txt(80,755,"읽히는지 증거가 약했음 (sem−cond +0.0001)",28)

# right panel
box(930,160,820,640,(255,255,255))
txt(960,185,"O2 FLUX 병렬 (지금 서브2 실행 중)",38,True,(160,60,30))
txt(960,235,"같은 O2를 FLUX 생성기 + 병렬 인코더로 다시 구현",28)
box(980,300,340,100,(225,238,252)); center(1150,318,"raw branch",30,True); center(1150,356,"원본 어안 RGB DINOv2+CNN",24)
box(1360,300,340,100,(255,243,214)); center(1530,318,"geometry branch",30,True); center(1530,356,"깊이+기하 투영+마스크",24)
varrow(1150,410,455); varrow(1530,410,455)
box(1080,465,520,95,(240,230,255)); center(1340,483,"Spatial Adapter",30,True); center(1340,521,"위치·ray·자세·시간 붙여 융합",24)
varrow(1340,570,615)
box(1080,625,520,95,(255,228,228)); center(1340,643,"FLUX.1 schnell 생성기",30,True); center(1340,681,"여러 층에 주입 (ON/OFF 비교)",24)
txt(960,730,"상태: 서브2 학습 중 (step50 loss 0.968)",28,True)
txt(960,765,"점수 아직 없음 · 768 캐시, 1920 아님",28)

# bottom table
box(50,830,1700,270,(255,255,255))
rows=[("구분","O2안","O2 FLUX 병렬"),
("무엇","대안 이름 (기하+생성)","O2의 한 구현 방식"),
("생성기","기존 보정 생성","FLUX.1 schnell"),
("입력 경로","기하 화면 중심, 순차 추가","raw+geometry 병렬 → 어댑터 → 층 주입"),
("판정","0.6864, 게이트 미달","fusion > remove·far-shuffle일 때만 입력 증거")]
y=855
for i,(a,b,c) in enumerate(rows):
    bold=(i==0)
    txt(80,y,a,27,bold); txt(330,y,b,27,bold); txt(930,y,c,27,bold)
    y+=46
    if i<4: d.line([70,y-8,1730,y-8],fill=(220,225,232),width=2)
out="/home/hatch/workspace/projects/reality-view-carla/results/2027-01-01_o2_vs_o2_flux_parallel/o2_vs_o2_flux_parallel.png"
img.save(out); print(out)
