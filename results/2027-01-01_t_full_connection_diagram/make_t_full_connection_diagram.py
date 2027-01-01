from PIL import Image, ImageDraw, ImageFont
W,H=1920,1680
img=Image.new('RGB',(W,H),(248,249,251)); d=ImageDraw.Draw(img)
FB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'; FR='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def f(s,b=True): return ImageFont.truetype(FB if b else FR,s)
def box(x,y,w,h,title,lines,fill,outline=(70,80,95)):
    d.rounded_rectangle([x,y,x+w,y+h],18,fill=fill,outline=outline,width=3)
    d.text((x+w/2,y+16),title,font=f(34),fill=(20,28,40),anchor='ma')
    yy=y+72
    for ln in lines:
        d.text((x+w/2,yy),ln,font=f(25,False),fill=(45,55,70),anchor='ma'); yy+=38
def arrow(x1,y1,x2,y2,label=None,color=(55,90,160)):
    d.line([x1,y1,x2,y2],fill=color,width=6)
    import math
    a=math.atan2(y2-y1,x2-x1)
    for da in (2.65,-2.65):
        d.line([x2,y2,x2+24*math.cos(a+da),y2+24*math.sin(a+da)],fill=color,width=6)
    if label:
        d.rounded_rectangle([ (x1+x2)/2-150,(y1+y2)/2-24,(x1+x2)/2+150,(y1+y2)/2+24],10,fill=(255,255,255),outline=color,width=2)
        d.text(((x1+x2)/2,(y1+y2)/2),label,font=f(23),fill=color,anchor='mm')

d.text((W/2,38),'T안 전체 연결 그림',font=f(52),fill=(15,25,45),anchor='ma')
d.text((W/2,108),'입력 → 병렬 인코더 → 어댑터 → 빈칸 생성 → 관측과 합침 → 렌더링',font=f(30,False),fill=(80,90,105),anchor='ma')

# inputs row
box(70,175,520,190,'① 어안 카메라 4대',['원본 RGB 영상','190° · 1280×720','전·후·좌·우'],(225,238,255))
box(700,175,520,190,'② 깊이 센서 + 자세',['깊이(거리)','카메라 위치·자세·ray','시간 정보'],(225,245,230))
box(1330,175,520,190,'③ 아틀라스 투영',['위에서 본 지도 1536×1536','범위 ±15m','관측 칸 / 구멍 칸 표시'],(255,242,214))
arrow(590,270,700,270); arrow(1220,270,1330,270,'투영')

# branches
box(70,470,820,230,'④-A raw branch (원본 영상 쪽)',['어안 RGB 전용 인코더','DINOv2 토큰 + RGB CNN','색·질감·차선 모양 정보'],(232,240,255))
box(1030,470,820,230,'④-B geometry branch (기하 쪽)',['아틀라스 정렬 RGB + 관측/구멍 마스크','base RGB + xy + LayerNorm + centering','어디가 비었는지 위치 정보'],(235,248,238))
arrow(330,365,330,470); arrow(1590,365,1440,470)
d.text((960,425),'두 branch를 나란히(병렬) 실행',font=f(27),fill=(90,90,90),anchor='ma')

# adapter
box(360,790,1200,210,'⑤ Spatial Adapter (공간 어댑터)',['raw + geometry 토큰을 위치 정보와 함께 합침','patch xy · camera ray · 자세 yaw sin/cos · 시간 · modality','★ 집중할 곳: 구멍 · 경계'],(244,232,255))
arrow(480,700,700,790); arrow(1440,700,1220,790)

# unet + observed lock side
box(1030,1090,820,230,'⑥-A 관측 칸 고정 (생성 안 함)',['카메라로 본 아틀라스 칸은 그대로 복사','생성기가 덮어쓰지 않음','점수의 바탕'],(255,242,214))
box(70,1090,820,230,'⑥-B UNet 빈칸 생성',['구멍 칸만 새로 그림','층 주입 ON: UNet 여러 층에 어댑터 정보','층 주입 OFF: 입구(stem)에만'],(255,232,232))
arrow(1590,365,1590,1090)  # atlas observed down right? will cross; instead left route
# redo visual: cover? keep - label
arrow(960,1000,480,1090,'어댑터 정보 주입')
d.text((1615,735),'관측\n고정\n경로',font=f(24),fill=(160,110,30),anchor='ma')

# merge + render
box(250,1400,650,200,'⑦ 완성 아틀라스 (합침)',['관측 칸 = 원래 값 그대로','구멍 칸 = UNet 생성값으로 교체','경계에서 이어 붙임'],(230,245,255))
box(1080,1400,650,200,'⑧ 최종 렌더링',['차 뒤 8m · 높이 5m 시점','지면 질감 + 비지면 구조 렌더','대표15 0.7285 (현재 1위)'],(225,238,255))
arrow(480,1320,575,1400); arrow(1440,1320,760,1400)
arrow(900,1500,1080,1500,'렌더')

img.save('/home/hatch/workspace/projects/reality-view-carla/results/2027-01-01_t_full_connection_diagram/t_full_connection_diagram.png')
print('saved')
