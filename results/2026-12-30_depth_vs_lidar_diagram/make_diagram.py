#!/usr/bin/env python3
import math, random
from PIL import Image, ImageDraw, ImageFont

W,H=1600,2420
BG=(248,249,251); INK=(25,32,44); MUT=(95,108,128); LINE=(205,214,226)
BLUE=(37,99,235); BLUE_BG=(232,240,254); ORANGE=(217,119,6); ORANGE_BG=(254,243,226)
GREEN=(22,140,90); GREEN_BG=(231,247,238); RED=(190,50,50)
REG="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
def F(s,b=False): return ImageFont.truetype(BOLD if b else REG,s)
img=Image.new("RGB",(W,H),BG); d=ImageDraw.Draw(img)
def rr(box,r,fill,outline=None,width=2): d.rounded_rectangle(box,radius=r,fill=fill,outline=outline,width=width)
def txt(x,y,s,size=30,bold=False,color=INK,anchor="la"): d.text((x,y),s,font=F(size,bold),fill=color,anchor=anchor)
def wrap(x,y,s,size=28,bold=False,color=INK,lh=42,maxw=680):
    lines=[]
    for para in s.split("\n"):
        cur=""
        for w_ in para.split(" "):
            t=(cur+" "+w_).strip()
            if d.textlength(t,font=F(size,bold))>maxw and cur: lines.append(cur); cur=w_
            else: cur=t
        lines.append(cur)
    for i,l in enumerate(lines): txt(x,y+i*lh,l,size,bold,color)
    return y+len(lines)*lh
def car(cx,cy,scale=1.0,color=(40,48,64)):
    w,h=54*scale,104*scale
    rr([cx-w/2,cy-h/2,cx+w/2,cy+h/2],14*scale,color)
    rr([cx-w/2+8*scale,cy-h/2+22*scale,cx+w/2-8*scale,cy-h/2+52*scale],8*scale,(150,190,230))
    txt(cx,cy+16*scale,"차",int(24*scale),True,(255,255,255),"ma")

txt(60,44,"깊이 센서 vs 라이다 — 뭐가 다른가",52,True)
wrap(60,118,"둘 다 “얼마나 떨어져 있나”를 재지만, 주는 데이터의 모양이 완전히 다릅니다.\n깊이 = 사진 한 장처럼 픽셀마다 거리.  라이다 = 공간에 흩뿌린 점들의 좌표.",29,False,MUT,44,1480)

# panels
for (x0,title,sub,col,bg) in [(60,"깊이 센서 (Depth)","카메라와 같은 방향을 보는 거리 사진",BLUE,BLUE_BG),
                              (830,"라이다 (LiDAR)","레이저를 돌려 쏘는 점 구름",ORANGE,ORANGE_BG)]:
    rr([x0,240,x0+710,1120],24,(255,255,255),LINE,2)
    rr([x0,240,x0+710,360],24,bg)
    d.rectangle([x0,330,x0+710,360],fill=bg)
    txt(x0+36,268,title,40,True,col)
    txt(x0+36,322,sub,26,False,MUT)

# depth schematic: frustum grid
random.seed(7)
cx,cy=415,1010
# frustum
d.polygon([(cx-40,cy-40),(cx+40,cy-40),(cx+300,430),(cx-300,430)],fill=(238,244,255),outline=BLUE,width=3)
# obstacle box
rr([cx+90,560,cx+230,690],10,(255,214,150),(217,119,6),3)
txt(cx+160,600,"앞차",28,True,INK,"ma")
# road lines
d.line([(cx-170,430),(cx-60,cy-40)],fill=(160,175,200),width=5)
d.line([(cx+170,430),(cx+60,cy-40)],fill=(160,175,200),width=5)
# dense grid points inside frustum
for row in range(16):
    t=row/15; y=450+t*500; half=290-t*240
    n=int(26-t*10)
    for i in range(n+1):
        x=cx-half+2*half*i/n
        if cx+90<x<cx+230 and 560<y<690: c=ORANGE
        else: c=BLUE
        d.ellipse([x-4,y-4,x+4,y+4],fill=c)
car(cx,cy,1.0)
txt(cx,384,"카메라 시야 안만 · 픽셀마다 빽빽하게",27,True,BLUE,"ma")

# lidar schematic
cx,cy=1185,730
for r in (110,190,270):
    d.ellipse([cx-r,cy-r,cx+r,cy+r],outline=(235,205,170),width=2)
for k in range(36):
    a=2*math.pi*k/36
    d.line([(cx,cy),(cx+285*math.cos(a),cy+285*math.sin(a))],fill=(250,226,195),width=2)
# obstacle arc points
for k in range(14):
    a=math.radians(-115+k*4)
    for r in (215,245):
        x,y=cx+r*math.cos(a),cy+r*math.sin(a)
        d.ellipse([x-7,y-7,x+7,y+7],fill=RED)
txt(cx-215,500,"앞차에 맞은 점들",27,True,RED,"ma")
# sparse points, denser near
for _ in range(260):
    a=random.uniform(0,2*math.pi); r=55+285*(random.random()**1.6)
    x,y=cx+r*math.cos(a),cy+r*math.sin(a)
    if 860<x<1510 and 400<y<1060:
        d.ellipse([x-5,y-5,x+5,y+5],fill=ORANGE)
car(cx,cy,1.0)
txt(cx,384,"360° 전 방향 · 점과 점 사이는 빈틈",27,True,ORANGE,"ma")
txt(cx,1030,"멀수록 점 간격이 벌어짐",26,False,MUT,"ma")

# data form boxes
rr([96,1160,734,1420],20,BLUE_BG)
txt(130,1186,"주는 데이터",30,True,BLUE)
wrap(130,1236,"1920×1080 격자, 칸마다 거리 1개\n예) (960, 540) 픽셀 → 12.3m\nRGB 사진과 픽셀 단위로 1:1 정렬\n→ 사진 색을 그대로 3D로 올리기 쉬움",28,False,INK,44,570)
rr([866,1160,1504,1420],20,ORANGE_BG)
txt(900,1186,"주는 데이터",30,True,ORANGE)
wrap(900,1236,"점 목록, 점마다 좌표 (x, y, z) + 반사 세기\n예) (12.1, -3.4, 0.8) 인 점 1개\n색 정보 없음 · 사진과 정렬 안 됨\n→ 형태는 알지만 색·차선 무늬는 모름",28,False,INK,44,570)

# comparison table
txt(60,1470,"한눈 비교",38,True)
rows=[("모양","거리 사진 (격자)","점 구름 (좌표 목록)"),
      ("방향","카메라가 보는 쪽만 (어안 4개면 전방위)","한 바퀴 360°"),
      ("빈틈","거의 없음 — 픽셀마다 값","있음 — 빔 사이·먼 곳은 구멍"),
      ("색·무늬","RGB와 정렬돼 색을 붙이기 쉬움","없음 — 형태만"),
      ("차선 위치","거리만으로는 모름 (색 사진이 알려줌)","역시 모름 — 점에 차선 무늬가 없음")]
y=1530
colx=[60,330,960]; colw=[270,630,580]
rr([60,y,1540,y+58],12,(235,239,246))
for i,h in enumerate(["","깊이 센서","라이다"]): txt(colx[i]+24,y+12,h,28,True,INK)
y+=58
for r in rows:
    d.line([(60,y),(1540,y)],fill=LINE,width=2)
    for i,c in enumerate(r):
        wrap(colx[i]+24,y+14,c,27,i==0,INK,38,colw[i]-40)
    y+=92
d.line([(60,y),(1540,y)],fill=LINE,width=2)

# bottom implication
rr([60,y+36,1540,y+300],22,GREEN_BG)
txt(96,y+62,"우리 실험에 대입하면",34,True,GREEN)
wrap(96,y+118,"지금 쓰는 깊이(1920×1080)는 이미 카메라 시야를 픽셀 단위로 빽빽하게 덮고 있어요.\n라이다를 더하면 카메라 밖 방향의 형태는 늘지만, 색과 차선 무늬는 여전히 없습니다.\n즉 병목인 “안 보이는 곳의 차선 위치·색”은 라이다로도 안 풀리고,\n그건 시맨틱(물체 종류 표시)·웨이포인트(도로 중심선) 같은 위치 신호의 몫입니다.",29,False,INK,46,1380)

img.save("/home/hatch/workspace/projects/reality-view-carla/results/2026-12-30_depth_vs_lidar_diagram/depth_vs_lidar_diagram.png")
print("saved",img.size)
