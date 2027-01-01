from PIL import Image, ImageDraw, ImageFont
import os, math
BASE=os.path.expanduser("~/workspace/projects/reality-view-carla/results/2027-01-01_before_after_design")
F="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FB="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
def font(s,b=False):
    try: return ImageFont.truetype(FB if b else F,s)
    except: return ImageFont.truetype(F,s)
def shade(c,f):
    return tuple(max(0,min(255,int(v*f))) for v in c)
def slab(d,x,y,w,h,depth,fill,outline=(71,85,105),width=3):
    # top face
    d.polygon([(x,y),(x+depth,y-depth),(x+w+depth,y-depth),(x+w,y)],fill=shade(fill,1.12),outline=outline,width=width)
    # right face
    d.polygon([(x+w,y),(x+w+depth,y-depth),(x+w+depth,y+h-depth),(x+w,y+h)],fill=shade(fill,0.82),outline=outline,width=width)
    # front
    d.rounded_rectangle([x,y,x+w,y+h],14,fill=fill,outline=outline,width=width)
def txt(d,x,y,s,size=28,color=(15,23,42),anchor="la",bold=False,spacing=6):
    d.multiline_text((x,y),s,font=font(size,bold),fill=color,anchor=anchor,align="center" if anchor=="ma" else "left",spacing=spacing)
def center(d,x,y,w,s,size=28,color=(15,23,42),bold=False):
    txt(d,x+w/2,y,s,size,color,"ma",bold)
def arrow(d,x1,y1,x2,y2,color=(37,99,235),width=8):
    d.line([x1,y1,x2,y2],fill=color,width=width)
    ang=math.atan2(y2-y1,x2-x1); L=26
    for a in (ang+2.65,ang-2.65):
        d.line([x2,y2,x2+L*math.cos(a),y2+L*math.sin(a)],fill=color,width=width)
def dashed(d,x1,y1,x2,y2,color,width=6,dash=22,gap=14):
    dist=math.hypot(x2-x1,y2-y1); n=int(dist//(dash+gap))+1
    for i in range(n):
        t1=i*(dash+gap)/dist; t2=min(1,(i*(dash+gap)+dash)/dist)
        d.line([x1+(x2-x1)*t1,y1+(y2-y1)*t1,x1+(x2-x1)*t2,y1+(y2-y1)*t2],fill=color,width=width)

W,H=2400,1700
# ---------- PAGE 1 BEFORE ----------
img=Image.new('RGB',(W,H),(248,250,252)); d=ImageDraw.Draw(img)
txt(d,W/2,30,"이전 설계 — 왜 조건 입력이 안 읽혔나  (1/2)",46,(153,27,27),"ma",True)
txt(d,W/2,95,"기하/이전 화면 shortcut이 정답 대부분을 제공 → 조건을 무시해도 점수 유지",30,(71,85,105),"ma")
stages=[
 ("1 입력","어안 RGB 4대\n+ 깊이 센서",(219,234,254)),
 ("2 shortcut 바탕","기하 화면 /\n이전 생성 화면\n★ 정답 대부분 제공",(254,215,170)),
 ("3 조건 순차 추가","하나씩 얹기\n채널 concat\n전용 인코더 없음",(254,226,226)),
 ("4 약한 어댑터","위치 약한 토큰\npatch xy·ray·pose\n없음/약함",(254,226,226)),
 ("5 전체 재생성","관측 영역까지\n전부 다시 그림\n구멍 구분 없음",(254,226,226)),
 ("6 결과","remove/shuffle\n≈ fusion\n입력 사용 증거 없음",(185,28,28)),
]
x=55; y=300; w=335; h=360
centers=[]
for i,(t,b,c) in enumerate(stages):
    slab(d,x,y,w,h,34,c,(185,28,28) if i>=2 else (100,116,139))
    tc=(255,255,255) if i==5 else (15,23,42)
    center(d,x,y+28,w,t,31,tc,True)
    d.line([x+20,y+92,x+w-20,y+92],fill=tc,width=3)
    center(d,x,y+125,w,b,27,tc)
    centers.append((x+w/2,y+h/2,x,y))
    if i<5:
        arrow(d,x+w+38,y+h/2,x+w+78,y+h/2,(185,28,28),9)
    x+=385
# shortcut bypass arc
# from stage2 bottom to stage6 bottom
x2=centers[1][0]; x6=centers[5][0]
d.line([x2,y+h+55,x2,y+h+180],fill=(234,88,12),width=12)
d.line([x2,y+h+180,x6,y+h+180],fill=(234,88,12),width=12)
arrow(d,x6,y+h+180,x6,y+h+62,(234,88,12),12)
txt(d,(x2+x6)/2,y+h+195,"shortcut 우회로: 조건 branch를 거치지 않아도 바탕 화면만으로 점수 유지",32,(194,65,12),"ma",True)
# condition faded arrows
for i in (2,3):
    cx=centers[i][0]
    dashed(d,cx,y+h+20,cx,y+h+120,(248,113,113),5)
txt(d,centers[2][0],y+h+125,"조건 영향 약함",24,(185,28,28),"ma")
# bottom evidence panels
panels=[
 ("측정된 증거","attention 거의 균일 (entropy ≈0.995)\ngeometry token cosine ≈0.999\nbranch gradient 약함 / 뭉개짐"),
 ("구조 문제","출력 정렬 조건까지 cross-attention이\n위치를 스스로 찾게 맡김\nraw·geometry·시간·진단 같은 통로 간섭"),
 ("학습/추론 불일치","학습: 좋은 이전 화면\n추론: 자기 생성 화면\n→ 오차 누적, seg8이 1-frame보다 나쁨"),
]
x=55
for t,b in panels:
    slab(d,x,1120,720,330,26,(255,255,255),(252,165,165))
    center(d,x,1145,720,t,31,(153,27,27),True)
    center(d,x,1210,720,b,27)
    x+=775
txt(d,W/2,1535,"핵심 실패: 생성기가 약해서가 아니라, 조건을 읽지 않아도 되는 구조였다",34,(153,27,27),"ma",True)
txt(d,W/2,1600,"다음 장: 보강된 설계 플로우 →",28,(71,85,105),"ma")
p1=os.path.join(BASE,"before_design_3d_flow.png"); img.save(p1); print(p1)

# ---------- PAGE 2 AFTER ----------
img=Image.new('RGB',(W,H),(248,250,252)); d=ImageDraw.Draw(img)
txt(d,W/2,30,"보강된 설계 — 입력 사용을 강제·측정하는 플로우  (2/2)",46,(21,101,52),"ma",True)
txt(d,W/2,95,"병렬 전용 인코더 → Spatial Adapter → 조건 분리 주입 → 관측 고정·구멍만 생성",30,(71,85,105),"ma")
# lanes
lanes=[
 ("raw 어안 RGB","전용 인코더\nDINOv2+CNN","local / register 통로",(219,234,254)),
 ("geometry 깊이 투영\n+관측/구멍 마스크","전용 인코더\ndense residual","출력 정렬 · xy·LayerNorm·centering",(187,247,208)),
 ("pose · 시간","전역 token branch","ray·yaw sin/cos·Δt·ego-motion",(254,240,138)),
 ("진단 semantic 등 ★","전용 인코더","진단 arm 전용 · 본선 근거 아님",(233,213,255)),
]
y=190
for inp,enc,path,c in lanes:
    slab(d,55,y,430,150,24,c,(100,116,139))
    center(d,55,y+22,430,inp,27,(15,23,42),True)
    arrow(d,515,y+75,585,y+75,(22,163,74),9)
    slab(d,600,y,430,150,24,(255,255,255),(134,239,172))
    center(d,600,y+18,430,enc,27,(21,101,52),True)
    center(d,600,y+92,430,path,21,(71,85,105))
    arrow(d,1060,y+75,1135,y+75,(22,163,74),9)
    y+=185
# adapter big slab
slab(d,1150,230,470,560,38,(220,252,231),(22,163,74))
center(d,1150,260,470,"Spatial Adapter\n+ register token",34,(21,101,52),True)
center(d,1150,380,470,"patch xy · camera ray\ncamera pose · yaw sin/cos\n시간 · modality embedding\n\n출력 화면 정렬 투영\nbranch dropout\nfar-shuffle 대조",27)
arrow(d,1655,510,1735,510,(22,163,74),11)
# generator layers
slab(d,1750,190,590,640,38,(255,255,255),(59,130,246))
center(d,1750,215,590,"생성기 층 주입 ON/OFF 둘 다",32,(30,64,175),True)
# layer stack visual
for i in range(4):
    yy=300+i*82
    slab(d,1820,yy,450,58,16,(219,234,254) if i%2==0 else (191,219,254),(59,130,246),2)
    center(d,1820,yy+12,450,f"generator layer {i+1}  ← 조건 분리 주입",22,(30,64,175))
center(d,1750,650,590,"additive / dense residual\n최신 특징 층 주입 · RMS/hidden 기록\nInfoNCE 0.5 · 위치손실 · flow loss",24)
# prev screen lane bottom into generator start
slab(d,55,960,975,170,24,(255,237,213),(234,88,12))
center(d,55,985,975,"이전 생성 화면 구간8: warp+노이즈 → 생성기 시작점만\n(adapter 아님)",26,(154,52,18),True)
center(d,55,1045,975,"1-frame vs 구간8 vs 구간8+최신 층 주입 비교 · Self-Forcing 자기 생성 rollout",24,(71,85,105))
arrow(d,1060,1045,1740,760,(234,88,12),9)
# composite flow bottom right
arrow(d,2045,860,2045,940,(22,163,74),11)
slab(d,1150,960,1190,250,30,(240,253,244),(22,163,74))
center(d,1150,985,1190,"마스크 합성: 관측 고정 복사  +  구멍·경계 띠만 생성  +  ego Model3 따로 합성",30,(21,101,52),True)
# screen mock inside
# observed green, hole orange, ego blue
d.rounded_rectangle([1350,1070,1750,1170],12,fill=(187,247,208),outline=(22,163,74),width=3)
txt(d,1550,1095,"관측 고정",24,(21,101,52),"ma",True)
d.rounded_rectangle([1765,1070,2050,1170],12,fill=(254,215,170),outline=(234,88,12),width=3)
txt(d,1907,1095,"구멍 생성",24,(154,52,18),"ma",True)
d.rounded_rectangle([2065,1070,2290,1170],12,fill=(191,219,254),outline=(59,130,246),width=3)
txt(d,2177,1095,"ego 합성",24,(30,64,175),"ma",True)
# diagnostics strip
slab(d,55,1260,2290,210,24,(239,246,255),(59,130,246))
center(d,55,1280,2290,"판정·진단 표준",30,(30,64,175),True)
center(d,55,1335,2290,"본학습 전 cosine · branch gradient · attention entropy · 8장면 overfit   |   geometry 조합: base RGB+xy+LayerNorm+centering+InfoNCE 0.5만 (aux 제외)\n입력 사용 증거: fusion > remove 이고 fusion > far-shuffle   |   게이트 ΔSSIM ≥ +0.01 · 엣지 유지 80% · 표시50 하락 없음 · 구멍/경계 지표 분리",25)
# timeline
steps=["전용 인코더","병렬+Adapter","raw+geometry","어댑터 전달","geometry 진단","층 주입 ON/OFF","이전화면 구간8","관측 고정","pose·통로 분리","register·조건분리","flow·BCC\nSelf-Forcing","ego·1920 표기"]
x=45; y=1510
for i,s in enumerate(steps):
    d.rounded_rectangle([x,y,x+178,y+92],12,fill=(255,255,255),outline=(147,197,253),width=3)
    center(d,x,y+14,178,f"{i+1}\n{s}",19,(30,64,175))
    if i<11: txt(d,x+178,y+28,"›",30,(59,130,246),"ma",True)
    x+=193
p2=os.path.join(BASE,"after_design_3d_flow.png"); img.save(p2); print(p2)
