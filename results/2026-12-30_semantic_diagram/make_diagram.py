from PIL import Image, ImageDraw, ImageFont
import os
W,H=1600,2350
img=Image.new('RGB',(W,H),(248,249,251)); d=ImageDraw.Draw(img)
FB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
FR='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def f(s,b=True): return ImageFont.truetype(FB if b else FR,s)
def txt(x,y,s,size=30,color=(25,30,40),bold=True,anchor='la'):
    d.text((x,y),s,font=f(size,bold),fill=color,anchor=anchor)
def wrap(x,y,s,size=28,lh=40,color=(45,52,66),maxw=1450,bold=False):
    lines=[]
    for para in s.split('\n'):
        cur=''
        for word in para.split(' '):
            t=(cur+' '+word).strip()
            if d.textlength(t,font=f(size,bold))>maxw and cur:
                lines.append(cur);cur=word
            else:cur=t
        lines.append(cur)
    for i,l in enumerate(lines): txt(x,y+i*lh,l,size,color,bold)
    return y+len(lines)*lh
def box(x,y,w,h,fill=(255,255,255),outline=(205,212,224),r=22):
    d.rounded_rectangle([x,y,x+w,y+h],r,fill=fill,outline=outline,width=2)

txt(70,45,'시맨틱(Semantic)이란?',54)
wrap(70,120,'사진의 모든 픽셀에 “이건 무엇인가”라는 종류 번호를 붙인 정답 지도입니다. 색 사진이 아니라, 픽셀마다 붙은 이름표입니다.',30,42,maxw=1460)

# panels
for px,title,sub in [(70,'① 보통 RGB 사진','눈에 보이는 색·무늬'),(830,'② 시맨틱 지도','픽셀마다 종류 번호')]:
    box(px,225,700,560)
    txt(px+30,250,title,34); txt(px+30,300,sub,25,(100,110,130),False)

def scene(x,y,sem):
    # clip-ish manual within 640x400 at x,y
    sky=(70,80,180) if sem else (155,205,240)
    d.rectangle([x,y,x+640,y+400],fill=sky)
    # buildings
    bc=(120,120,120) if sem else (190,180,165)
    d.rectangle([x+20,y+70,x+150,y+250],fill=bc)
    d.rectangle([x+480,y+50,x+620,y+250],fill=bc)
    if not sem:
        for bx in [45,85,505,545,585]:
            for by in [95,140,185]: d.rectangle([x+bx,y+by,x+bx+22,y+by+26],fill=(240,230,170))
    # trees
    tc=(40,160,60) if sem else (70,160,80)
    for cx in [190,445]:
        d.rectangle([x+cx-8,y+205,x+cx+8,y+260],fill=(110,80,50) if not sem else tc)
        d.ellipse([x+cx-48,y+120,x+cx+48,y+225],fill=tc)
    # sidewalk + road
    d.polygon([(x,y+400),(x+210,y+245),(x+430,y+245),(x+640,y+400)],fill=(200,200,200) if sem else (175,175,175))
    d.polygon([(x+105,y+400),(x+255,y+245),(x+390,y+245),(x+545,y+400)],fill=(128,64,128) if sem else (75,78,85))
    # lane lines
    lc=(255,255,0) if sem else (250,220,80)
    d.polygon([(x+315,y+400),(x+322,y+245),(x+330,y+245),(x+340,y+400)],fill=lc)
    # crosswalk
    cc=(255,255,255) if sem else (235,235,235)
    for i in range(5):
        xx=x+175+i*62
        d.polygon([(xx,y+350),(xx+34,y+350),(xx+42,y+382),(xx+4,y+382)],fill=cc)
    # car
    car=(0,0,255) if sem else (210,60,50)
    d.rounded_rectangle([x+385,y+265,x+520,y+330],14,fill=car)
    d.rounded_rectangle([x+410,y+235,x+495,y+285],14,fill=car)
    if not sem:
        d.rectangle([x+422,y+245,x+455,y+275],fill=(170,220,240));d.rectangle([x+462,y+245,x+488,y+275],fill=(170,220,240))
    d.ellipse([x+400,y+315,x+435,y+350],fill=(20,20,20));d.ellipse([x+480,y+315,x+515,y+350],fill=(20,20,20))
    # pedestrian
    pc=(220,20,60) if sem else (40,90,200)
    d.ellipse([x+205,y+255,x+232,y+282],fill=(240,200,160) if not sem else pc)
    d.line([(x+218,y+282),(x+218,y+322)],fill=pc,width=12)
    d.line([(x+218,y+322),(x+200,y+355)],fill=pc,width=9);d.line([(x+218,y+322),(x+238,y+355)],fill=pc,width=9)
    # traffic light pole
    pole=(90,90,90) if sem else (60,60,60)
    d.rectangle([x+560,y+150,x+570,y+300],fill=pole)
    d.rounded_rectangle([x+540,y+95,x+592,y+165],8,fill=(255,140,0) if sem else (40,40,40))
    if not sem:
        for i,c in enumerate([(230,50,50),(240,200,50),(60,200,90)]):d.ellipse([x+556,y+103+i*22,x+576,y+123+i*22],fill=c)

scene(100,350,False); scene(860,350,True)
txt(420,795,'같은 장면, 같은 위치',27,(90,100,120),True,'ma')
# arrow
d.line([(775,545),(825,545)],fill=(60,90,200),width=8);d.polygon([(825,545),(800,528),(800,562)],fill=(60,90,200))

# legend
box(70,850,1460,300)
txt(105,880,'색 = 종류 (예시 — 실제 번호·색은 CARLA 버전/표시 방식마다 다를 수 있음)',31)
items=[((128,64,128),'도로'),((255,255,0),'차선'),((255,255,255),'횡단보도'),((200,200,200),'보도'),((0,0,255),'차량'),((220,20,60),'보행자'),((40,160,60),'나무·식생'),((120,120,120),'건물'),((255,140,0),'신호등'),((70,80,180),'하늘')]
for i,(c,name) in enumerate(items):
    x=110+(i%5)*285; y=945+(i//5)*88
    d.rounded_rectangle([x,y,x+52,y+52],8,fill=c,outline=(150,155,165),width=2)
    txt(x+68,y+8,name,29)
wrap(105,1100,'핵심: 도로·차선·차량의 위치를 픽셀 단위로 정확히 알려줍니다.',27,38,maxw=1390)

# comparisons
box(70,1190,1460,430)
txt(105,1220,'다른 정보와 무엇이 다른가',36)
rows=[
 ('RGB 사진','색과 무늬','“노란 줄이 보인다” — 종류는 모델이 추측해야 함'),
 ('깊이','픽셀마다 거리','“3m 앞이다” — 무엇인지는 모름'),
 ('시맨틱','픽셀마다 종류','“이 픽셀은 차선이다” — 색·거리는 모름'),
 ('인스턴스','물체마다 고유 번호','“차량 1번, 차량 2번” — 같은 종류도 구분'),
 ('웨이포인트','도로 중심선 점들','“길은 이쪽으로 이어진다” — 픽셀 지도가 아님'),
]
y=1290
for a,b,c in rows:
    txt(110,y,a,29,(35,70,170)); txt(330,y,b,28); txt(620,y,c,27,(70,78,95),False); y+=62

# why helps / caveat
box(70,1660,710,430,(238,246,255),(170,200,240))
txt(105,1690,'왜 우리 실험에 도움이 되나',34,(25,70,160))
wrap(105,1755,'지금 병목은 안 보이거나 뭉개진 곳에서 차선·횡단보도가 어디에 있어야 하는지 모르는 것입니다.\n\n시맨틱을 조건으로 주면 생성/채움이 “차선은 여기, 차량은 여기”를 알고 그릴 수 있어 위치가 맞아질 가능성이 큽니다. T·F·C·E·O2 모두 같은 이유입니다.',28,40,maxw=640)
box(820,1660,710,430,(255,244,230),(240,205,160))
txt(855,1690,'중요한 구분 — 진단용',34,(170,95,20))
wrap(855,1755,'CARLA 시맨틱은 시뮬레이터가 주는 정답입니다. 실제 차에는 이런 정답 지도가 없습니다.\n\n그래서 지금 쓰는 목적은 “위치 신호가 있으면 얼마나 좋아지는가”라는 상한 확인입니다. 실차용으로 가려면 카메라에서 시맨틱을 예측하는 모델이 따로 필요하고, 그 예측 오류만큼 효과가 줄어듭니다.',28,40,maxw=640)

box(70,2130,1460,150,(240,250,240),(175,220,185))
txt(105,2155,'한 줄 요약',32,(30,120,60))
wrap(105,2205,'시맨틱 = 사진 위에 겹치는 “종류 이름표 지도”. 위치를 맞추는 신호이지만, CARLA 정답이라 진단용입니다.',29,40,maxw=1390)

out=os.path.join(os.path.dirname(__file__),'semantic_diagram.png')
img.save(out); print(out,img.size)
