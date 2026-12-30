from PIL import Image, ImageDraw, ImageFont
import math, os

W,H=1800,2620
BG=(246,248,251); INK=(24,34,48); MUT=(88,102,120); LINE=(205,214,226)
WHITE=(255,255,255)
BLUE=(37,99,235); TEAL=(13,148,136); ORANGE=(234,120,20); PURPLE=(124,58,237); RED=(220,38,38); GREEN=(22,163,74)
REG='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOLD='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
def F(s,b=False): return ImageFont.truetype(BOLD if b else REG,s)
img=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(img)
def rr(box,r,fill,outline=None,width=2): d.rounded_rectangle(box,radius=r,fill=fill,outline=outline,width=width)
def txt(x,y,s,size=34,b=False,color=INK,anchor='la',spacing=8):
    d.multiline_text((x,y),s,font=F(size,b),fill=color,anchor=anchor,spacing=spacing)
def wrap(s,font,maxw):
    lines=[]
    for para in s.split('\n'):
        cur=''
        for word in para.split(' '):
            t=(cur+' '+word).strip()
            if d.textlength(t,font=font)<=maxw: cur=t
            else:
                if cur: lines.append(cur)
                cur=word
        lines.append(cur)
    return '\n'.join(lines)
def bullet(x,y,s,maxw=760,size=31,gap=12,color=INK,dot=BLUE):
    lines=wrap(s,F(size),maxw).split('\n')
    d.ellipse((x,y+11,x+13,y+24),fill=dot)
    d.multiline_text((x+28,y),'\n'.join(lines),font=F(size),fill=color,spacing=6)
    return y+len(lines)*(size+8)+gap

# Title
txt(70,52,'CARLA에서 추가로 받겠다고 한 3가지',58,True)
txt(70,130,'시맨틱 · 라이다 · 웨이포인트 — 각각 무엇이고, 왜 더 받으려는지',34,False,MUT)

# baseline
rr((70,195,1730,370),24,WHITE,LINE,2)
txt(110,222,'지금 본선 입력',32,True,BLUE)
txt(110,268,'어안 카메라 4개 RGB  +  깊이 센서',40,True)
txt(110,320,'색은 보이지만, 가려진 곳의 차선 위치·색은 추측해야 함  ← 현재 병목',30,False,MUT)
# small chips
for i,(lab,c) in enumerate([('RGB = 색 사진',BLUE),('깊이 = 픽셀마다 거리',TEAL)]):
    x=1120+i*0
    # place right side stacked
    y=225+i*58
    rr((1120,y,1680,y+46),23,(239,246,255),None)
    txt(1400,y+23,lab,27,True,c,'mm')

cards=[
 dict(y=395,color=PURPLE,num='1',title='시맨틱 (Semantic)',sub='픽셀마다 “이건 무엇인가” 이름표',
      what='CARLA가 정답으로 주는 분류 그림.\n도로·차선·인도·차량·건물·보행자 등을\n픽셀마다 색으로 구분한다.',
      help='차선/도로/차량 경계를 정확히 알려줘\n채움이 엉뚱한 위치에 그리는 일을 줄인다.',
      limit='가려진 뒤쪽까지 보이지는 않는다.\n보이는 표면의 이름표만 준다. 색·질감도 없다.',
      tag='진단·상한 확인용',tagc=PURPLE),
 dict(y=945,color=ORANGE,num='2',title='라이다 (LiDAR)',sub='레이저가 맞은 지점들의 3D 좌표 목록',
      what='레이저를 돌려 쏴서 맞은 점들의\n(x, y, z) 좌표를 준다. 360°를 보지만\n점과 점 사이는 비어 있다.',
      help='차량·벽 같은 물체의 형태와 거리를\n깊이와 다른 각도에서 보완할 수 있다.',
      limit='색이 없고 차선 무늬도 모른다.\n깊이가 이미 빽빽해서 추가 이득은 작을 수 있다.',
      tag='실차 센서 가능 · 구성 변경',tagc=ORANGE),
 dict(y=1495,color=TEAL,num='3',title='웨이포인트 (Waypoint)',sub='지도 속 차선 중심을 따라 찍힌 점들',
      what='CARLA 지도(HD맵)가 아는 차선 중심선,\n진행 방향, 차선 폭, 교차로 연결 정보를\n점들의 줄로 준다.',
      help='가려져도 도로가 어느 방향으로\n이어지는지 알아 차선 위치를 맞추기 쉽다.',
      limit='차선 페인트의 정확한 색·위치나\n횡단보도까지 다 알려주지는 않는다.',
      tag='지도 정답 · 진단용',tagc=TEAL),
]

def draw_semantic(x,y):
    # label-map scene
    rr((x,y,x+500,y+320),18,(186,230,253),LINE,2)
    # buildings
    d.rectangle((x+25,y+70,x+145,y+215),fill=(148,163,184))
    d.rectangle((x+355,y+55,x+475,y+215),fill=(100,116,139))
    # sidewalk
    d.polygon([(x+0,y+320),(x+155,y+215),(x+205,y+215),(x+120,y+320)],fill=(203,213,225))
    d.polygon([(x+500,y+320),(x+345,y+215),(x+295,y+215),(x+380,y+320)],fill=(203,213,225))
    # road
    d.polygon([(x+120,y+320),(x+205,y+215),(x+295,y+215),(x+380,y+320)],fill=(71,85,105))
    # lane lines
    d.polygon([(x+242,y+320),(x+247,y+215),(x+253,y+215),(x+258,y+320)],fill=(250,204,21))
    d.polygon([(x+165,y+320),(x+218,y+215),(x+224,y+215),(x+180,y+320)],fill=WHITE)
    d.polygon([(x+335,y+320),(x+282,y+215),(x+276,y+215),(x+320,y+320)],fill=WHITE)
    # car
    rr((x+285,y+245,x+385,y+325),16,(220,38,38))
    rr((x+305,y+225,x+365,y+270),12,(248,113,113))
    # legend
    items=[('도로',(71,85,105)),('차선',(250,204,21)),('차량',(220,38,38)),('건물',(100,116,139))]
    for i,(lab,c) in enumerate(items):
        lx=x+18+i*122; ly=y+338
        d.rectangle((lx,ly,lx+24,ly+24),fill=c)
        txt(lx+32,ly-2,lab,24,True)

def draw_lidar(x,y):
    rr((x,y,x+500,y+360),18,(15,23,42),LINE,2)
    cx,cy=x+250,y+205
    # rings
    for r in (55,105,155):
        d.ellipse((cx-r,cy-r*0.62,cx+r,cy+r*0.62),outline=(51,65,85),width=2)
    # rays
    for a in range(0,360,18):
        rad=math.radians(a)
        d.line((cx,cy,cx+math.cos(rad)*185,cy+math.sin(rad)*115),fill=(71,85,105),width=1)
    # point clusters: road edges / car / wall
    pts=[]
    for t in range(-180,181,18):
        pts.append((cx+t,cy-105+abs(t)*0.08,ORANGE))
        pts.append((cx+t,cy+112-abs(t)*0.05,ORANGE))
    for dx in range(-45,50,15):
        for dy in (-28,-12,4,20): pts.append((cx+130+dx,cy-58+dy,RED))
    for dy in range(-90,95,18): pts.append((cx-190,cy+dy,(148,163,184)))
    for px,py,c in pts: d.ellipse((px-4,py-4,px+4,py+4),fill=c)
    # ego
    rr((cx-24,cy-38,cx+24,cy+38),10,(56,189,248))
    txt(cx,cy-14,'차',26,True,WHITE,'ma')
    txt(x+250,y+322,'점 구름 (색 없음 · 빈틈 있음)',25,True,(226,232,240),'ma')

def draw_waypoint(x,y):
    rr((x,y,x+500,y+320),18,(240,253,244),LINE,2)
    # top-down roads: vertical + horizontal
    d.rectangle((x+185,y+0,x+315,y+320),fill=(71,85,105))
    d.rectangle((x+0,y+135,x+500,y+245),fill=(71,85,105))
    # lane edges
    for xx in (x+205,x+295): d.line((xx,y,xx,y+320),fill=WHITE,width=4)
    for yy in (y+155,y+225): d.line((x,yy,x+500,yy),fill=WHITE,width=4)
    # centerline waypoint paths
    path=[(x+232,y+305),(x+232,y+275),(x+238,y+215),(x+275,y+190),(x+345,y+190),(x+455,y+190)]
    d.line(path,fill=TEAL,width=6,joint='curve')
    for px,py in path: d.ellipse((px-11,py-11,px+11,py+11),fill=WHITE,outline=TEAL,width=5)
    path2=[(x+268,y+15),(x+268,y+90),(x+268,y+160),(x+268,y+250),(x+268,y+305)]
    d.line(path2,fill=(250,204,21),width=5)
    for px,py in path2: d.ellipse((px-9,py-9,px+9,py+9),fill=WHITE,outline=(202,138,4),width=4)
    # ego
    rr((x+212,y+268,x+252,y+314),9,BLUE)
    txt(x+250,y+318,'',20,True,WHITE,'ma')
    txt(x+250,y+338,'중심선 점 + 방향 + 차선 폭',25,True,TEAL,'ma')

drawers=[draw_semantic,draw_lidar,draw_waypoint]
for card,drawer in zip(cards,drawers):
    y=card['y']; c=card['color']
    rr((70,y,1730,y+520),26,WHITE,LINE,2)
    d.ellipse((105,y+32,175,y+102),fill=c)
    txt(140,y+67,card['num'],38,True,WHITE,'mm')
    txt(200,y+30,card['title'],42,True)
    txt(200,y+88,card['sub'],30,False,MUT)
    # tag
    tw=d.textlength(card['tag'],font=F(26,True))+44
    rr((1690-tw,y+34,1690,y+82),24,(243,244,246),None)
    txt(1690-tw/2,y+58,card['tag'],26,True,card['tagc'],'mm')
    drawer(105,y+135)
    # text columns right of visual
    tx=650
    txt(tx,y+138,'무엇인가',29,True,c)
    txt(tx,y+180,card['what'],30,False,INK,spacing=7)
    txt(tx,y+312,'기대 효과',29,True,GREEN)
    txt(tx,y+354,card['help'],30,False,INK,spacing=7)
    # limit box far right? place under help within card right column second half
    lx=1180
    rr((lx,y+135,1690,y+455),18,(255,251,235),(253,230,138),2)
    txt(lx+28,y+155,'한계',29,True,(180,83,9))
    txt(lx+28,y+205,wrap(card['limit'],F(30),450),30,False,INK,spacing=8)
    txt(lx+28,y+345,wrap('넣는 곳: ' + ('T 지도 채움 조건 · F 생성 조건 · C/E 조건 인코더' if card['num']!='2' else '깊이와 함께 3D 점 구름으로 합침'),F(27,True),450),27,True,c,spacing=7)

# Bottom verdict
y=2055
rr((70,y,1730,y+500),26,(24,34,48),None)
txt(110,y+34,'그래서 무엇이 가장 도움이 될까?',42,True,WHITE)
rows=[
 ('시맨틱 + 웨이포인트','현재 병목인 “차선이 어디로 이어지는가”를 직접 알려줘 기대 효과가 가장 큼.',PURPLE),
 ('라이다','형태는 보완하지만 색·차선 무늬가 없어, 깊이가 있는 지금은 추가 이득이 작을 가능성.',ORANGE),
 ('주의','시맨틱·웨이포인트는 CARLA 정답/지도라 실차 입력 그대로가 아니다. 좋아져도 “위치 신호가 있으면 된다”는 상한 확인이지, 실차에서 같은 점수가 나온다는 뜻은 아니다.',RED),
]
yy=y+105
for title,body,c in rows:
    d.ellipse((112,yy+9,128,yy+25),fill=c)
    txt(148,yy,title,32,True,WHITE)
    txt(148,yy+44,wrap(body,F(29),1500),29,False,(203,213,225),spacing=7)
    yy+=118 if title!='주의' else 150

out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'extra_carla_inputs_diagram.png')
img.save(out)
print(out,img.size)
