from PIL import Image, ImageDraw, ImageFont
import os

OUT = os.path.expanduser("~/workspace/projects/reality-view-carla/results/2027-01-01_semantic_vs_instance/semantic_instance_actorbox.png")
W, H = 1920, 1420
img = Image.new("RGB", (W, H), (248, 250, 252))
d = ImageDraw.Draw(img)

FB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
def f(sz, bold=False):
    return ImageFont.truetype(FB if bold else FR, sz)

def rr(box, rad, fill, outline=None, width=1):
    d.rounded_rectangle(box, radius=rad, fill=fill, outline=outline, width=width)

def txt(x, y, s, sz=28, bold=False, color=(30,41,59), anchor="la"):
    d.text((x,y), s, font=f(sz,bold), fill=color, anchor=anchor)

def center(x, y, s, sz=28, bold=False, color=(30,41,59)):
    txt(x,y,s,sz,bold,color,anchor="ma")

# title
center(W//2, 28, "시맨틱 vs 인스턴스 vs actor box", 46, True)
center(W//2, 88, "시맨틱 = 픽셀마다 「종류」   ·   인스턴스 = 물체마다 「번호(ID)」   ·   actor box = 개체마다 「3D 상자」", 29, True, (71,85,105))

cols = [(40,"① 실제 장면"), (500,"② 시맨틱 (종류 지도)"), (960,"③ 인스턴스 (개별 지도)"), (1420,"④ actor box (3D 상자)")]
PW, PH = 460, 360
rows = [(128,"A. 떨어져 있는 경우"), (672,"B. 붙어 / 겹쳐 보이는 경우")]

SKY=(219,234,254); ROAD=(100,116,139); BLD=(167,139,250); BLD2=(45,212,191)
CAR=(248,113,113); CAR2=(251,146,60); PINK=(244,114,182)

def panel(x,y):
    rr((x,y,x+PW,y+PH),18,(255,255,255),(203,213,225),2)
    # sky + road inside
    d.rectangle((x+8,y+8,x+PW-8,y+PH-70), fill=SKY)
    d.rectangle((x+8,y+PH-70,x+PW-8,y+PH-8), fill=ROAD)
    # lane dashes
    for i in range(5):
        lx=x+30+i*88
        d.rectangle((lx,y+PH-42,lx+44,y+PH-34), fill=(254,249,195))

def building(x,y,w,h,color,windows=False,label=None,lc=(255,255,255)):
    d.rectangle((x,y,x+w,y+h), fill=color, outline=(71,85,105), width=2)
    if windows:
        for r in range(3):
            for c in range(2):
                wx=x+16+c*(w//2); wy=y+18+r*(h//3)
                d.rectangle((wx,wy,wx+26,wy+26), fill=(254,249,195), outline=(71,85,105))
    if label:
        center(x+w//2, y+h//2-16, label, 26, True, lc)

def car(x,y,w,color,label=None):
    h=52
    rr((x,y+18,x+w,y+h),14,color,(71,85,105),2)
    rr((x+w*0.22,y,x+w*0.72,y+30),10,color,(71,85,105),2)
    for wx in (x+22,x+w-42):
        d.ellipse((wx,y+h-14,wx+28,y+h+14), fill=(30,41,59))
    if label:
        center(x+w//2, y+22, label, 24, True, (255,255,255))

def box3d(x,y,w,h,color,label):
    # front rect + offset back rect + connectors
    ox, oy = 30, -24
    for (bx,by) in [(x,y),(x+ox,y+oy)]:
        d.rectangle((bx,by,bx+w,by+h), outline=color, width=5)
    for (cx,cy) in [(x,y),(x+w,y),(x,y+h),(x+w,y+h)]:
        d.line((cx,cy,cx+ox,cy+oy), fill=color, width=4)
    # label chip
    tw = d.textlength(label, font=f(23,True))+20
    rr((x, y+oy-38, x+tw, y+oy-4), 8, color)
    txt(x+10, y+oy-34, label, 23, True, (255,255,255))

# column labels once, row labels on their own line
for (cx, clabel) in cols:
    center(cx+PW//2, 168, clabel, 27, True, (51,65,85))
for idx,(ry, rlabel) in enumerate(rows):
    txt(40, ry, rlabel, 30, True, (15,23,42))
    py = 208 if idx==0 else 716
    for (cx, clabel) in cols:
        panel(cx, py)

# ---------- Row A : separated ----------
py = 208
# A actual
x=cols[0][0]
building(x+45,py+55,120,235,(148,163,184),True)
building(x+285,py+85,120,205,(148,163,184),True)
car(x+60,py+255,130,(59,130,246)); car(x+270,py+255,130,(34,197,94))
center(x+PW//2, py+PH-2, "", 20)
# A semantic
x=cols[1][0]
building(x+45,py+55,120,235,BLD,label="건물")
building(x+285,py+85,120,205,BLD,label="건물")
car(x+60,py+255,130,CAR,"차량"); car(x+270,py+255,130,CAR,"차량")
# A instance
x=cols[2][0]
building(x+45,py+55,120,235,BLD,label="건물 #1")
building(x+285,py+85,120,205,BLD2,label="건물 #2")
car(x+60,py+255,130,CAR2,"차 #3"); car(x+270,py+255,130,PINK,"차 #4")
# A actor box (faint scene + boxes on cars)
x=cols[3][0]
building(x+45,py+55,120,235,(203,213,225),True)
building(x+285,py+85,120,205,(203,213,225),True)
car(x+60,py+255,130,(147,197,253)); car(x+270,py+255,130,(134,239,172))
box3d(x+52,py+242,146,78,(220,38,38),"차량 · 방향→ · 속도")
box3d(x+262,py+242,146,78,(124,58,237),"차량 · 방향→ · 속도")

# captions row A
capsA = ["건물 2개, 차 2대",
         "같은 종류 = 같은 색\n위치 = 색칠된 영역 모양",
         "같은 종류라도 색·번호 다름\n떨어져 있으면 시맨틱도 덩어리 2개",
         "차·보행자 등 actor마다 3D 상자\n건물은 보통 actor 아님"]
for (cx,_), cap in zip(cols, capsA):
    for i,line in enumerate(cap.split("\n")):
        center(cx+PW//2, py+PH+12+i*32, line, 25, i==0, (51,65,85))

# ---------- Row B : touching / overlapping ----------
py = 716
# B actual: buildings adjacent, cars overlapping
x=cols[0][0]
building(x+70,py+55,150,235,(148,163,184),True)
building(x+220,py+85,150,205,(100,116,139),True)
car(x+70,py+255,150,(59,130,246)); car(x+200,py+245,150,(34,197,94))
# B semantic: merged
x=cols[1][0]
d.rectangle((x+70,py+55,x+370,py+290), fill=BLD, outline=(71,85,105), width=2)
center(x+220, py+150, "건물", 30, True, (255,255,255))
center(x+220, py+190, "한 덩어리!", 27, True, (255,255,255))
d.rectangle((x+70,py+263,x+350,py+307), fill=CAR, outline=(71,85,105), width=2)
center(x+210, py+270, "차량 한 덩어리", 25, True, (255,255,255))
# B instance: split
x=cols[2][0]
building(x+70,py+55,150,235,BLD,label="건물 #1")
building(x+220,py+85,150,205,BLD2,label="건물 #2")
d.line((x+220,py+55,x+220,py+290), fill=(255,255,255), width=6)
car(x+70,py+255,150,CAR2,"차 #3"); car(x+200,py+245,150,PINK,"차 #4")
# B actor box
x=cols[3][0]
building(x+70,py+55,150,235,(203,213,225),True)
building(x+220,py+85,150,205,(203,213,225),True)
car(x+70,py+255,150,(147,197,253)); car(x+200,py+245,150,(134,239,172))
box3d(x+62,py+242,166,78,(220,38,38),"차 #1 상자")
box3d(x+192,py+232,166,78,(124,58,237),"차 #2 상자")

capsB = ["건물끼리 붙고, 차끼리 겹침",
         "몇 개인지·경계가 어딘지 모름 ← 약점",
         "붙어 있어도 경계·개수 구분 ← 강점",
         "겹쳐도 상자 2개 따로\n가려진 부분까지 상자로 표시 가능"]
for (cx,_), cap in zip(cols, capsB):
    for i,line in enumerate(cap.split("\n")):
        center(cx+PW//2, py+PH+12+i*32, line, 25, i==0, (51,65,85))

# ---------- bottom comparison ----------
by = 1175
boxes = [
    (40, (237,233,254), (124,58,237), "시맨틱", ["단위: 픽셀마다 종류 (도로·차선·건물·차…)", "주는 것: 종류 + 위치(색칠 영역)", "한계: 같은 종류 붙으면 한 덩어리"]),
    (660, (204,251,241), (13,148,136), "인스턴스", ["단위: 물체마다 번호(ID)", "주는 것: 개수 + 정확한 픽셀 경계", "한계: 속도·방향·3D 크기는 없음"]),
    (1280, (254,226,226), (220,38,38), "actor box", ["단위: 개체마다 3D 상자", "주는 것: 위치·크기·방향·속도", "한계: 픽셀 모양 아님, 상자 안 빈공간 포함"]),
]
for bx, bg, ac, title, lines in boxes:
    rr((bx,by,bx+600,by+180),16,bg,ac,3)
    txt(bx+24, by+14, title, 32, True, ac)
    for i,l in enumerate(lines):
        txt(bx+24, by+62+i*38, "· "+l, 25, False, (30,41,59))

center(W//2, by+196, "우리 실험에서는 셋 다 「진단」 안에 따로 들어갑니다 — 실차에는 없는 CARLA 정답 정보라 진단 전용입니다.", 27, True, (71,85,105))

img.save(OUT)
print(OUT, img.size)
