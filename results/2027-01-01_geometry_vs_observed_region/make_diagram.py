from PIL import Image, ImageDraw, ImageFont
import math

W,H=1680,1080
img=Image.new('RGB',(W,H),(248,249,251))
d=ImageDraw.Draw(img,'RGBA')
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
FONTB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
def f(s,b=False): return ImageFont.truetype(FONTB if b else FONT,s)
def text(x,y,s,size=28,bold=False,color=(30,35,45),anchor='la'):
    d.text((x,y),s,font=f(size,bold),fill=color,anchor=anchor)
def rrect(box,r,fill,outline=None,width=2):
    d.rounded_rectangle(box,radius=r,fill=fill,outline=outline,width=width)
def wrap(x,y,lines,size=25,lh=36,color=(45,52,64),bold=False):
    for i,ln in enumerate(lines): text(x,y+i*lh,ln,size,bold,color)

text(W//2,38,'기하 영역 vs 관측 영역',46,True,anchor='ma')
text(W//2,100,'기하 화면 전체 안에, 실제로 본 관측 영역과 못 본 구멍이 함께 있다',27,False,(90,98,112),'ma')

# panels
panels=[(50,150,800,775),(880,150,1630,775)]
titles=[('① 기하 화면 (기하 영역 전체)','깊이 센서 점을 출력 화면 위치에 투영해 만든 바탕 화면'),
        ('② 관측 영역만 표시 (관측 마스크)','그중 카메라 + 깊이로 실제로 본 픽셀만 초록')]
for (x0,y0,x1,y1),(t,sub) in zip(panels,titles):
    rrect((x0,y0,x1,y1),18,(255,255,255),(205,212,222),2)
    text((x0+x1)//2,y0+22,t,32,True,anchor='ma')
    text((x0+x1)//2,y0+68,sub,22,False,(95,103,118),'ma')

# scene drawing, local coords scaled
def scene(px,py,mode):
    # screen box 660x430 at px,py
    sx,sy,sw,sh=px,py,660,430
    # clip-ish background
    # sky
    for i in range(150):
        c=(170+int(i*0.35),205+int(i*0.2),235)
        d.line([(sx,sy+i),(sx+sw,sy+i)],fill=c)
    # buildings
    for bx,bw,bh,col in [(20,90,130,(150,160,175)),(125,70,95,(165,172,185)),(470,80,120,(150,160,175)),(565,75,90,(170,178,190))]:
        d.rectangle((sx+bx,sy+150-bh,sx+bx+bw,sy+150),fill=col)
        for wy in range(sy+150-bh+14,sy+140,24):
            for wx in range(sx+bx+12,sx+bx+bw-12,24):
                d.rectangle((wx,wy,wx+12,wy+14),fill=(220,232,242))
    # ground / road
    d.rectangle((sx,sy+150,sx+sw,sy+sh),fill=(105,150,105))
    d.polygon([(sx+150,sy+150),(sx+510,sy+150),(sx+660,sy+sh),(sx,sy+sh)],fill=(72,76,84))
    # lane lines converging
    for lx_top,lx_bot in [(245,90),(330,330),(415,570)]:
        for t in [0.08,0.30,0.55,0.82]:
            y1=sy+150+ (sh-150)*t; y2=sy+150+(sh-150)*min(t+0.13,1)
            x_1=sx+lx_top+(lx_bot-lx_top)*t; x_2=sx+lx_top+(lx_bot-lx_top)*min(t+0.13,1)
            wdt=3+int(9*t)
            d.line([(x_1,y1),(x_2,y2)],fill=(245,245,240),width=wdt)
    # other car left ahead
    def car(cx,cy,cw,ch,col):
        d.rounded_rectangle((cx-cw//2,cy-ch//2,cx+cw//2,cy+ch//2),radius=14,fill=col,outline=(35,38,45),width=3)
        d.rounded_rectangle((cx-cw//3,cy-ch//2+10,cx+cw//3,cy-2),radius=10,fill=(190,220,235),outline=(35,38,45),width=2)
        d.ellipse((cx-cw//2+6,cy+ch//2-18,cx-cw//2+34,cy+ch//2+8),fill=(30,30,34))
        d.ellipse((cx+cw//2-34,cy+ch//2-18,cx+cw//2-6,cy+ch//2+8),fill=(30,30,34))
        d.rectangle((cx-cw//2+10,cy+8,cx-cw//2+34,cy+20),fill=(235,80,70))
        d.rectangle((cx+cw//2-34,cy+8,cx+cw//2-10,cy+20),fill=(235,80,70))
    car(sx+205,sy+205,120,72,(70,110,180))
    car(sx+480,sy+190,92,56,(185,90,70))
    # ego car bottom center (separate render)
    car(sx+330,sy+365,250,130,(235,238,242))
    text(sx+330,sy+352,'ego 차\n(따로 렌더링)',20,True,(40,45,55),'ma')
    # holes polygons (unobserved): beside/under ego, behind other car, bottom corners
    holes=[
        [(sx+55,sy+300),(sx+185,sy+300),(sx+205,sy+sh),(sx,sy+sh),(sx,sy+350)],
        [(sx+475,sy+300),(sx+605,sy+300),(sx+sw,sy+350),(sx+sw,sy+sh),(sx+455,sy+sh)],
        [(sx+150,sy+240),(sx+265,sy+240),(sx+285,sy+300),(sx+130,sy+300)],  # behind left car
        [(sx+205,sy+425),(sx+455,sy+425),(sx+455,sy+sh),(sx+205,sy+sh)], # under ego strip
    ]
    if mode=='geometry':
        for poly in holes:
            d.polygon(poly,fill=(255,0,170,95),outline=(210,0,140),width=3)
            # checker dots
            xs=[p[0] for p in poly]; ys=[p[1] for p in poly]
            for yy in range(min(ys)+8,max(ys),22):
                for xx in range(min(xs)+8,max(xs),22):
                    if d is not None:
                        # point in poly test rough via PIL mask would be heavy; dots clipped by drawing only inside bbox center region is ok visually? use winding
                        pass
        # labels
        def lab(x,y,s,col=(190,0,125)):
            tw=d.textlength(s,font=f(22,True))
            rrect((x-tw/2-10,y-16,x+tw/2+10,y+20),9,(255,255,255,225),(210,0,140),2)
            text(x,y+2,s,22,True,col,'mm')
        lab(sx+95,sy+372,'구멍')
        lab(sx+565,sy+372,'구멍')
        lab(sx+207,sy+268,'차 뒤 구멍')
        text(sx+330,sy+18,'하늘·건물·도로·차 = 투영된 기하 화면',21,True,(35,45,60),'ma')
    else:
        # observed overlay: green translucent over whole, then holes gray/red
        overlay=Image.new('RGBA',(sw,sh),(0,190,90,70))
        img.paste(Image.alpha_composite(img.crop((sx,sy,sx+sw,sy+sh)).convert('RGBA'),overlay).convert('RGB'),(sx,sy))
        for poly in holes:
            d.polygon(poly,fill=(70,72,80,235),outline=(220,45,45),width=3)
            d.polygon(poly,outline=(220,45,45),width=3)
        car(sx+330,sy+365,250,130,(235,238,242))
        text(sx+330,sy+352,'ego 차\n(따로 렌더링)',20,True,(40,45,55),'ma')
        def lab(x,y,s,fill,outline,col):
            tw=d.textlength(s,font=f(22,True))
            rrect((x-tw/2-10,y-16,x+tw/2+10,y+20),9,fill,outline,2)
            text(x,y+2,s,22,True,col,'mm')
        lab(sx+330,sy+105,'초록 = 관측 영역 (실제로 봄)',(235,255,240,235),(0,150,75),(0,110,60))
        lab(sx+95,sy+372,'미관측',(255,240,240,235),(220,45,45),(190,30,30))
        lab(sx+565,sy+372,'미관측',(255,240,240,235),(220,45,45),(190,30,30))
        lab(sx+207,sy+268,'미관측',(255,240,240,235),(220,45,45),(190,30,30))
    d.rectangle((sx,sy,sx+sw,sy+sh),outline=(120,130,145),width=2)

scene(95,255,'geometry')
scene(925,255,'observed')

# captions under scenes inside panels
wrap(85,695,['• 화면 전체 범위가 기하 영역','• 점이 투영된 곳 + 점이 없는 구멍까지 포함'],23,34)
wrap(915,695,['• 기하 영역 중 실제로 본 부분만','• 이 부분은 고정 복사, 생성기가 다시 안 만듦'],23,34)

# arrow between
d.line([(808,470),(872,470)],fill=(70,80,95),width=5)
d.polygon([(872,470),(850,457),(850,483)],fill=(70,80,95))
text(840,425,'마스크로\n구분',20,True,(70,80,95),'ma')

# bottom formula strip
rrect((50,790,1630,1035),18,(255,255,255),(205,212,222),2)
text(85,815,'한 줄 정리',30,True)
# formula boxes
boxes=[(85,870,520,965,(238,242,250),(90,120,190),'기하 영역','투영 바탕 화면 전체'),
       (560,870,995,965,(232,250,238),(0,150,75),'관측 영역','실제로 본 픽셀 · 고정'),
       (1035,870,1470,965,(255,238,248),(210,0,140),'구멍 + 경계 띠','못 본 곳 · 생성 담당')]
for x0,y0,x1,y1,fill,oc,t,sub in boxes:
    rrect((x0,y0,x1,y1),14,fill,oc,3)
    text((x0+x1)//2,y0+18,t,29,True,anchor='ma')
    text((x0+x1)//2,y0+58,sub,22,False,(80,88,102),'ma')
text(540,905,'=',34,True,anchor='ma')
text(1015,905,'+',34,True,anchor='ma')
text(85,985,'그래서 “관측 고정, 구멍·경계만 생성”은 기하 화면 전체를 다시 그리지 않고, 관측 영역은 그대로 두고 미관측 부분만 채운다는 뜻이다.',24,False,(55,62,75))

out='~/workspace/projects/reality-view-carla/results/2027-01-01_geometry_vs_observed_region/geometry_vs_observed_region.png'
import os
img.save(os.path.expanduser(out))
print(out)
