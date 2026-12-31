from PIL import Image, ImageDraw, ImageFont
W,H=2400,1600
img=Image.new('RGB',(W,H),(248,249,251)); d=ImageDraw.Draw(img)
FB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
FR='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def f(s,b=False): return ImageFont.truetype(FB if b else FR,s)
def box(x,y,w,h,title,lines,fill,outline=(70,80,95)):
    d.rounded_rectangle([x,y,x+w,y+h],28,fill=fill,outline=outline,width=4)
    d.text((x+w/2,y+28),title,font=f(42,True),fill=(20,25,35),anchor='ma')
    yy=y+95
    for ln in lines:
        d.text((x+w/2,yy),ln,font=f(31),fill=(45,55,70),anchor='ma'); yy+=44
def arrow(x1,y1,x2,y2,label=None):
    d.line([x1,y1,x2,y2],fill=(55,65,80),width=7)
    d.polygon([(x2,y2),(x2-24,y2-14),(x2-24,y2+14)],fill=(55,65,80))
    if label: d.text(((x1+x2)/2,y1-48),label,font=f(27,True),fill=(55,65,80),anchor='ma')
def badge(x,y,text,color):
    tw=d.textlength(text,font=f(28,True))+36
    d.rounded_rectangle([x,y,x+tw,y+48],24,fill=color)
    d.text((x+tw/2,y+7),text,font=f(28,True),fill=(255,255,255),anchor='ma')

d.text((80,55),'W안 · UVE식 시각 특징 파이프라인',font=f(64,True),fill=(15,20,30))
d.text((80,140),'테슬라 구조와 같은 흐름을 CARLA 어안4 + 깊이로 구현하는 안 · atlas 미사용',font=f(34),fill=(80,90,105))

# top row
box(70,260,430,300,'카메라 입력',['어안 4대 RGB','깊이 센서','최근 여러 시점'],(225,238,255))
box(620,260,500,300,'시각 특징 인코더',['DINO + CNN','UVE 역할','xy / ray 위치 정보'],(220,245,225))
box(1240,260,500,300,'최근 특징 구간',['시간 순서 특징','장면 위치·의미','어댑터로 전달'],(220,245,225))
box(1860,260,470,300,'Spatial Adapter',['특징 조각 정렬','생성기 층마다 주입','최신 특징 재주입'],(255,240,205))
arrow(500,410,610,410); arrow(1120,410,1230,410); arrow(1740,410,1850,410)
badge(650,585,'테슬라와 같음: 시각 특징 재사용',(35,145,80))
badge(1280,585,'다름: 실제 UVE 아님 · DINO+CNN 대체',(220,130,30))

# middle generator
box(620,760,500,320,'이전 생성 구간 8개',['ego-motion warp 정렬','노이즈 섞기','생성기 시작점'],(235,225,255))
box(1240,760,500,320,'생성기',['MeanFlow 방향','또는 FLUX','다음 8프레임 생성'],(255,225,225))
box(1860,760,470,320,'다음 화면 구간',['8프레임 출력','표시 화면','다음 입력으로 재사용'],(225,238,255))
arrow(1120,920,1230,920); arrow(1740,920,1850,920)
# adapter down to generator
d.line([2095,560,2095,660,1490,660,1490,750],fill=(220,130,30),width=7)
d.polygon([(1490,760),(1476,736),(1504,736)],fill=(220,130,30))
d.text((1790,690),'층마다 최신 특징 주입',font=f(30,True),fill=(180,100,20),anchor='ma')
# feedback
d.line([2095,1080,2095,1180,870,1180,870,1090],fill=(110,80,180),width=7)
d.polygon([(870,1080),(856,1104),(884,1104)],fill=(110,80,180))
d.text((1480,1195),'생성 구간을 다시 입력으로 피드백',font=f(30,True),fill=(110,80,180),anchor='ma')
badge(650,1100,'테슬라와 같음: 이전 구간 + 노이즈',(35,145,80))
badge(1280,1100,'테슬라와 같음: 8프레임 구간 생성',(35,145,80))

# bottom same/diff
box(70,1280,1110,250,'테슬라와 같은 부분',['시각 특징 재사용 · 이전 구간 노이즈 시작','8프레임 구간 생성 · 피드백 구조'],(232,248,238),(35,145,80))
box(1220,1280,1110,250,'테슬라와 다른 부분',['데이터 규모 · UVE 학습 수준 · 차량 연산','CARLA 어안+깊이 · 공개 생성기 가중치 사용'],(255,242,225),(220,130,30))
d.text((80,1550),'주의: 이전 생성 화면은 어댑터로 가지 않고 생성기 시작점으로만 들어갑니다.',font=f(28),fill=(90,100,115))
out='/home/hatch/workspace/projects/reality-view-carla/results/2026-12-31_w_uve_visual_feature/w_uve_pipeline_diagram.png'
img.save(out); print(out)
