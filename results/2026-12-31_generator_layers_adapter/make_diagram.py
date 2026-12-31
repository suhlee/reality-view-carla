from PIL import Image, ImageDraw, ImageFont
W,H=2400,1850
img=Image.new('RGB',(W,H),(248,250,252)); d=ImageDraw.Draw(img)
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def F(s,b=False): return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc' if b else font,s)
def box(x,y,w,h,title,lines,fill,outline=(71,85,105)):
    d.rounded_rectangle([x,y,x+w,y+h],radius=24,fill=fill,outline=outline,width=3)
    d.text((x+w/2,y+18),title,font=F(34,True),fill=(15,23,42),anchor='ma')
    yy=y+72
    for line in lines:
        d.text((x+w/2,yy),line,font=F(27),fill=(51,65,85),anchor='ma'); yy+=38
def arrow(x1,y1,x2,y2,color=(37,99,235),width=6):
    d.line([x1,y1,x2,y2],fill=color,width=width)
    d.polygon([(x2,y2),(x2-18,y2-10),(x2-18,y2+10)],fill=color)
def varrow(x,y1,y2,color=(37,99,235)):
    d.line([x,y1,x,y2],fill=color,width=6); d.polygon([(x,y2),(x-10,y2-18),(x+10,y2-18)],fill=color)

d.text((W/2,35),'생성기 층과 Spatial Adapter는 무슨 역할인가',font=F(52,True),fill=(15,23,42),anchor='ma')
d.text((W/2,105),'어댑터는 조건을 “어디에, 얼마나” 넣을지 정리하고, 생성기 층은 그 조건을 보며 화면을 단계별로 만든다',font=F(30),fill=(71,85,105),anchor='ma')

# Left encoder comparison
d.text((70,165),'1. 인코더 구성',font=F(38,True),fill=(15,23,42))
box(70,220,500,250,'인코더 하나',['RGB·깊이·semantic을','한 인코더에 같이 넣음','단순하지만 입력 종류가','섞여 위치 신호가 약해질 수 있음'],(254,249,195))
box(70,510,500,330,'전용 인코더 분리 (권장)',['RGB → DINO/CNN','깊이/기하 → 기하 인코더','semantic/map → 지도 인코더','instance/box → 위치 토큰 인코더','입력마다 맞는 방식으로 읽음'],(220,252,231))
arrow(570,345,690,345); arrow(570,675,690,675)
d.text((320,875),'채널로 그냥 붙이면 모델이 무시하기 쉬움',font=F(26,True),fill=(185,28,28),anchor='ma')
d.text((320,915),'전용 인코더 + remove/shuffle 증거 필요',font=F(26),fill=(71,85,105),anchor='ma')

# Adapter center
d.text((760,165),'2. Spatial Adapter',font=F(38,True),fill=(15,23,42))
box(700,220,620,620,'조건 정리 담당',['여러 branch 토큰 받기','토큰마다 위치 붙이기','patch xy · camera ray','카메라 위치/자세 · 시간','출력 화면 위치 query와 맞춤','cross-attention으로 필요한','branch만 골라 합치기','층별 주입 크기를 조절'],(219,234,254))
d.text((1010,875),'핵심: “무엇이 어디에 있는가”를',font=F(28,True),fill=(30,64,175),anchor='ma')
d.text((1010,915),'생성기가 읽을 수 있게 번역',font=F(28,True),fill=(30,64,175),anchor='ma')
arrow(1320,530,1440,530)

# Generator layers right
d.text((1510,165),'3. 생성기 층',font=F(38,True),fill=(15,23,42))
box(1460,220,860,150,'입력 시작점',['이전 생성 화면 + 노이즈  또는  노이즈 latent'],(255,237,213))
varrow(1890,370,405)
box(1460,405,860,130,'초기 층',['큰 구조 결정: 도로 방향, 차량 큰 위치, 화면 구도'],(254,226,226))
varrow(1890,535,570)
box(1460,570,860,130,'중간 층',['위치 확정: 차선, 횡단보도, 차량 경계'],(254,226,226))
varrow(1890,700,735)
box(1460,735,860,130,'후기 층',['세부 묘사: 질감, 그림자, 선명도'],(254,226,226))
varrow(1890,865,900)
box(1460,900,860,120,'출력 화면',['다음 프레임 또는 다음 8프레임 구간'],(220,252,231))

# Injection arrows from adapter to layers
for y,label in [(470,'초기 주입'),(635,'중간 주입'),(800,'후기 주입')]:
    d.line([1320,530,1385,530,1385,y,1445,y],fill=(37,99,235),width=5)
    d.polygon([(1460,y),(1442,y-9),(1442,y+9)],fill=(37,99,235))
    d.text((1385,y-42),label,font=F(22,True),fill=(37,99,235),anchor='ma')

# Bottom explanation
d.rounded_rectangle([70,1080,2330,1740],radius=28,fill=(255,255,255),outline=(203,213,225),width=3)
d.text((120,1115),'쉽게 비유하면',font=F(38,True),fill=(15,23,42))
lines=[
'• 인코더 = 카메라·깊이·지도 정보를 읽는 눈',
'• Spatial Adapter = 읽은 정보를 출력 화면 위치에 맞게 정리하는 편집자',
'• 생성기 층 = 그림을 단계별로 그리는 화가. 초기 층은 큰 구도, 중간 층은 위치, 후기 층은 세부 묘사를 맡음',
'• 최신 층 주입 = 그림 그리는 중간중간 최신 카메라 정보를 다시 보여주는 것',
'• 이전 생성 화면은 어댑터로 가지 않고 생성기 시작점으로만 들어감',
'• 어댑터 주입이 너무 약하면 무시되고, 너무 강하면 평균 도로로 화면을 덮음',
'• 그래서 hidden 대비 주입 RMS 비율, far-shuffle 대조, remove/shuffle 입력 사용 증거를 같이 봐야 함',
]
yy=1185
for line in lines:
    d.text((140,yy),line,font=F(31),fill=(51,65,85)); yy+=62
d.text((W/2,1780),'결론: 인코더 하나도 가능하지만, 입력 종류가 다르면 전용 인코더 분리 + Spatial Adapter 위치 정렬이 더 맞다',font=F(32,True),fill=(30,64,175),anchor='ma')
out='/home/hatch/workspace/projects/reality-view-carla/results/2026-12-31_generator_layers_adapter/generator_layers_adapter_diagram.png'
img.save(out)
print(out)
