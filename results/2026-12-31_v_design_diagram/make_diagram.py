from PIL import Image, ImageDraw, ImageFont
import os
W,H=1920,1180
img=Image.new('RGB',(W,H),(248,249,251))
d=ImageDraw.Draw(img)
FB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
FR='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def f(s,b=True): return ImageFont.truetype(FB if b else FR,s)
def box(x,y,w,h,fill,outline=(70,80,95),r=22,lw=3):
    d.rounded_rectangle([x,y,x+w,y+h],radius=r,fill=fill,outline=outline,width=lw)
def text(x,y,s,size=30,color=(25,30,40),bold=True,anchor='la',spacing=6):
    d.multiline_text((x,y),s,font=f(size,bold),fill=color,anchor=anchor,spacing=spacing,align='center' if anchor=='ma' else 'left')
def arrow(x1,y1,x2,y2,color=(60,70,85),w=5):
    d.line([x1,y1,x2,y2],fill=color,width=w)
    # arrow head horizontal mostly
    if abs(x2-x1)>=abs(y2-y1):
        s=1 if x2>x1 else -1
        d.polygon([(x2,y2),(x2-18*s,y2-10),(x2-18*s,y2+10)],fill=color)
    else:
        s=1 if y2>y1 else -1
        d.polygon([(x2,y2),(x2-10,y2-18*s),(x2+10,y2-18*s)],fill=color)

text(60,36,'V안 ORV(Open Reality View) 설계 — 병렬 인코더 + 공유 장면 표현 + 병렬 헤드',42)
text(60,92,'핵심: 입력을 순서대로 얹지 않고, 각 branch가 병렬로 읽은 뒤 하나의 장면 표현으로 합친다',27,(90,100,115),False)

# left inputs
text(60,140,'① 입력 branch (병렬)',30,(20,90,160))
inputs=[
 ('어안 카메라 4대 RGB','원본 화면 그대로\nDINOv2 특징 추출',(219,234,254)),
 ('깊이 센서 + 기하','깊이·투영·관측 마스크\n구멍 위치 표시',(220,252,231)),
 ('시간 branch','이전 프레임·ego 움직임\n가려졌던 곳 보완',(254,243,199)),
 ('진단 입력 (선택)','시맨틱·지도·박스\n본선 채택 증거 아님',(243,232,255)),
]
y=185
for title,desc,fill in inputs:
    box(60,y,360,112,fill)
    text(240,y+14,title,29,anchor='ma')
    text(240,y+50,desc,21,(70,80,95),False,anchor='ma',spacing=3)
    arrow(420,y+52,560,400)
    y+=122

# middle encoder / shared
box(560,235,360,330,(255,255,255),(20,90,160),26,5)
text(740,252,'② 인코더 +\nSpatial Adapter',28,(20,90,160),anchor='ma')
text(740,330,'DINO 특징\n+ RGB CNN 특징\n+ 깊이/기하 latent\n+ 시간·위치 정보',27,(40,50,65),False,anchor='ma',spacing=8)
d.line([600,480,880,480],fill=(200,210,225),width=3)
text(740,495,'cross-attention으로\n어디에 무엇이 있는지 정렬',24,(90,100,115),False,anchor='ma')

arrow(920,400,1030,400)
box(1030,250,300,300,(30,64,175),(30,64,175),26,5)
text(1180,285,'③ 공유 장면 표현',32,(255,255,255),anchor='ma')
text(1180,340,'4D foundation model\n카메라 + 시간 축을\n하나의 장면으로 융합',26,(219,234,254),False,anchor='ma',spacing=8)
text(1180,465,'세 헤드가 같은 표현을\n병렬로 읽음',24,(255,255,255),anchor='ma')

# heads right
text(1420,140,'④ 병렬 헤드 (동시에)',30,(160,60,20))
heads=[
 ('생성 head','MeanFlow\n가상 카메라 화면 생성\n→ 후방 8m · 상방 5m',(255,237,213)),
 ('Gaussian head','4DGS\n시간에 따라 변하는\n3D Gaussian 장면',(220,252,231)),
 ('Planner head','주행 경로 예측\n차량이 갈 길 표시\n(화면 품질과 별도)',(243,232,255)),
]
y=185
for title,desc,fill in heads:
    arrow(1330,400,1420,y+70)
    box(1420,y,440,150,fill,(160,90,40))
    text(1640,y+14,title,30,anchor='ma')
    text(1640,y+54,desc,22,(70,80,95),False,anchor='ma',spacing=3)
    y+=162

# bottom comparison
box(60,700,1800,420,(255,255,255),(120,130,145),24,3)
text(90,722,'지금 한 probe와 본실험의 차이',34)
# probe column
box(90,775,870,315,(255,251,235),(217,164,65))
text(120,792,'지금: V 병렬 probe (축소 검증)',30,(146,64,14))
text(120,840,'• 공식 ORV 코드·가중치 미공개 → 구조만 참고\n• 축소 구조로 병렬 연결이 도는지 확인\n• 결과 SSIM 0.6896, 화면은 괜찮음\n• remove / shuffle도 0.6895~0.6896\n  → 입력 branch를 실제로 쓴 증거는 없음',25,(55,65,80),False,spacing=7)
# main column
box(990,775,840,315,(236,253,245),(16,140,90))
text(1020,792,'다음: V 본실험 (제대로 검증)',30,(6,95,70))
text(1020,840,'• 원본 어안 4대 DINO 특징을 직접 입력\n• 병렬 branch + Spatial Adapter를 강하게 연결\n• branch dropout + branch별 remove/shuffle 대조\n• fusion이 remove·shuffle보다 모두 높아야 입력 사용 인정\n• 게이트: ΔSSIM +0.01 이상, edge 유지 80% 이상',25,(55,65,80),False,spacing=7)

out=os.path.expanduser('~/workspace/projects/reality-view-carla/results/2026-12-31_v_design_diagram/v_design_diagram.png')
img.save(out)
print(out, img.size)
