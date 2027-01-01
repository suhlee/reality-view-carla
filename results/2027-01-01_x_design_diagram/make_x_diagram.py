from PIL import Image, ImageDraw, ImageFont
W,H=1920,1320
img=Image.new('RGB',(W,H),(248,250,252)); d=ImageDraw.Draw(img)
FB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'; FR='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def f(s,b=False): return ImageFont.truetype(FB if b else FR,s)
def txt(x,y,s,size=30,b=False,color=(30,41,59),anchor='ma'):
    d.text((x,y),s,font=f(size,b),fill=color,anchor=anchor)
def box(x,y,w,h,fill,outline=(71,85,105),r=22,width=3):
    d.rounded_rectangle([x,y,x+w,y+h],radius=r,fill=fill,outline=outline,width=width)
def arrow(x1,y1,x2,y2):
    d.line([x1,y1,x2,y2],fill=(37,78,160),width=6)
    import math
    a=math.atan2(y2-y1,x2-x1)
    for da in (2.65,-2.65):
        d.line([x2,y2,x2+24*math.cos(a+da),y2+24*math.sin(a+da)],fill=(37,78,160),width=6)
def card(x,y,w,h,title,lines,fill,ts=34,ls=28):
    box(x,y,w,h,fill)
    txt(x+w/2,y+24,title,ts,True)
    yy=y+18+ts+14
    for line in lines:
        txt(x+w/2,yy,line,ls); yy+=ls+8

txt(W/2,34,'X안 — 깊이·기하·시간·진단 최대한, 어안 RGB는 꽤 낮게',48,True,(15,23,42))
txt(W/2,100,'시간과 진단도 실제 입력으로 넣는다 · 생성은 주변만 · ego 차는 따로 렌더링',30,False,(71,85,105))

# front inputs column
card(55,165,400,205,'① 깊이 · 기하 입력',['깊이 센서 · 거리','출력 화면 정렬 투영 latent','관측 / 구멍 마스크','camera ray · ego pose'],(219,234,254),33,27)
card(55,400,400,205,'② 시간 입력 ★',['프레임 시간 · 시간 간격 Δt','ego-motion / pose 변화','이전→현재 이동량','시간 임베딩 토큰'],(254,249,195),33,27)
card(55,635,400,205,'③ 진단 입력 ★',['semantic · map · waypoint','instance · actor box','전용 인코더로 입력','진단 팔에서만 사용'],(255,237,213),33,27)
# low rgb
card(55,870,400,170,'어안 RGB (낮은 비중)',['전용 인코더 거쳐 입력','비중 0 / 낮음 / 기존 비교'],(241,245,249),31,27)

# encoders
card(545,165,400,305,'전용 인코더들',['기하: xy 임베딩·LayerNorm','토큰 centering','시간: Δt·pose 변화 인코더','진단: 종류별 전용 인코더','어안 RGB 전용 인코더 ★','DINOv2 + RGB CNN · 낮은 가중치'],(220,252,231),34,26)
card(545,500,400,240,'Spatial Adapter',['patch xy · camera ray','ego pose · yaw sin/cos','시간 · modality 임베딩','branch dropout · far-shuffle'],(254,243,199),34,28)
card(545,800,400,240,'마지막 생성 화면',['ego-motion warp 정렬','+ 노이즈 섞기 (sigma)','생성기 시작점/힌트만','어댑터에는 넣지 않음'],(237,233,254),34,28)

arrow(455,267,545,300)
arrow(455,502,545,390)
arrow(455,737,545,420)
# 어안 RGB도 어댑터로 바로 가지 않고 전용 인코더를 거친다 (왼쪽 통로로 우회)
d.line([455,955,500,955,500,400],fill=(37,78,160),width=6)
arrow(500,400,545,400)
arrow(745,470,745,500)
arrow(945,560,1035,340)

card(1035,165,400,270,'④ 생성기 층 주입',['층 주입 ON 팔','층 주입 OFF 팔','둘 다 실험','hidden 대비 주입 RMS 기록'],(255,228,230),34,28)
card(1035,500,400,240,'⑤ 생성기 시작점',['노이즈 섞인 마지막 화면','에서 다음 화면 생성','주변만 생성'],(255,228,230),34,28)
arrow(1235,435,1235,500)
arrow(945,920,1035,680)
arrow(1435,620,1525,620)

card(1525,500,340,240,'⑥ 최종 화면',['생성된 주변','+ ego Model3 따로 합성','GT | 결과 비교'],(219,234,254),34,28)
card(1525,165,340,270,'주의: 진단 팔 분리',['진단 입력은 상한 확인용','본선 채택 증거 아님','본선 팔과 분리 기록','시간 입력은 본선 포함'],(255,255,255),31,27)
arrow(1435,300,1525,300)

# bottom
box(55,1080,875,205,(255,255,255))
txt(492,1102,'학습 압력 · 본학습 전 진단',34,True)
txt(492,1160,'far-scene InfoNCE 0.5만 · aux 복원 손실 없음',28)
txt(492,1202,'cosine · branch gradient · entropy · 8장면 overfit 재측정',28)
txt(492,1244,'어안 RGB 비중을 낮춘 X 조건에서 다시 측정',28)

box(990,1080,875,205,(255,255,255))
txt(1427,1102,'대조군 · 판정',34,True)
txt(1427,1160,'기하 / 시간 / 진단 / 어안 RGB remove · far-shuffle',28)
txt(1427,1202,'prev remove / shuffle / nowarp · sigma · 층 주입 on/off',28)
txt(1427,1244,'fusion > remove 이고 fusion > far-shuffle 일 때만 입력 사용 증거',27)

img.save('/home/hatch/workspace/projects/reality-view-carla/results/2027-01-01_x_design_diagram/x_design_diagram.png')
print('saved',img.size)
