from PIL import Image, ImageDraw, ImageFont
import math, os
W,H=2600,1820
img=Image.new('RGB',(W,H),(248,250,252)); d=ImageDraw.Draw(img)
FB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
FR='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def F(s,b=False): return ImageFont.truetype(FB if b else FR,s)
NAVY=(23,37,58); GRAY=(88,101,117); BLUE=(37,82,166); RED=(205,35,45); GREEN=(22,137,78); ORANGE=(196,105,12); PURPLE=(111,76,183)
def text(x,y,s,size=24,b=False,color=NAVY,anchor='ma',spacing=6):
    d.multiline_text((x,y),s,font=F(size,b),fill=color,anchor=anchor,align='center',spacing=spacing)
def box(x,y,w,h,title,body,fill,outline=(70,86,105),title_size=29,body_size=22,dashed=False,width=3):
    if dashed:
        # dashed rounded-ish rectangle
        for i in range(x,x+w,28): d.line([(i,y),(min(i+16,x+w),y)],fill=outline,width=width); d.line([(i,y+h),(min(i+16,x+w),y+h)],fill=outline,width=width)
        for i in range(y,y+h,28): d.line([(x,i),(x,min(i+16,y+h))],fill=outline,width=width); d.line([(x+w,i),(x+w,min(i+16,y+h))],fill=outline,width=width)
        d.rounded_rectangle([x+3,y+3,x+w-3,y+h-3],radius=22,fill=fill)
    else:
        d.rounded_rectangle([x,y,x+w,y+h],radius=24,fill=fill,outline=outline,width=width)
    text(x+w/2,y+18,title,title_size,True)
    if body: text(x+w/2,y+18+(title.count(chr(10))+1)*(title_size+6)+10,body,body_size,False,(45,58,74),spacing=5)
def arrow(x1,y1,x2,y2,color=BLUE,width=5):
    d.line([(x1,y1),(x2,y2)],fill=color,width=width)
    a=math.atan2(y2-y1,x2-x1); L=18
    for da in (2.65,-2.65): d.line([(x2,y2),(x2+L*math.cos(a+da),y2+L*math.sin(a+da))],fill=color,width=width)
def elbow(points,color=BLUE,width=5):
    d.line(points,fill=color,width=width,joint='curve')
    x1,y1=points[-2]; x2,y2=points[-1]; arrow(x1,y1,x2,y2,color,width)

text(W/2,28,'최종 전체 설계 — 관측은 고정, 미관측만 정보 많이 받아 생성',52,True)
text(W/2,96,'병렬 전용 인코더 → Spatial Adapter·register token → 조건 분리 주입 → 공유 장면 표현 → 생성·Gaussian·Planner head',27,False,GRAY)
# legend
box(50,142,700,52,'','',(255,255,255),(180,190,202),1,1)
d.rounded_rectangle([75,158,125,178],radius=6,fill=(219,234,254),outline=BLUE,width=2); text(135,154,'본선 입력',21,False,NAVY,'la')
d.rounded_rectangle([285,158,335,178],radius=6,fill=(255,237,213),outline=ORANGE,width=2); text(345,154,'이전 화면 경로',21,False,NAVY,'la')
d.rounded_rectangle([545,158,595,178],radius=6,fill=(243,232,255),outline=PURPLE,width=2); text(605,154,'진단 전용',21,False,NAVY,'la')
text(2550,150,'목표 화면: 뒤 8m · 높이 5m',24,True,ORANGE,'ra')

headers=[(240,'① 입력 branch (병렬)'),(670,'② 전용 인코더'),(1095,'③ 마스크 분리 · 융합'),(1510,'④ 공유 장면 · 조건 주입'),(1935,'⑤ head · 합성'),(2360,'⑥ 출력')]
for x,s in headers: text(x,212,s,27,True,BLUE)

# columns
# inputs / encoders rows
rows=[255,430,605,780,955]
box(50,rows[0],380,150,'어안 RGB 4대','190° 원본 화면\n최근 여러 시점 · 색·질감·차선',(219,234,254),BLUE)
box(480,rows[0],380,150,'시각 특징 인코더','DINOv2 토큰 + RGB CNN\nUVE식 최근 특징 구간 재사용',(220,252,231),GREEN)
box(50,rows[1],380,150,'깊이 · geometry','깊이 센서 · 거리 · 신뢰도\n아틀라스/출력 화면 정렬 투영',(220,252,231),GREEN)
box(480,rows[1],380,150,'geometry 인코더','base RGB + 관측/구멍 마스크\nxy · LayerNorm · centering',(220,252,231),GREEN)
box(50,rows[2],380,150,'pose · 시간','camera ray · 위치·자세 · yaw sin/cos\nΔt · ego-motion · 목표 시점',(254,249,195),(161,98,7))
box(480,rows[2],380,150,'pose·시간 인코더','전역 token 별도 branch\npatch xy · 시간 · modality 표시',(254,249,195),(161,98,7))
box(50,rows[3],380,150,'진단 입력 ★','semantic · map · waypoint\ninstance · actor box',(243,232,255),PURPLE,dashed=True)
box(480,rows[3],380,150,'진단 전용 인코더','종류별 전용 통로\n진단 arm 전용 · 본선 채택 근거 아님',(243,232,255),PURPLE,dashed=True)
box(50,rows[4],380,150,'이전 생성 구간 8개 ★','직전 생성 화면 구간\n다음 화면의 시작 재료',(255,237,213),ORANGE)
box(480,rows[4],380,150,'warp + 노이즈 혼합','ego-motion 정렬 + 노이즈\n생성기 시작점만 · adapter 아님',(255,237,213),ORANGE)
for y in rows: arrow(430,y+75,478,y+75,BLUE if y!=rows[4] else ORANGE)

# mask and adapter
box(910,255,370,205,'마스크로 분리 ★','관측: 실제로 본 곳\n미관측: 구멍 + 경계 띠\n같은 좌표(x, y)로 위치 공유',(219,234,254),BLUE,30,22)
box(910,495,370,330,'Spatial Adapter\n+ register token','patch xy · camera ray\n카메라 위치·자세 · yaw sin/cos\n시간 · modality embedding\n출력/아틀라스 셀에서 질의\nbranch dropout · far-shuffle\n구멍·경계에 집중 ★',(237,233,254),PURPLE,30,22)
box(910,860,370,245,'조건 분리 주입 ★','raw → local / register\ngeometry → dense residual·additive\npose·시간 → 전역 token\n진단 → 전용 dense (진단만)\n층 주입 ON/OFF 둘 다\n최신 특징 재주입 · RMS 기록',(255,237,213),ORANGE,30,21)
for y,ty in zip(rows[:4],[560,620,680,760]): arrow(860,y+75,908,ty,PURPLE if y==rows[3] else BLUE)
arrow(760,430,980,462,BLUE) # geometry encoder to mask
arrow(1095,825,1095,858,ORANGE)

# observed bypass
box(1330,255,360,205,'관측 영역 → 고정 복사','생성기가 다시 만들지 않음\n관측 atlas/Gaussian 그대로 통과\n점수의 바탕 · 덮어쓰기 금지',(220,252,231),GREEN,30,22)
arrow(1280,357,1328,357,GREEN,6)
# shared scene
d.rounded_rectangle([1330,495,1690,825],radius=24,fill=(30,64,175),outline=(30,64,175),width=3)
text(1510,513,'공유 장면 표현',32,True,(255,255,255))
text(1510,575,'공간 + 시간 + 객체를\n하나의 장면 상태로 융합\n\n본 곳과 못 본 곳을 함께 표현\n세 head가 같은 표현을 읽음\n\n시점 이동·시간 연속성 유지',22,False,(255,255,255),spacing=5)
arrow(1280,660,1328,660,BLUE,6)
box(1330,860,360,245,'미관측 정보 최대 입력','구멍 위치·경계·거리\nraw 특징 · geometry · pose·시간\n진단은 진단 arm에서만 추가\n관측 고정 ON/OFF 대조',(254,226,226),RED,30,22)
arrow(1280,982,1328,982,RED,5)
arrow(1510,825,1510,858,RED)

# red dashed unobserved zone around generation-related boxes (draw behind? overlay outline only)
for i in range(1320,2145,34):
    d.line([(i,845),(min(i+20,2145),845)],fill=RED,width=5); d.line([(i,1120),(min(i+20,2145),1120)],fill=RED,width=5)
for i in range(845,1120,34):
    d.line([(1320,i),(1320,min(i+20,1120))],fill=RED,width=5); d.line([(2145,i),(2145,min(i+20,1120))],fill=RED,width=5)
text(1732,1128,'빨간 점선 안 = 미관측(구멍·경계) 전용 처리 구간',22,True,RED)

# heads
box(1750,255,370,205,'합성 ★','고정 관측 + 생성 구멍\n+ ego Model3 따로 렌더링\n경계에서 이어 붙임',(219,234,254),BLUE,30,22)
box(1750,495,370,205,'Gaussian / atlas head','관측 Gaussian·atlas 셀 고정\n구멍 셀에만 추가 생성\n3D 장면 · 시점 바꿔 렌더',(220,252,231),GREEN,29,22)
box(1750,735,370,205,'생성 head ★','구멍 + 경계 띠만 생성\n이전 구간8 warp+노이즈 시작점\n층 주입 ON/OFF 비교',(254,226,226),RED,30,22)
box(1750,955,370,150,'Planner head','주행 경로·waypoint 보조 출력\n화면 품질 평가와 분리',(237,233,254),PURPLE,29,22)
arrow(1690,600,1748,600,GREEN)
arrow(1690,760,1748,800,RED)
elbow([(1690,790),(1715,790),(1715,1030),(1748,1030)],PURPLE,5)
arrow(1690,982,1748,860,RED,5)
# observed to composite, generated/gaussian to composite
arrow(1690,357,1748,357,GREEN,6)
elbow([(1935,735),(1935,705),(1960,705),(1960,462)],RED,5)
elbow([(1840,495),(1840,475),(1880,475),(1880,462)],GREEN,4)
# prev direct to generation head (orange route below)
elbow([(860,1030),(900,1030),(900,1185),(1935,1185),(1935,942)],ORANGE,6)
text(1420,1195,'핵심 경로: 이전 생성 구간은 adapter·공유 표현을 거치지 않고 생성 head 시작점으로 직접 들어간다',23,True,ORANGE)

# outputs
box(2170,255,380,205,'최종 화면 · 영상','뒤 8m · 높이 5m\n대표15 / 표시50\n구멍·경계 지표 분리 보고',(220,252,231),GREEN,30,22)
box(2170,495,380,205,'렌더 가능한 3D 장면','atlas / Gaussian 장면\n시점 이동 가능\n관측 고정 + 추가분 합성',(219,234,254),BLUE,29,22)
box(2170,735,380,205,'다음 구간 입력','생성 구간을 다시 입력으로 피드백\n시간 연속성 · 떨림 감소 목표\n오류 누적은 노이즈·대조로 확인',(255,237,213),ORANGE,29,22)
box(2170,955,380,150,'주행 경로','waypoint / trajectory\n화면 점수와 분리 평가',(237,233,254),PURPLE,29,22)
arrow(2120,357,2168,357,GREEN,6); arrow(2120,600,2168,600,BLUE); arrow(2120,837,2168,837,ORANGE); arrow(2120,1030,2168,1030,PURPLE)
# feedback loop
elbow([(2550,837),(2575,837),(2575,1245),(240,1245),(240,1107)],ORANGE,5)
text(1300,1255,'되먹임 루프: 출력 구간 → 다음 이전 생성 구간 (구간마다 반복)',23,True,ORANGE)

# bottom panels
box(50,1325,800,390,'학습 압력 · 본학습 전 진단','far-scene InfoNCE 0.5만 · geometry aux 복원 손실 없음\n위치손실(차선·윤곽) · flow loss · hard-negative\nbranch dropout · 조건 scale sweep · pose 교란\n\n본학습 전: correct vs far-shuffle cosine\nbranch gradient · attention entropy · 8장면 overfit\n주입 RMS / hidden RMS 비율 기록',(255,255,255),(100,116,139),30,22)
box(900,1325,800,390,'대조군 · 판정','branch별 remove · far-shuffle · pose 교란\nprev remove / shuffle / nowarp · 노이즈 비율\n층 주입 ON vs OFF · 관측 고정 ON vs OFF\n1프레임 vs 구간8 vs 구간8+최신 층 주입\n\nfusion > remove 이고 fusion > far-shuffle\n일 때만 입력 사용 증거로 인정\n게이트: ΔSSIM ≥ +0.01 · edge 유지 80% · 표시50 하락 없음',(255,255,255),(100,116,139),30,22)
box(1750,1325,800,390,'적용 원칙 · 주의','본선: 어안 RGB 4대 + 깊이 센서만\n진단 semantic/map/waypoint/instance/box는 진단 arm 전용\n이전 화면은 생성기 시작점만, adapter로 넣지 않음\nego Model3는 따로 합성, 생성기는 주변·구멍만 담당\n\n해상도 축 분리 표기: 감독/렌더/생성/atlas/깊이\n1920 아닌 축은 한계로 명시 · 먼 거리 선명도도 확인\n품질 우선, 속도·지연 측정은 별도 할 일',(255,251,235),ORANGE,30,22)

text(W/2,1760,'핵심: 마스크 분리 → 관측 고정 복사 + 미관측 구멍·경계만 생성 → ego 따로 합성. 조건은 병렬 전용 인코더와 분리 주입으로 읽히게 만든다.',26,True,NAVY)
out=os.path.join(os.path.dirname(__file__),'final_general_design.png')
img.save(out)
print(out)
