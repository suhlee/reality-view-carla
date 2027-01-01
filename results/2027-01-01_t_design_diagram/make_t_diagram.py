from PIL import Image, ImageDraw, ImageFont
import math
W,H=1920,1400
img=Image.new('RGB',(W,H),(248,250,252)); d=ImageDraw.Draw(img)
FB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'; FR='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def f(s,b=False): return ImageFont.truetype(FB if b else FR,s)
def txt(x,y,s,size=30,b=False,color=(30,41,59),anchor='ma'): d.text((x,y),s,font=f(size,b),fill=color,anchor=anchor)
def box(x,y,w,h,fill,outline=(71,85,105),r=22,width=3): d.rounded_rectangle([x,y,x+w,y+h],radius=r,fill=fill,outline=outline,width=width)
def arrow(x1,y1,x2,y2):
 d.line([x1,y1,x2,y2],fill=(37,78,160),width=6); a=math.atan2(y2-y1,x2-x1)
 for da in (2.65,-2.65): d.line([x2,y2,x2+24*math.cos(a+da),y2+24*math.sin(a+da)],fill=(37,78,160),width=6)
def card(x,y,w,h,title,lines,fill,ts=33,ls=27):
 box(x,y,w,h,fill); txt(x+w/2,y+22,title,ts,True); yy=y+16+ts+14
 for line in lines: txt(x+w/2,yy,line,ls); yy+=ls+8
txt(W/2,32,'T안 — 3D 공간(아틀라스) 생성',48,True,(15,23,42))
txt(W/2,98,'관측된 아틀라스는 고정 · 안 보이는 빈칸만 생성 · 렌더링해서 화면 · 지금 1위 0.7285',30,False,(71,85,105))
# Original T
card(55,160,400,225,'① 입력',['어안 RGB 4대 + 깊이 센서','위에서 본 지도(아틀라스)로 투영','1536×1536 · ±15m'],(254,243,199))
card(545,160,400,225,'② 아틀라스 (관측 고정)',['보인 곳은 그대로 고정','안 보인 곳은 빈칸(구멍)','관측/구멍 마스크'],(220,252,231))
card(1035,160,400,225,'③ UNet 빈칸 생성',['빈칸 색·무늬만 생성','관측 영역은 안 건드림','구멍·경계에 집중 ★'],(255,228,230))
card(1525,160,340,225,'④ 렌더링 → 화면',['뒤 8m · 높이 5m 시점','대표15 0.7285','표시50 0.6720'],(219,234,254))
arrow(455,272,545,272); arrow(945,272,1035,272); arrow(1435,272,1525,272)
# Current parallel redo
txt(55,420,'지금 서브1 실행 중: T 병렬 입력 융합 재실험 (raw+geometry · 층 주입 ON/OFF)',36,True,(15,23,42),'la')
card(55,475,400,240,'raw branch',['원본 어안 RGB','DINOv2 토큰 + RGB CNN','전용 인코더'],(219,234,254))
card(55,745,400,240,'geometry branch',['아틀라스 정렬 투영 RGB','base RGB + 관측/구멍 마스크','xy·LayerNorm·centering'],(220,252,231))
card(545,555,400,320,'Spatial Adapter',['patch xy · camera ray','카메라 위치·자세 yaw sin/cos','시간 · modality 임베딩','branch dropout · far-shuffle','far-scene InfoNCE 0.5만','aux 복원 손실 없음'],(254,243,199))
card(1035,475,400,240,'층 주입 ON / OFF',['ON: UNet 여러 층 주입','OFF: 입구(stem)에만 합침','같은 구조로 둘 다 실험'],(255,228,230))
card(1035,745,400,240,'아틀라스 UNet',['빈칸만 생성 · 관측 고정','구멍·경계 집중 ★','각 팔 1500스텝'],(255,228,230))
card(1525,610,340,240,'최종 화면',['렌더링 1920×1080','게이트 0.7285+0.01','엣지 유지 80%'],(219,234,254))
arrow(455,595,545,645); arrow(455,865,545,755); arrow(945,645,1035,595); arrow(1235,715,1235,745); arrow(1435,865,1525,755)
# bottom
box(55,1025,875,340,(255,255,255)); txt(492,1047,'본학습 전 진단 (실측)',34,True)
txt(492,1105,'geometry cosine 0.989 · attention entropy 0.995',28)
txt(492,1147,'→ 토큰 구분·집중 아직 약함 (기준 미달)',28)
txt(492,1189,'gradient 비율 4.50 · overfit 91.2% 통과',28)
txt(492,1231,'집중할 곳: 구멍 · 경계 (Lee 확정)',28,True)
box(990,1025,875,340,(255,255,255)); txt(1427,1047,'대조군 · 판정',34,True)
txt(1427,1105,'raw / geometry / all remove · far-shuffle',28)
txt(1427,1147,'층 주입 ON vs OFF 같은 조건 비교',28)
txt(1427,1189,'fusion > remove 이고 fusion > far-shuffle',28)
txt(1427,1231,'일 때만 입력 사용 증거',28)
img.save('/home/hatch/workspace/projects/reality-view-carla/results/2027-01-01_t_design_diagram/t_design_diagram.png')
print('saved',img.size)
