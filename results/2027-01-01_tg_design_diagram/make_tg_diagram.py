from PIL import Image, ImageDraw, ImageFont
import math, os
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
txt(W/2,32,'T-G안 — 구멍 가우시안 생성',48,True,(15,23,42))
txt(W/2,98,'관측 가우시안은 고정 · 안 보이는 지면 셀에만 가우시안 추가 · 대표15 0.6751',30,False,(71,85,105))
card(55,160,400,225,'① 입력',['어안 RGB 4대 + 깊이 센서','깊이만 사용 · 시맨틱 GT 없음','자차 Model3'],(254,243,199))
card(545,160,400,225,'② G 관측 가우시안',['보인 곳 가우시안 고정','얼려서 안 건드림','G 기본값 0.6747'],(220,252,231))
card(1035,160,400,225,'③ 구멍 셀 찾기',['지면 격자 192×192 · ±15m','셀 15.625cm','미관측 셀만 후보'],(255,228,230))
card(1525,160,340,225,'④ 렌더링 → 화면',['뒤 8m · 높이 5m 시점','대표15 0.6751','표시50 0.6515'],(219,234,254))
arrow(455,272,545,272); arrow(945,272,1035,272); arrow(1435,272,1525,272)
txt(55,420,'생성 헤드: 작은 CNN이 구멍 셀마다 추가 가우시안을 예측',36,True,(15,23,42),'la')
card(55,475,400,240,'tg_atlas 팔',['조화 채움 아틀라스 색 입력','초기 색으로도 사용','표시50 +0.0006'],(219,234,254))
card(55,745,400,240,'tg_noatlas 팔',['채움 색 조건 없음','관측 평균색 초기화','표시50 -0.0007'],(220,252,231))
card(545,555,400,320,'작은 CNN 헤드',['위치 오프셋 예측','색 예측','투명도 예측','크기 예측','팔·씨앗마다 400스텝','손실 L1 + 8×윤곽'],(254,243,199))
card(1035,475,400,240,'추가 가우시안',['구멍 셀에만 추가','3D 공간에 놓음','시점 이동 가능'],(255,228,230))
card(1035,745,400,240,'관측 + 추가 합성',['관측 가우시안 그대로','추가분만 얹음','구멍·경계 집중 ★'],(255,228,230))
card(1525,610,340,240,'최종 화면',['게이트 +0.01 미달','실제 +0.0004','채택 없음'],(219,234,254))
arrow(455,595,545,645); arrow(455,865,545,755); arrow(945,645,1035,595); arrow(1235,715,1235,745); arrow(1435,865,1525,755)
box(55,1025,875,340,(255,255,255)); txt(492,1047,'왜 게이트를 못 넘었나',34,True)
txt(492,1105,'채울 구멍 자체가 작음 · 관측 약 88%',28)
txt(492,1147,'커버리지 +0.0016만 증가',28)
txt(492,1189,'비지면·자차·가림 구멍에는 닿지 않음',28)
txt(492,1231,'추가 가우시안이 화면을 거의 안 바꿈',28,True)
box(990,1025,875,340,(255,255,255)); txt(1427,1047,'판정 · 현재 상태',34,True)
txt(1427,1105,'엣지 유지 99.66% 통과',28)
txt(1427,1147,'아틀라스 조건은 연속성에만 도움',28)
txt(1427,1189,'T-G 단독 채택 없음 · 큐에 없음',28)
txt(1427,1231,'결합 후보로만 남김',28)
out=os.path.expanduser('~/workspace/projects/reality-view-carla/results/2027-01-01_tg_design_diagram/tg_design_diagram.png')
img.save(out); print('saved',out,img.size)
