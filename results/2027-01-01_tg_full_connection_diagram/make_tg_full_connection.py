from PIL import Image, ImageDraw, ImageFont
import math, os
W,H=1920,1650
img=Image.new('RGB',(W,H),(248,250,252)); d=ImageDraw.Draw(img)
FB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'; FR='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def f(s,b=False): return ImageFont.truetype(FB if b else FR,s)
def txt(x,y,s,size=30,b=False,color=(30,41,59),anchor='ma'): d.text((x,y),s,font=f(size,b),fill=color,anchor=anchor)
def box(x,y,w,h,fill,outline=(71,85,105),r=22,width=3): d.rounded_rectangle([x,y,x+w,y+h],radius=r,fill=fill,outline=outline,width=width)
def arrow(x1,y1,x2,y2,color=(37,78,160),width=6):
 d.line([x1,y1,x2,y2],fill=color,width=width); a=math.atan2(y2-y1,x2-x1)
 for da in (2.65,-2.65): d.line([x2,y2,x2+24*math.cos(a+da),y2+24*math.sin(a+da)],fill=color,width=width)
def card(x,y,w,h,title,lines,fill,ts=34,ls=28):
 box(x,y,w,h,fill); txt(x+w/2,y+20,title,ts,True); yy=y+18+ts+16
 for line in lines: txt(x+w/2,yy,line,ls); yy+=ls+9

txt(W/2,30,'T-G 전체 연결 그림 — 위(관측)와 아래(생성 헤드)는 어떻게 연결되나',46,True,(15,23,42))
txt(W/2,96,'연결의 핵심: 같은 지면 격자 셀 좌표(x, y)를 공유 · 관측은 고정 통과 · 생성 헤드는 구멍 셀만 담당',30,False,(71,85,105))

# 1 input top center-left
card(55,165,430,215,'① 입력',['어안 RGB 4대 + 깊이 센서','깊이만 사용 · 시맨틱 GT 없음','자차 Model3 따로 렌더링'],(254,243,199))
# split arrows down to two branches
arrow(270,380,270,445)
d.line([270,445,1370,445],fill=(37,78,160),width=6)
arrow(270,445,270,500)
arrow(1370,445,1370,500)
txt(820,408,'입력이 두 갈래로 갈라짐',28,True,(37,78,160))

# Left branch: observed Gaussians bypass
card(55,500,430,250,'②-A 관측 가우시안 (G)',['보인 곳만 3D 가우시안으로','얼려서 고정 · 안 건드림','G 기본값 대표15 0.6747','생성 헤드를 거치지 않음'],(220,252,231))
# Right branch: grid + hole mask + atlas color
card(1155,500,430,250,'②-B 지면 격자 + 구멍 마스크',['192×192 · ±15m · 셀 15.6cm','어느 셀이 관측/구멍인지 표시','tg_atlas: 채움 아틀라스 색 입력','tg_noatlas: 관측 평균색 초기화'],(255,228,230),ls=27)

# Shared coordinate connector between branches (dashed-ish)
for x in range(500,1145,36):
    d.line([x,625,x+20,625],fill=(190,24,93),width=5)
txt(820,565,'같은 셀 좌표 (x, y) 공유',30,True,(190,24,93))
txt(820,648,'관측 셀 위치 ↔ 구멍 셀 위치가',27,False,(190,24,93))
txt(820,686,'같은 지도 위에서 맞물림',27,False,(190,24,93))

# CNN head under right branch
arrow(1370,750,1370,820)
txt(1400,762,'구멍 셀만 입력',28,True,(37,78,160),'la')
card(1155,820,430,270,'③ 작은 CNN 생성 헤드',['구멍 셀마다 예측:','위치 오프셋 · 색','투명도 · 크기','400스텝 · 손실 L1 + 8×윤곽'],(254,243,199))

# Additional Gaussians
arrow(1370,1090,1370,1155)
txt(1400,1102,'셀 좌표에 배치',28,True,(37,78,160),'la')
card(1155,1155,430,215,'④ 추가 가우시안',['구멍 셀에만 새로 얹음','3D 공간에 놓여 시점 이동 가능','구멍·경계 집중 ★'],(255,228,230))

# Bypass arrow left branch down to merge
arrow(270,750,270,1262,color=(22,163,74))
txt(300,930,'관측은 그대로 통과 (고정)',28,True,(22,163,74),'la')
txt(300,972,'CNN이 다시 만들지 않음',27,False,(22,163,74),'la')

# Merge center bottom
card(700,1155,400,215,'⑤ 관측 + 추가 합성',['관측 가우시안 그대로','추가분만 구멍에 얹음','한 장면으로 합쳐짐'],(219,234,254))
arrow(270,1262,700,1262,color=(22,163,74))
arrow(1155,1262,1100,1262)

# Render + final
arrow(960,1370,960,1435)
card(585,1435,750,165,'⑥ 렌더링 → 최종 화면',['뒤 8m · 높이 5m 시점 · 대표15 0.6751 · 표시50 0.6515','게이트 +0.01 미달 (실제 +0.0004) · 단독 채택 없음 · 큐에 없음'],(219,234,254),ls=27)

out=os.path.expanduser('~/workspace/projects/reality-view-carla/results/2027-01-01_tg_full_connection_diagram/tg_full_connection_diagram.png')
img.save(out); print('saved',out,img.size)
