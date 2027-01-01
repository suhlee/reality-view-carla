from PIL import Image, ImageDraw, ImageFont
import math
W,H=1920,1320
img=Image.new('RGB',(W,H),(248,250,252)); d=ImageDraw.Draw(img)
FB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'; FR='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def f(s,b=False): return ImageFont.truetype(FB if b else FR,s)
def txt(x,y,s,size=30,b=False,color=(30,41,59),anchor='ma'): d.text((x,y),s,font=f(size,b),fill=color,anchor=anchor)
def box(x,y,w,h,fill,outline=(71,85,105),r=22,width=3): d.rounded_rectangle([x,y,x+w,y+h],radius=r,fill=fill,outline=outline,width=width)
def arrow(x1,y1,x2,y2):
 d.line([x1,y1,x2,y2],fill=(37,78,160),width=6); a=math.atan2(y2-y1,x2-x1)
 for da in (2.65,-2.65): d.line([x2,y2,x2+24*math.cos(a+da),y2+24*math.sin(a+da)],fill=(37,78,160),width=6)
def card(x,y,w,h,title,lines,fill,ts=34,ls=28):
 box(x,y,w,h,fill); txt(x+w/2,y+24,title,ts,True); yy=y+18+ts+14
 for line in lines: txt(x+w/2,yy,line,ls); yy+=ls+8
txt(W/2,34,'B안 — 윤곽선 그림 조건 생성',48,True,(15,23,42))
txt(W/2,100,'원래 B안과 지금 큐의 B 병렬 재실험을 나눠 표시 · 생성은 주변만 · ego 차는 따로 렌더링',30,False,(71,85,105))
# Original B top row
card(55,165,400,220,'① 원래 B안 입력',['어안 사진 4장 + 깊이 센서','위에서 본 지도(BEV)로 투영','윤곽선 그림 1~3채널로 렌더'],(254,243,199),33,27)
card(545,165,400,220,'② ControlNet',['미리 학습된 부품이','윤곽선 그림을 읽음','조건 인코더 없음'],(255,237,213),34,28)
card(1035,165,400,220,'③ SDXL 생성',['윤곽을 따라 뒤쪽 화면 생성','위에서 본 그림을','뒤 시점으로 변환해야 함'],(255,228,230),34,28)
card(1525,165,340,220,'원래 결과',['대표15 0.4283','윤곽 추가 시 악화','정보가 너무 얇음'],(241,245,249),33,27)
arrow(455,275,545,275); arrow(945,275,1035,275); arrow(1435,275,1525,275)
# Current B parallel
txt(55,425,'지금 큐: B 병렬 재실험 (어댑터 전달 원칙 + raw+geometry)',36,True,(15,23,42),'la')
card(55,480,400,240,'raw branch',['원본 어안 RGB','DINOv2 토큰 + RGB CNN','전용 인코더'],(219,234,254),34,28)
card(55,750,400,240,'geometry branch',['출력 화면 정렬 깊이 투영','base RGB + 관측/구멍 마스크','xy·LayerNorm·centering'],(220,252,231),34,27)
card(545,560,400,320,'Spatial Adapter',['patch xy · camera ray','카메라 위치·yaw sin/cos','시간 · modality 임베딩','branch dropout 0.25','far-scene InfoNCE 0.5만','aux 복원 손실 없음'],(254,243,199),34,27)
card(1035,480,400,240,'생성기 층 주입',['층 주입 ON 팔','층 주입 OFF 팔','둘 다 실험','hidden 대비 RMS 기록'],(255,228,230),34,28)
card(1035,750,400,240,'SDXL 생성 (주변만)',['ego 영역은 생성 제외','주변 화면만 생성','768 먼저 · 실패 시 512 라벨'],(255,228,230),34,28)
card(1525,615,340,240,'최종 화면',['생성된 주변','+ ego Model3 따로 합성','GT | 결과 비교'],(219,234,254),34,28)
arrow(455,600,545,650); arrow(455,870,545,760); arrow(945,650,1035,600); arrow(1235,720,1235,750); arrow(1435,870,1525,760)
# bottom controls
box(55,1030,875,255,(255,255,255)); txt(492,1052,'본학습 전 진단',34,True); txt(492,1110,'correct vs far-shuffle cosine · branch gradient',28); txt(492,1152,'attention entropy · 8장면 overfit probe',28); txt(492,1194,'geometry 토큰 구분이 살아 있는지 먼저 확인',28)
box(990,1030,875,255,(255,255,255)); txt(1427,1052,'대조군 · 판정',34,True); txt(1427,1110,'raw / geometry / all remove · far-shuffle',28); txt(1427,1152,'층 주입 on/off를 같은 조건에서 비교',28); txt(1427,1194,'fusion > remove 이고 fusion > far-shuffle 일 때만 입력 사용 증거',27)
img.save('/home/hatch/workspace/projects/reality-view-carla/results/2027-01-01_b_design_diagram/b_design_diagram.png')
print('saved',img.size)
