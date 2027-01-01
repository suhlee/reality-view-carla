from PIL import Image, ImageDraw, ImageFont
W,H=2400,1600
img=Image.new('RGB',(W,H),(248,250,252)); d=ImageDraw.Draw(img)
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def F(s): return ImageFont.truetype(font,s)
def box(x,y,w,h,title,lines,fill):
    d.rounded_rectangle([x,y,x+w,y+h],24,fill=fill,outline=(51,65,85),width=3)
    d.text((x+28,y+22),title,font=F(42),fill=(15,23,42))
    yy=y+92
    for ln in lines:
        d.text((x+28,yy),ln,font=F(31),fill=(30,41,59)); yy+=44
def arrow(x1,y1,x2,y2):
    d.line([x1,y1,x2,y2],fill=(71,85,105),width=6)
    d.polygon([(x2,y2),(x2-24,y2-14),(x2-24,y2+14)],fill=(71,85,105))
d.text((70,45),'O2 FLUX 병렬 설계 — raw + geometry 두 branch',font=F(58),fill=(15,23,42))
d.text((70,120),'O 기하 화면을 FLUX가 마지막 2D 픽셀 단계에서 보정 · ego Model3 따로 합성',font=F(34),fill=(71,85,105))
box(70,230,620,360,'raw branch',['원본 어안 4 RGB','DINOv2 토큰 + RGB CNN','448 토큰','patch xy · camera ray','카메라 위치/자세 yaw sin/cos','시간 · modality 임베딩'],(219,234,254))
box(70,660,620,360,'geometry branch',['어안 깊이 CNN','출력 화면 정렬 기하 투영','base RGB + 관측/구멍 마스크','736 토큰','patch xy · camera ray','시간 · modality 임베딩'],(220,252,231))
box(860,430,620,420,'Spatial Adapter',['두 branch 병렬 융합','temporal/diagnostic 제거','branch dropout 0.25','far-shuffle 대조','hidden 대비 주입 RMS 비율 기록','cap 0.15'],(254,249,195))
box(1650,230,680,360,'FLUX 생성기',['FLUX.1 schnell frozen','double 초기/중간/후기 주입','single 초기/중간/후기 주입','repair mask hole dilate9','strength 0.3 · steps 4'],(255,228,230))
box(1650,660,680,360,'출력 / 판정',['feather48_a30 합성','Model3 ego 따로 그림','대표15 / 표시50','fusion > remove 이고','fusion > far-shuffle 일 때만','입력 사용 증거'],(237,233,254))
arrow(690,410,860,560); arrow(690,840,860,720); arrow(1480,560,1650,410); arrow(1990,590,1990,660)
box(70,1110,2260,360,'본학습 전 진단 / 운영',['correct vs far-shuffle cosine · branch gradient · attention entropy · 8장면 overfit probe','VRAM free 30% 이상일 때 시작 · free<6GiB guard는 우리 작업만 대기 · 다른 사용자 무간섭','감독/렌더 768x432 캐시 연속성 (native 1920 아님) · 게이트 대표15 input+0.01, 엣지 유지 80%, 표시50 하락 없음'],(241,245,249))
img.save('o2_design_diagram.png')
print('saved')
