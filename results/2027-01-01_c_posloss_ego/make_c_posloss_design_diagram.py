from PIL import Image, ImageDraw, ImageFont
W,H=1900,1180
img=Image.new('RGB',(W,H),(248,250,252)); d=ImageDraw.Draw(img)
F='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
FB='/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc'
def font(s,b=False): return ImageFont.truetype(FB if b else F,s)
def box(x,y,w,h,title,lines,fill,edge=(51,65,85)):
    d.rounded_rectangle([x,y,x+w,y+h],18,fill=fill,outline=edge,width=3)
    d.text((x+w/2,y+28),title,font=font(30,True),fill=(15,23,42),anchor='ma')
    yy=y+82
    for ln in lines:
        d.text((x+w/2,yy),ln,font=font(24),fill=(30,41,59),anchor='ma'); yy+=38
def arrow(x1,y1,x2,y2,color=(71,85,105)):
    d.line([x1,y1,x2,y2],fill=color,width=5)
    d.polygon([(x2,y2),(x2-16,y2-9),(x2-16,y2+9)],fill=color)
d.text((W/2,35),'마지막 C 위치손실 실험 설계',font=font(46,True),fill=(15,23,42),anchor='ma')
d.text((W/2,95),'메인 · 생성 768 · ego 따로 합성 · 주변만 생성 · raw+geometry 두 branch',font=font(27),fill=(71,85,105),anchor='ma')
# inputs
box(50,190,330,230,'입력',['어안 RGB 4대','깊이 센서','카메라 자세·ray'],(224,242,254))
box(50,470,330,230,'위치 정보',['patch xy','camera ray·offset','yaw/ego pose sin·cos'],(254,249,195))
box(50,750,330,230,'학습 가중치',['위치손실 1+18·차선+9·윤곽','sem 없으면 윤곽만','ego 안쪽 가중치 0'],(254,226,226))
# branches
box(470,190,390,230,'raw branch',['원본 어안 RGB','DINOv2 토큰 + RGB CNN','전용 인코더'],(220,252,231))
box(470,470,390,230,'geometry branch',['출력 화면 정렬','깊이 투영 latent + 마스크','관측/구멍 구분'],(237,233,254))
box(470,750,390,230,'제외한 branch',['temporal 제거','진단 semantic 제거','이전 화면 없음'],(241,245,249))
arrow(380,290,465,290); arrow(380,360,465,560); arrow(380,580,465,350); arrow(380,620,465,580)
# adapter
box(950,300,360,330,'Spatial Adapter',['raw + geometry 융합','위치·ray·자세 embedding','branch dropout 0.25','far-shuffle 대조','구멍 gate residual'],(255,237,213))
arrow(860,305,945,420); arrow(860,585,945,520)
# generator
box(1400,190,450,300,'생성기 SDXL UNet',['주변 환경만 생성','ego 차는 생성하지 않음','2,424 steps · 생성 768','메인 8GB 한계 표기, 1920 아님'],(254,226,226))
arrow(1310,465,1395,380)
# composite
box(950,730,360,250,'관측 고정 합성',['관측 영역 alpha 고정','구멍·경계 위주 생성','F cache 있는 곳 적용'],(220,252,231))
box(1400,620,450,250,'ego 따로 합성',['알려진 Model3 렌더링','생성 화면 위에 합성','최종 화면 완성'],(224,242,254))
arrow(1625,490,1625,615); arrow(1310,855,1395,770)
# result
box(1400,920,450,180,'결과',['대표15 0.5489 · 표시50 0.5797','edge 게이트 미달 · 입력 증거 없음'],(241,245,249))
arrow(1625,870,1625,915)
d.text((50,1030),'판정: fusion이 remove와 far-shuffle을 모두 이길 때만 입력 사용 증거. 이번 실험은 shuffle = fusion이라 증거 없음.',font=font(25,True),fill=(185,28,28))
img.save('/home/hatch/workspace/projects/reality-view-carla/results/2027-01-01_c_posloss_ego/c_posloss_design_diagram.png')
print('saved')
