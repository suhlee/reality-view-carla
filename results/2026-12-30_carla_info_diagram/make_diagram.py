from PIL import Image, ImageDraw, ImageFont
import os
W,H=1800,3150
img=Image.new('RGB',(W,H),(248,250,252)); d=ImageDraw.Draw(img)
FB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
FR='/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc'
# Noto Sans regular may not list; use bold for all with sizes
def F(s): return ImageFont.truetype(FB,s)
def rr(box,fill,outline=(203,213,225),r=24,w=2): d.rounded_rectangle(box,radius=r,fill=fill,outline=outline,width=w)
def text(x,y,s,size=30,color=(15,23,42),anchor='la'):
    d.text((x,y),s,font=F(size),fill=color,anchor=anchor)
text(W//2,55,'CARLA에서 받을 수 있는 정보 전체',58,anchor='ma')
text(W//2,135,'센서로 받는 정보 + 시뮬레이터가 직접 알려주는 정답 정보',32,(71,85,105),anchor='ma')
# current box
rr((70,200,1730,330),(220,252,231),(34,197,94),24,3)
text(105,225,'현재 우리 조건',36,(22,101,52))
text(105,275,'본선: 어안 카메라 4개 RGB + 깊이센서만 사용',32)
text(950,275,'시맨틱·인스턴스·지도 정답: 진단용만',32,(180,83,9))
sections=[
('1  카메라 센서','사진처럼 픽셀 단위로 받음',(219,234,254),[
 ('RGB','일반 사진 색상'),('어안 / 광각','넓은 시야 사진'),('깊이 Depth','픽셀마다 거리'),
 ('시맨틱','도로·차·사람 등 종류'),('인스턴스','종류 + 물체별 번호'),('노멀 Normals','표면이 향한 방향'),
 ('옵티컬 플로우','픽셀 움직임 방향·크기'),('DVS','밝기 변화 이벤트'),('렌즈 레이tracing','렌즈 왜곡·거리·물체번호')]),
('2  거리 센서','점 구름으로 받음',(204,251,241),[
 ('LiDAR','3D 점 + 반사 강도'),('시맨틱 LiDAR','점 + 종류 + 물체번호'),('HSS LiDAR','고체형 라이다 점'),
 ('레이더','거리·각도·상대속도')]),
('3  위치 · 움직임','차와 센서가 어디서 어떻게 움직이는지',(254,249,195),[
 ('GNSS','위도·경도·고도'),('IMU','가속도·자이로·나침반'),('Transform','월드 위치·회전'),
 ('속도 / 가속도','선속도·각속도·가속도'),('센서 메타','프레임·시각·센서 위치')]),
('4  이벤트 감지기','특정 일이 생길 때 알려줌',(255,237,213),[
 ('충돌','무엇과 부딪혔는지·충격'),('차선 침범','넘은 차선 표시 종류'),('장애물','앞 물체·거리'),
 ('RSS / V2X','안전 판정·차량 간 메시지*')]),
('5  차량 · 물체 상태','시뮬레이터 내부 정답',(237,233,254),[
 ('모든 Actor 목록','차·보행자·신호등 등'),('위치·회전·속도','각 물체의 정확한 상태'),('바운딩 박스','물체 크기·상자 위치'),
 ('차량 제어','스로틀·브레이크·조향·기어'),('물리값','질량·바퀴·토크 등'),('신호등 상태','빨강·노랑·초록·남은 시간')]),
('6  지도 · 도로 정보','OpenDRIVE 도로 정답',(224,242,254),[
 ('웨이포인트','도로 위 기준점·진행 방향'),('차선 정보','차선 번호·종류·너비'),('차선 표시','실선·점선·색상'),
 ('교차로','교차로 여부·연결 도로'),('토폴로지','도로 연결 구조'),('스폰 지점','차 놓을 수 있는 위치')]),
('7  월드 · 환경','장면 전체 설정',(220,252,231),[
 ('날씨','구름·비·안개·젖은 노면'),('태양','고도·방위·시간대'),('바람','세기·방향'),
 ('맵 이름','Town 등 현재 맵'),('시뮬레이션 시간','프레임 번호·시각'),('블루프린트','만들 수 있는 차·센서 목록')]),
]
y=375
for title,sub,color,items in sections:
    rows=(len(items)+2)//3
    h=95+rows*105
    rr((70,y,1730,y+h),(255,255,255))
    rr((70,y,1730,y+78),color,outline=color,r=24)
    d.rectangle((70,y+50,1730,y+78),fill=color)
    text(105,y+18,title,36)
    text(760,y+24,sub,27,(71,85,105))
    for i,(a,b) in enumerate(items):
        col=i%3; row=i//3
        x=105+col*545; yy=y+100+row*105
        rr((x,yy,x+510,yy+88),(248,250,252),r=16)
        text(x+20,yy+10,a,29)
        text(x+20,yy+48,b,24,(71,85,105))
    y+=h+28
# bottom interpretation
rr((70,y,1730,y+215),(255,247,237),(251,146,60),24,3)
text(105,y+22,'Reality View에 중요한 구분',38,(154,52,18))
text(105,y+82,'위치 신호로 쓸 수 있는 것: 시맨틱(종류) · 인스턴스(물체번호) · 노멀(표면방향) · 지도 웨이포인트',29)
text(105,y+128,'이걸 쓰면 차선·횡단보도·옆차 위치를 정확히 맞출 수 있지만, 실제 차에는 없는 정답이라 진단용 상한 확인에 적합',29)
text(105,y+174,'* RSS/V2X 등 일부는 CARLA 버전에 따라 있음',25,(100,116,139))
out=os.path.join(os.path.dirname(__file__),'carla_info_diagram.png')
img.save(out)
print(out,img.size)
