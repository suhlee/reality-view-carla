from PIL import Image, ImageDraw, ImageFont
import os
W,H=1600,2600
img=Image.new('RGB',(W,H),(248,250,252)); d=ImageDraw.Draw(img)
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
bold='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
def F(s,b=False): return ImageFont.truetype(bold if b else font,s)
def text(x,y,s,size=34,color=(15,23,42),b=False):
    d.text((x,y),s,font=F(size,b),fill=color)
def wrap(s,maxw,size):
    lines=[]; cur=''
    for word in s.split():
        t=(cur+' '+word).strip()
        if d.textlength(t,font=F(size))<=maxw: cur=t
        else: lines.append(cur);cur=word
    if cur:lines.append(cur)
    return lines
def para(x,y,s,maxw=1450,size=31,lh=42,color=(51,65,85)):
    for line in wrap(s,maxw,size):
        text(x,y,line,size,color);y+=lh
    return y
def box(x,y,w,h,fill,outline=(203,213,225),r=24):
    d.rounded_rectangle([x,y,x+w,y+h],r,fill=fill,outline=outline,width=2)

text(70,45,'서브1에서 한 일 — T안 3D 공간 생성',52,b=True)
text(70,115,'2026-12-30 · 어안 4개 RGB 1920×1080 + 깊이 1920×1080 · Model3 · 뒤 8m, 위 5m',29,(71,85,105))
box(70,170,1460,165,(255,251,235),(245,158,11))
text(105,195,'한 줄 결론',34,(146,64,14),True)
para(105,240,'전부 게이트 미달·미채택. 병목은 해상도나 합성이 아니라, 안 보이는 곳의 차선·횡단보도 위치를 맞히는 정보다.',1390,31,42,(69,26,3))

# baseline
y=370
text(70,y,'기준선과 상한',40,b=True); y+=65
items=[('조화 채움 기준선','0.6863','주변 색을 번지게 채움'),('채택선','0.6963','기준선 +0.01'),('정답 지도 상한','0.7237','진단 전용, 실차 입력 아님')]
x=70
for title,val,desc in items:
    box(x,y,466,165,(255,255,255));text(x+28,y+20,title,29,(71,85,105),True);text(x+28,y+58,val,48,b=True);text(x+28,y+122,desc,25,(100,116,139));x+=497
y+=200

sections=[
('1  2단계 보강 — FLUX 생성 조건을 전부 바꿔봄','최고 0.6813 (-0.0050)',
 '프롬프트 0.6803 · 강도 0.6802 · 시드8 0.6806 · 생성1024 0.6805 · 조건 강화 0.6802 · LoRA 0.6805. 선명해져도 차선이 틀린 위치라 기준선 아래.'),
('2  3단계 보강 — 학습형 채움 방식 교체','최고 0.6805 (-0.0058)',
 '가리기 학습 0.6799 · 잔차 확산 0.6782 · 정답 품질 0.6793 · 데이터 확대 0.6805. 평균화 흐림과 위치 오류가 남음.'),
('3  T-G 4단계 — 구멍에 새 가우시안 점 생성','0.6751 (+0.0004)',
 'G 기본값 0.6747과 거의 같음. 채울 수 있는 지면 구멍이 작고 커버리지 증가도 +0.0016뿐.'),
('4  중앙값 누적 재학습','0.6804 (-0.0059)',
 '움직이는 물체·그림자 번짐은 줄이는 방향이지만, 없는 차선 위치를 새로 만들지는 못함.'),
('5  SD3 비교','실행 불가',
 '공식 가중치가 라이선스·인증 게이트 401로 차단. 우회하지 않아 성능 판정 없음.'),
('6  위치 신호 진단','관측 신호 0.6801 (-0.0062)',
 '거리·기울기 신호는 경계가 근처라는 힌트뿐. 정답 경계를 준 진단 상한은 오차 60% 감소라 위치 정보 가치는 확인.'),
('7  렌더·지도 해상도','1920·1536도 미채택',
 '렌더만 키우면 흐림·얼룩이 더 드러남. 지도1536은 지도768과 동점. 병목은 해상도가 아님.'),
]
text(70,y,'오늘 실제로 한 실험',40,b=True);y+=62
for title,score,desc in sections:
    box(70,y,1460,150,(255,255,255))
    text(105,y+20,title,32,b=True)
    # score right
    tw=d.textlength(score,font=F(30,True));text(1495-tw,y+20,score,30,(185,28,28),True)
    para(105,y+68,desc,1390,28,38)
    y+=168

# current / next
box(70,y,1460,190,(239,246,255),(59,130,246))
text(105,y+22,'지금 진행 중',34,(30,64,175),True)
para(105,y+70,'시맨틱(물체 종류 표시) + 웨이포인트(도로 중심선)를 지도 채움 조건에 넣는 진단. 실차 입력 채택이 아니라 위치 정보가 있으면 얼마나 좋아지는지 확인하는 상한 실험.',1390,30,42,(30,41,59))
y+=220
box(70,y,1460,220,(240,253,244),(34,197,94))
text(105,y+22,'다음 큐',34,(22,101,52),True)
para(105,y+70,'동적 마스킹 재수집 → 데이터 대폭 확대 → 조건 드롭아웃 → 근거리 제한 합성 → 차선 제약 손실 → 시맨틱 진단. SD3는 라이선스 동의 후에만 재시도.',1390,30,42,(20,83,45))
y+=250
text(70,y,'판정 기준: 대표15 +0.01 이상, 경계 유지 80% 이상, 표시50 하락 없음, 사진 확인',27,(100,116,139))
out=os.path.expanduser('~/workspace/projects/reality-view-carla/results/2026-12-30_t_3d_space_generation/sub1_t_work_diagram.png')
img.save(out)
print(out,img.size)
