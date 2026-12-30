from PIL import Image, ImageDraw, ImageFont
W,H=1600,2700
img=Image.new("RGB",(W,H),(18,20,26)); d=ImageDraw.Draw(img)
F="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
def font(s): return ImageFont.truetype(F,s,index=2)
title,big,mid,small=font(46),font(31),font(26),font(23)
GREEN,PURPLE,BLUE,ORANGE,RED,GRAY=(90,210,140),(190,140,255),(110,180,255),(255,180,90),(255,120,120),(170,180,200)
def box(x,y,w,h,head,lines,color):
 d.rounded_rectangle([x,y,x+w,y+h],16,fill=(30,34,44),outline=color,width=3)
 d.text((x+22,y+16),head,font=big,fill=color)
 for i,ln in enumerate(lines): d.text((x+22,y+66+i*36),ln,font=small,fill=(228,231,238))
def arrow(x1,y1,x2,y2):
 d.line([x1,y1,x2,y2],fill=(205,210,225),width=4); d.polygon([(x2,y2),(x2-16,y2-9),(x2-16,y2+9)],fill=(205,210,225))
d.text((50,38),"T안 전체 설계 — 3D 공간 생성 (기하+생성)",font=title,fill=(242,242,246))
d.text((50,102),"화면 픽셀이 아니라 3D 자체를 완성 → 시점 자유 · 자글거림 구조 해결",font=mid,fill=GRAY)
d.text((50,142),"등록 2026-12-30 02:41 KST Lee 승인 · 09:38 KST 최신화 · 깊이센서 모드 · 시맨틱 GT 금지",font=small,fill=(145,153,170))

box(50,200,330,210,"입력 (측정)",["어안 4대 RGB 1920","깊이 센서 (깊이만)","자차 자세·Model3","뒤 8m·위 5m 판정"],GREEN); arrow(385,305,445,305)
box(450,200,390,210,"월드 정렬 아틀라스",["자차 ±15m 지면 격자","768×768 · 셀 3.91cm","관측 색·높이·마스크","과거 8장 누적 20.7%"],BLUE); arrow(845,305,905,305)
box(910,200,390,210,"3D 생성 (미관측만)",["빈 셀만 생성으로 채움","관측은 신뢰도 가중","자차 자리 마스킹","비지면은 관측 그대로"],PURPLE); arrow(1305,305,1360,305)
box(1365,200,185,210,"완성 3D",["월드 좌표","고정","증분 갱신","렌더 분리"],ORANGE)

d.text((50,465),"결정론적 렌더러 — 같은 완성 3D를 임의 시점으로 렌더",font=big,fill=(242,242,246))
for i,(t,s) in enumerate([("후방 8m · 상방 5m","기본 화면 · 대표15 판정"),("옆 시점","질감이 자리에 붙어 있음"),("높은 시점 · 궤적","시점 자유 육안 검증")]):
 x=50+i*510; box(x,525,470,125,t,[s],GREEN); d.line([1455,415,1455,455,x+235,455,x+235,520],fill=(120,128,145),width=3)

box(50,700,720,205,"기존 화면 생성 (O2/G2 FLUX · F안)",["완성 화면 2D 픽셀 보정 → 그 시점 전용","시점 이동 묶임 · 재생성 → 자글거림","O2 앙상블 0.6816 (+0.0070, 게이트 미달)"],RED)
box(830,700,720,205,"T안 (3D 생성)",["아틀라스·가우시안 생성 → 월드 고정","시점 자유 · 생성 증분, 렌더 실시간 목표","옆차·나무는 관측 메시/가우시안 그대로"],PURPLE)

d.text((50,960),"두 갈래",font=big,fill=(242,242,246))
box(50,1020,720,230,"T-O 지면 아틀라스 (먼저, 진행 중)",["O안 메시가 완성 아틀라스를 텍스처로 샘플링","지면 구멍만 교체 · 관측 픽셀 유지","단계 0~3 완료 · 작은 확산 모델 학습 중","오라클/FLUX 30초·시점변경 영상 제작 중"],BLUE)
box(830,1020,720,230,"T-G 구멍 가우시안 (뒤, 미실행)",["G안 헤드에 미관측 셀 가우시안 생성 헤드 추가","위치·색·투명도·크기 예측 · 월드 고정","T-O 완성 아틀라스를 조건으로 재사용 가능","4단계에서 착수 판단"],ORANGE)

d.text((50,1310),"단계별 계획과 실측 결과 (대표15 SSIM, 높을수록 좋음)",font=big,fill=(242,242,246))
rows=[
("0단계 데이터 감사","완료","대표15·표시50 전 프레임 완비, 새 수집 불필요",GREEN),
("1단계 오라클 상한","통과","정답 제공 0.7237 (+0.0491) · 고전 채움 전부 패배",GREEN),
("2단계 FLUX 제로샷","미달","최고 0.6613 (-0.0250) · 비 -0.046, 맑음 -0.0038",RED),
("3단계 학습 UNet","미달","최고 0.6803 (-0.0060) · 평균화가 병목, 비 폴백 필수",RED),
("3단계 후반 확산 학습","진행 중","Lee 승인 · 서브1 학습 중, 회귀 평균화 회피 목적",BLUE),
("4단계 T-G 가우시안","미실행","G안 기반 구멍 가우시안 생성 헤드",GRAY),
("5단계 최종 검증","미실행","렌더 ms·생성 ms 분리, 시점 궤적 영상",GRAY),
]
y=1375
for name,status,desc,color in rows:
 d.rounded_rectangle([50,y,1550,y+92],14,fill=(30,34,44),outline=color,width=3)
 d.text((75,y+14),name,font=mid,fill=(242,242,246)); d.text((520,y+14),status,font=mid,fill=color); d.text((75,y+52),desc,font=small,fill=(215,220,230)); y+=112

box(50,2180,720,230,"판정 게이트",["대표15 ΔSSIM ≥ +0.01","엣지 유지 ≥ 80% · 표시50 하락 없음","시점 이동 시 질감 월드 고정","자글거림 O2보다 감소 · 사진 육안 확인"],GREEN)
box(830,2180,720,230,"핵심 발견 · 병목",["관측 셀 5.3% · 누적 20.7%라 채울 몫이 큼","비 깊이 오염 → 관측 무조건 고정 위험","생성 위치 정확도가 병목 (O2와 같은 진단)","구조는 작동, 채움 품질이 문제"],RED)

d.text((50,2470),"의견: 구조 유지, 작은 확산 모델 결과로 평균화 병목 해소 여부를 판정. 정답 아틀라스 품질·데이터 확대가 보완재.",font=mid,fill=(242,242,246))
d.text((50,2520),"라이선스: FLUX.1 schnell Apache-2.0 · gsplat Apache-2.0만 본선. Q7 UV 인페인팅은 T안 2단계 흡수 권고.",font=small,fill=GRAY)
d.text((50,2570),"기준선 주의: 1단계 O 최종본 0.6746, 2·3단계 base_harmonic 0.6863 (데이터 달라 절대값 직접 비교 금지)",font=small,fill=(145,153,170))
img.save("/home/hatch/workspace/projects/reality-view-carla/results/2026-12-30_t_3d_space_generation/t_full_design_diagram.png")
print("ok")
