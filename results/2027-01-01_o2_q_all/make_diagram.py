from PIL import Image, ImageDraw, ImageFont
W,H=1800,2480
im=Image.new('RGB',(W,H),(248,250,252)); d=ImageDraw.Draw(im)
F='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'; B='/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc'
def font(s,b=False): return ImageFont.truetype(B if b else F,s)
def box(x,y,w,h,title,body,fill,outline=(71,85,105)):
    d.rounded_rectangle((x,y,x+w,y+h),18,fill=fill,outline=outline,width=3)
    d.text((x+18,y+12),title,font=font(29,True),fill=(15,23,42))
    yy=y+58
    for line in body.split('\n'):
        d.text((x+18,yy),line,font=font(23),fill=(30,41,59)); yy+=31
def arrow(x1,y1,x2,y2):
    d.line((x1,y1,x2,y2),fill=(71,85,105),width=5)
    d.polygon([(x2,y2),(x2-14,y2-8),(x2-14,y2+8)],fill=(71,85,105))
d.text((55,35),'O2안 설계와 Q1~Q15 전체',font=font(48,True),fill=(15,23,42))
d.text((55,95),'O2 = O 기하 화면을 마지막 2D 단계에서 생성으로 보정 · Q는 O2 안의 세부 실험 번호',font=font(27),fill=(71,85,105))
# flow
box(45,145,310,170,'입력','어안 RGB 4대\n깊이 센서\n후방 8m·높이 5m',(219,234,254))
box(405,145,310,170,'O 기하 화면','메시 + 픽셀 텍스처\n관측 영역 렌더\n구멍·흐림 남음',(220,252,231))
box(765,145,310,170,'수리 범위','구멍 + 경계 마스크\n관측은 가능한 한 고정\n미관측만 보정 지향',(254,243,199))
box(1125,145,310,170,'생성 보정','FLUX 또는 잔차 UNet\n마지막 2D 픽셀 단계\n조건별 입력 실험',(243,232,255))
box(1485,145,270,170,'최종 합성','feather 합성\nego Model3 따로\n최종 화면',(255,228,230))
for x in [355,715,1075,1435]: arrow(x,230,x+45,230)
# Q table
d.text((55,355),'Q1~Q15 한눈에 보기',font=font(38,True),fill=(15,23,42))
rows=[
('Q1','주파수 분리','큰 구조는 O, 미세 질감만 생성본','0.6789 게이트 미달'),
('Q2','낮은 생성 강도','강도 0.05~0.25 + 합성 비율','0.6780 게이트 미달'),
('Q3','마스크 재설계','구멍 코어·거리·불확실성 알파','0.6781 게이트 미달'),
('Q4','조건 그림 겹치기','윤곽선·거리 음영을 입력에 표시','0.6802, 선 색 오염'),
('Q5','학습 보정 UNet','조건 채널 8개 vs 마스크 대조','0.6803, 조건 기여 +0.0006'),
('Q6','보조 지표','지각 거리 병기, SSIM 게이트 유지','순위 변화 없음'),
('Q7','UV 텍스처 수리','메시 UV 공간에서 구멍 메우기','구멍에 UV 없어 대리만 0.6748'),
('Q8','시간·다중 시점','이전 프레임 잠재 혼합','혼합 시 하락'),
('Q9','프롬프트','문장 지시 4종 비교','0.6786, 사실상 무효'),
('Q10','시드 앙상블','여러 생성본 평균·중앙값','중앙값8 0.6827, 게이트 미달'),
('Q11','SD3 비교','FLUX 대신 SD3 같은 조건','라이선스 401 차단'),
('Q12','차선 제약 손실','학습 때 윤곽 차이 벌점','0.6797, 개선 없음'),
('Q13','깊이1920·렌더1280','해상도 올려 Q5/Q12 재실행','중단 지시로 취소'),
('Q14','카메라 시맨틱 진단','관측 시맨틱 채널 추가 ★진단','semlane 0.6864 최고, 게이트 미달'),
('Q15','전용 인코더 융합','시맨틱 전용 인코더→FiLM ★진단','stage a 실행 중'),
]
y=415
for i,(q,t,b,r) in enumerate(rows):
    fill=(255,255,255) if i%2==0 else (241,245,249)
    if q=='Q15': fill=(254,243,199)
    d.rounded_rectangle((45,y,1755,y+72),12,fill=fill,outline=(203,213,225),width=2)
    d.text((65,y+17),q,font=font(28,True),fill=(37,99,235))
    d.text((160,y+17),t,font=font(27,True),fill=(15,23,42))
    d.text((520,y+17),b,font=font(24),fill=(51,65,85))
    d.text((1220,y+17),r,font=font(24),fill=(153,27,27) if '미달' in r or '차단' in r else (30,41,59))
    y+=80
# Q15 detail
y+=25
d.text((55,y),'Q15 상세 — 지금 서브2에서 도는 실험',font=font(38,True),fill=(15,23,42)); y+=60
box(45,y,520,300,'이미지·기하 가지','O 화면 RGB\n수리 마스크·구멍\nlod·윤곽·경계 거리\n총 8채널 → 잔차 UNet e1~e4',(219,234,254))
box(640,y,520,300,'시맨틱 전용 가지 ★','관측 시맨틱 7그룹\n+ 차선 거리 = 8채널\n전용 다중 스케일 인코더\n원시 채널로 붙이지 않음',(254,243,199))
box(1235,y,520,300,'FiLM 융합','시맨틱 특징을 투영\nUNet e1~e4 각 층의\n배율·이동을 조절\nzero-init으로 시작',(243,232,255))
arrow(565,y+150,635,y+150); arrow(1160,y+150,1230,y+150)
y+=335
box(45,y,835,255,'비교 팔','channel: Q14처럼 채널로 붙임\nfusion: 전용 인코더 FiLM\nfusion_remove / fusion_shuffle: 제거·섞기\nfusion_centered / fusion_off: centering·주입 OFF',(255,255,255))
box(920,y,835,255,'단계와 판정','a 카메라 시맨틱 → b 지도/웨이포인트\n→ c 인스턴스 → d 액터 박스\n현재 a만 실행, b~d 캐시 없어 대기\nfusion > remove·shuffle일 때만 입력 사용 증거',(255,228,230))
y+=285
d.rounded_rectangle((45,y,1755,y+105),16,fill=(15,23,42))
d.text((70,y+18),'주의: Q14·Q15 시맨틱은 CARLA 진단 정답이라 실차 본선 입력이 아닙니다. “종류를 완벽히 알면 어디까지 좋아지나” 보는 진단 상한입니다.',font=font(25,True),fill=(255,255,255))
d.text((70,y+58),'게이트: 대표15 ΔSSIM ≥ +0.01 · 엣지 유지 ≥80% · 표시50 하락 없음',font=font(24),fill=(226,232,240))
im.save('/home/hatch/workspace/projects/reality-view-carla/results/2027-01-01_o2_q_all/o2_q_all_diagram.png')
print('saved')
