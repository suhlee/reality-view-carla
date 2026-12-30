from PIL import Image, ImageDraw, ImageFont
W,H=1600,2400
img=Image.new('RGB',(W,H),(248,249,251)); d=ImageDraw.Draw(img)
F=lambda s,b=False: ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc' if b else '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',s)
d.rectangle([0,0,W,150],fill=(23,43,77))
d.text((50,30),'O2안 Q1–Q12 결과 (서브2, 2026-12-30)',font=F(44,True),fill='white')
d.text((50,92),'O 메시 화면 → FLUX 생성 보정 · 입력 0.6746 · 채택선 0.6846 (+0.01) · 최고 기존 시드4 평균 0.6816',font=F(26),fill=(200,215,240))
rows=[
('Q1','주파수 분리 합성','큰 구조는 입력, 미세 질감만 생성본','0.6789','+0.0043','미달','합성 방식만 바꿔 생성 내용 위치는 그대로'),
('Q2','약한 생성 강도','조금만 다시 그리기 (강도 0.05)','0.6780','+0.0034','미달','약하게 그리면 변화도 작음'),
('Q3','마스크(칠할 범위) 축소','구멍 중심만 보정','0.6781','+0.0035','미달','어디를 칠할지만 바뀌고 내용은 같음'),
('Q4','조건 그림 덧씌우기','윤곽·거리 선을 그림 위에 얹기','0.6802','+0.0056','미달','선 색이 화면에 새어 오염 (윤곽 팔 붕괴)'),
('Q5','학습 보정+조건 입력','조건을 학습 채널로 입력 (Q4 해법)','0.6803','+0.0057','미달','색 샘은 해결, 조건 기여 +0.0006뿐'),
('Q6','보조 지표 (LPIPS)','지각 유사도 측정만','—','—','진단','화면 개선 아님, Q5가 가장 가까움'),
('Q7','UV 텍스처 수리','3D 표면 무늬 공간에서 메우기','0.6748','+0.0002','미달','구멍엔 표면 좌표가 없어 못 메움'),
('Q8','시간축 잠재 섞기','앞뒤 프레임 생성 섞기','표시50 하락','—','미채택','섞을수록 흐려짐, 움직임도 악화'),
('Q9','프롬프트 변경','문장 지시로 환각 억제','—','—','OOM 실패','메모리 부족, 내일 재시도'),
('Q10','시드8 평균','여러 번 생성해 평균 (시드4는 +0.0026 확인)','—','—','OOM 실패','메모리 부족, 내일 재시도 (기대 최대)'),
('Q11','SD3 비교','다른 생성 모델로 교체','—','—','차단','공식 가중치 라이선스 동의 필요 (401)'),
('Q12','차선 제약 손실','차선 위치 틀리면 학습 벌점','—','—','결과 없음','시작 3초 만에 전체 중단 지시로 종료'),
]
y=180
for q,name,what,score,delta,verdict,why in rows:
    col=(198,40,40) if verdict in('미달','미채택') else (120,120,120) if verdict=='진단' else (230,126,34)
    d.rounded_rectangle([40,y,W-40,y+150],18,fill='white',outline=(215,220,228),width=2)
    d.rounded_rectangle([60,y+18,150,y+78],12,fill=col)
    d.text((105,y+48),q,font=F(32,True),fill='white',anchor='mm')
    d.text((170,y+16),name,font=F(32,True),fill=(20,30,50))
    d.text((170,y+58),what,font=F(25),fill=(90,100,115))
    d.text((170,y+100),'왜: '+why,font=F(25),fill=(60,70,90))
    d.text((W-70,y+20),score,font=F(36,True),fill=(20,30,50),anchor='ra')
    d.text((W-70,y+68),delta+' · '+verdict,font=F(26,True),fill=col,anchor='ra')
    y+=166
d.rounded_rectangle([40,y+6,W-40,y+170],18,fill=(255,243,224),outline=(230,170,80),width=2)
d.text((70,y+24),'결론: Q1–Q8 전부 채택선(+0.01) 미달. 병목은 합성·마스크·조건 전달이 아니라',font=F(29,True),fill=(90,55,0))
d.text((70,y+68),'안 보이는 곳에 무엇이 있어야 하는지(차선 위치) 모르는 것. 남은 기대는',font=F(29,True),fill=(90,55,0))
d.text((70,y+112),'Q12 차선 제약 → Q10 시드 평균 → Q9 프롬프트 순 (내일, 서브2).',font=F(29,True),fill=(90,55,0))
img.save('/home/hatch/workspace/projects/reality-view-carla/results/2026-12-30_o2_q_result_diagram/o2_q_result_diagram.png')
print('ok')
