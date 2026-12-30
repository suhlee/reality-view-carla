from PIL import Image, ImageDraw, ImageFont
W,H=1600,2900
img=Image.new('RGB',(W,H),(18,22,32)); d=ImageDraw.Draw(img)
F=lambda s,b=False: ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc' if b else '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',s)
def box(x,y,w,h,c=(32,40,58),o=(90,110,150)):
 d.rounded_rectangle([x,y,x+w,y+h],18,fill=c,outline=o,width=3)
def txt(x,y,s,size=34,c=(235,240,250),b=False):
 d.text((x,y),s,font=F(size,b),fill=c)
def wrap(x,y,s,size=32,lh=44,c=(220,228,242),maxc=42):
 lines=[]
 for p in s.split('\n'):
  while len(p)>maxc: lines.append(p[:maxc]); p=p[maxc:]
  lines.append(p)
 for i,l in enumerate(lines): txt(x,y+i*lh,l,size,c)
 return y+len(lines)*lh

txt(60,50,'메인 E안(B+C) 깊이1920 재검증 — 자세히',52,b=True)
txt(60,125,'2026-12-30 02:11~04:36 KST · 메인 서버 · 생성(기하 아님) · 시점 고정 · 실시간 아님',30,(170,190,220))
y=190
box(60,y,1480,300,(52,36,36),(200,100,100))
txt(90,y+25,'결론: B안 단독을 못 넘음 — 게이트 실패',42,(255,180,180),True)
wrap(90,y+95,'대표15 SSIM(정답과 닮은 정도, 높을수록 좋음)\nB안 대조 0.4662 → E안 0.4659 (Δ -0.0003)\n게이트는 +0.01 이상 필요. 표시50도 0.4065 동률.\n엣지·표시50은 통과했지만 핵심 개선이 없음.',34,48)
y+=340
box(60,y,1480,430)
txt(90,y+25,'E안이 뭐냐',42,b=True)
wrap(90,y+95,'B안 = 깊이로 만든 도로 윤곽선 그림을 생성 모델에 조건으로 줌\nC안 = DINO 특징 등 숫자 지도 67채널을 학습 인코더로 줌\nE안 = B+C 둘 다 동시에 주는 결합\n입력: 어안4 RGB + 깊이센서 깊이만 (시맨틱 정답 없음)\n자차 Model3, 후방 8m·상방 5m, 생성 512×288',33,47)
y+=470
box(60,y,1480,430)
txt(90,y+25,'왜 다시 했나 · 뭘 바꿨나',42,b=True)
wrap(90,y+95,'Lee 제안 02:07: 깊이까지 주는 조건으로 재검증\n옛 깊이 E안(12-25)은 0.428로 B와 동률이라,\n이번엔 최신 조건으로 결합:\n· B: 깊이1920 윤곽선 + LoRA 새로 학습 2,424스텝\n· C: 카메라1920·깊이1920 최신 67채널, 인코더만 학습\n학습 303쌍. 세부 설계는 실행자 선택(Lee 항목 승인 아님)',33,47)
y+=470
box(60,y,1480,520)
txt(90,y+25,'팔별 결과 (대표15 SSIM)',42,b=True)
rows=[('B 대조 enc0',0.4662),('E enc0.3 (주 판정)',0.4659),('E enc0.6 강하게',0.4663),('E guidance3',0.4846),('E 생성768',0.4405),('최신 C 단독',0.4995),('게이트 목표(B+0.01)',0.4762)]
yy=y+100
for name,v in rows:
 txt(90,yy,name,31); d.rectangle([560,yy+5,560+int(v*1500),yy+35],fill=(90,170,255) if 'E ' in name else (150,160,180))
 txt(560+int(v*1500)+15,yy,f'{v:.4f}',31); yy+=58
y+=560
box(60,y,1480,430)
txt(90,y+25,'사진·영상에서 본 것',42,b=True)
wrap(90,y+95,'B와 E는 육안 구분 거의 안 됨\n둘 다 넓고 곧은 평균 도로, 없는 가드레일 생성\n옆차·교차로·횡단보도·비 반사 지움\n배경 움직임 GT 대비 146.6%로 과다 = 프레임마다 흔들림\n속도 약 15.4초/장 — 실시간과 거리 멈',33,47)
y+=470
box(60,y,1480,430,(36,52,44),(100,190,140))
txt(90,y+25,'의견 · 다음',42,(180,255,210),True)
wrap(90,y+95,'병목은 정보량이 아니라 조건 전달·소비\nC 강화 1~17번과 같은 패턴 반복\n같은 결합 더 학습은 비권장\n다시 하려면 구조 변경 필요(Lee 결정)\n세 번 모두 B 동률 이하 — 종료 판단 재료',33,47)
img.save('/home/hatch/workspace/projects/reality-view-carla/results/2026-12-30_main_e_depth1920_reverify/e_result_diagram.png')
print('ok')
