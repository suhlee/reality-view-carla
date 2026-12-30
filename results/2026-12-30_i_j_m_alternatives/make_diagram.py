from PIL import Image, ImageDraw, ImageFont
W,H=1600,2500
img=Image.new('RGB',(W,H),(248,249,251)); d=ImageDraw.Draw(img)
F='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'; FB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
def font(s,b=False): return ImageFont.truetype(FB if b else F,s)
def box(x,y,w,h,fill,outline=(190,198,210),r=22,width=2): d.rounded_rectangle([x,y,x+w,y+h],r,fill=fill,outline=outline,width=width)
def text(x,y,s,size=30,b=False,color=(25,32,44),anchor='la'): d.multiline_text((x,y),s,font=font(size,b),fill=color,anchor=anchor,spacing=8)
def wrap(s,n):
    out=[]
    for p in s.split('\n'):
        while len(p)>n: out.append(p[:n]); p=p[n:]
        out.append(p)
    return '\n'.join(out)
def arrow(x1,y1,x2,y2,color=(90,105,130)):
    d.line([x1,y1,x2,y2],fill=color,width=5); d.polygon([(x2,y2),(x2-16,y2-9),(x2-16,y2+9)],fill=color)

text(70,45,'메인에서 더 해볼 미실행 대안 I · J · M',52,True)
text(70,118,'공통 조건: 어안 카메라 4대 + 깊이센서 · 뒤 8m/위 5m 화면 · 의미 정답 사용 안 함',29,color=(75,88,108))
box(70,170,1460,118,(255,243,214),(226,180,80))
text(100,190,'우선순위 정정:  M  >  I  >  J',38,True,(122,82,0))
text(100,240,'예측 품질 M 0.588 · I 0.520 · J 0.435 (2026-12-27 예측, 실측 아님). 효과 좋은 순서입니다.',27,color=(100,76,20))

cards=[
 dict(y=330,color=(37,99,235),light=(232,240,255),title='M안 GRACE — 어안 광선 어댑터',rank='1순위 · 예측 0.588 (0.560–0.612)',
 flow=['어안 4대\n+ 깊이센서','광선 방향장\n어댑터','장면·깊이\n표현','뒤 화면\n렌더'],
 what='무엇: 각 픽셀이 실제로 어느 방향을 보는지(광선 방향)를 모델 입력에 넣어, 어안 왜곡을 펴지 않고도 이해하게 하는 작은 연결 부품입니다.',
 good='장점: 어안 원본을 그대로 써서 가장자리 정보 손실이 적고, 깊이센서가 있어 예전 약점인 “깊이 추정에 의존”이 줄어듭니다.',
 bad='약점/미검증: GRACE 자체가 최종 화면을 만드는 완성품이 아니라, 뒤 화면 렌더러와 새로 연결·학습해야 합니다.',
 first='첫 실험: 광선 어댑터만 붙인 작은 탐침 → 대표15 +0.01·엣지 80% 게이트 확인.'),
 dict(y=930,color=(124,58,237),light=(243,238,255),title='I안 BevGAN — 카메라 정보 주의집중 BEV',rank='2순위 · 예측 0.520 (0.460–0.570)',
 flow=['어안 4대\n특징 추출','카메라 위치·각도\n주의집중','위에서 본\nBEV 지도','뒤 화면\n디코더'],
 what='무엇: 카메라 위치·방향·왜곡 정보를 주의집중(어디를 볼지 정하는 계산)에 넣어, 네 카메라 특징을 위에서 본 BEV 지도로 모읍니다.',
 good='장점: 기하 정보를 명시적으로 쓰므로 C/E처럼 조건이 배치를 못 바꾸는 문제를 줄일 가능성이 있습니다. 깊이도 추가 입력 가능.',
 bad='약점/미검증: BEV 지도에서 최종 색 화면을 만드는 디코더를 새로 학습해야 하고, 차선·차 위치가 흐려지거나 틀어질 위험이 큽니다.',
 first='첫 실험: BEV 변환만 먼저 검증(위치 정확도) → 통과할 때만 뒤 화면 디코더 학습.'),
 dict(y=1530,color=(190,24,93),light=(255,238,246),title='J안 DreamJEPA — 압축 표현 예측 + 확산',rank='3순위 · 예측 0.435 (0.390–0.490)',
 flow=['연속 영상\n입력','JEPA 압축\n의미 표현','다른 시점 표현\n예측','확산 디코더\n픽셀 생성'],
 what='무엇: 영상을 색·위치가 아닌 “의미” 중심의 압축 표현으로 바꾸고, 다른 시점의 표현을 예측한 뒤 확산 모델이 픽셀로 복원합니다.',
 good='장점: 시간 흐름과 장면 의미를 이해하는 세계모델 방향이라 움직임 연속성에는 강할 수 있습니다.',
 bad='약점/미검증: 압축 과정에서 정확한 색·차선 위치가 사라져 최종 화면 품질이 가장 낮게 예측됐고, 시점 조건 연결부도 새로 학습해야 합니다.',
 first='첫 실험: 지금은 보류 권장. 한다면 압축 표현에서 원본 복원이 되는지부터 확인하는 작은 탐침만.'),
]
for c in cards:
    y=c['y']; box(70,y,1460,560,(255,255,255),(205,213,226),26,3)
    d.rounded_rectangle([70,y,1530,y+82],26,fill=c['color']); d.rectangle([70,y+50,1530,y+82],fill=c['color'])
    text(100,y+18,c['title'],36,True,(255,255,255)); text(1500,y+24,c['rank'],25,True,(255,255,255),'ra')
    xs=[105,445,785,1125]
    for i,(x,label) in enumerate(zip(xs,c['flow'])):
        box(x,y+112,300,112,c['light'],c['color'],18,3); text(x+150,y+168,label,28,True,(30,40,60),'mm')
        if i<3: arrow(x+308,y+168,x+335,y+168,c['color'])
    yy=y+252
    for label in [c['what'],c['good'],c['bad'],c['first']]:
        text(105,yy,wrap(label,58),27); yy+=78

y=2150; box(70,y,1460,270,(235,248,240),(80,170,120),24,3)
text(100,y+24,'내 의견 — 메인에서는 M부터',38,True,(20,95,55))
text(100,y+86,wrap('M은 어안 원본과 깊이센서를 가장 직접 활용하고 예측도 가장 높습니다. I는 BEV 위치 검증이 먼저이고, J는 색·위치 손실 때문에 마지막입니다. 셋 다 미실행이라 위 숫자는 실측이 아닌 예측이며, 채택 게이트는 대표15 +0.01 이상·엣지 유지 80% 이상·사진 확인입니다.',58),28)
text(70,2450,'출처: 깊이센서 기록 2026-12-27 대안 등록 · 품질 예측 보고서 (예측값)',23,color=(100,112,130))
img.save('/home/hatch/workspace/projects/reality-view-carla/results/2026-12-30_i_j_m_alternatives/i_j_m_alternatives_diagram.png')
print('saved')
