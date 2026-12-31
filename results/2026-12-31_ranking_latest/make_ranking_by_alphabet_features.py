from PIL import Image, ImageDraw, ImageFont
import os
W=2400
OUT=os.path.expanduser('~/workspace/projects/reality-view-carla/results/2026-12-31_ranking_latest/ranking_by_alphabet_features.png')
REG='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOLD='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
def F(s,b=False): return ImageFont.truetype(BOLD if b else REG,s)
NAVY=(18,42,82); BG=(244,247,251); INK=(22,32,48); MUT=(82,96,116); RED=(176,32,32)
GREEN=(31,145,83); BLUE=(38,112,178); ORANGE=(205,116,35); LINE=(205,216,230)

# rank order = best representative-15 SSIM per label; feature = what it does / how, kept short
rows=[
('T','0.7285','기하+생성','위에서 본 지도판(atlas)에 관측된 바닥·표면을 고정하고, 빈칸만 생성한 뒤 3D로 렌더. 시점을 바꿔도 세계에 붙어 있음','1위 · 입력 융합 재실험 대상'),
('O2','0.6864','기하+생성','O 기하 화면을 FLUX 생성기가 마지막 2D 픽셀 단계에서 보정. 시점 바꾸면 다시 생성해야 해 깜빡일 수 있음','O와 다른 항목 · 게이트 미달'),
('V','0.6802','기하+생성','Open Reality View 구조 모방. 원본 어안·깊이·시간 입력을 병렬 인코더로 읽어 Spatial Adapter로 합침 (probe)','표시50 0.6896 · 입력 사용 증거 없음'),
('V2','0.6802','기하+생성','V에 이전 생성 화면을 노이즈 섞어 되먹임해 시간 연속성을 노림. warp가 없어 이전 오류도 이어받음','V와 다른 항목 · 표시50 0.6879 · 효과 미증명'),
('G','0.6778','기하','어안4+깊이 점구름을 Gaussian(퍼지는 3D 점)으로 바꿔 렌더. 관측 표면은 강하고 안 보이는 곳은 구멍','날씨 최고 · 기본 0.6747'),
('O','0.6776','기하','어안4+깊이 점을 메시(삼각형 면)+텍스처로 만들어 렌더. 생성 없이 관측한 것만 붙임','O2와 다른 항목 · 기본 0.6746'),
('T-G','0.6751','기하+생성','T 지도판 빈곳에 색을 칠하는 대신 Gaussian 점을 새로 생성해 렌더','T와 다른 하위 항목 · 게이트 미달'),
('L','0.6432','기하+생성','GoForward 계열 외부 방법을 우리 입력에 맞춰 적용한 기하+생성 경로','종료'),
('H','0.6423','기하+생성','장면마다 따로 최적화해 4D Gaussian을 만드는 상한 확인용. 한 번 학습해 바로 쓰는 방식이 아님','실차 실시간 아님'),
('F','0.6314','기하+생성','기하로 관측 영역은 고정하고, 안 보이는 영역만 생성으로 채운 뒤 시간 합성','F2와 다른 항목'),
('F2','0.6230','기하+생성','이전 생성 화면을 차량 움직임만큼 warp(이동 정렬)해 힌트로 주고 현재 기하와 합침','F와 다른 항목 · 힌트 효과 없음'),
('U','0.5975','생성','Tesla식: 어안·깊이 인코더 특징을 조건으로 생성기가 화면 전체를 만듦. 최고 점수는 SD1.5+LCM 실행분','병렬 fusion 실행분은 0.3750'),
('VGGT','0.5787','기하','VGGT 모델이 영상에서 기하(깊이·점)를 추정하고 그걸 렌더. 깊이 센서 대신 추정값 사용','하나의 안 · 종료'),
('N','0.5557','기하','카메라 rig(고정 배치) SLAM으로 위치·지도를 추정해 렌더','종료'),
('Instant NuRec','0.5150','기하+생성','영상에서 Instant NuRec으로 Gaussian 장면을 재구성해 렌더','하나의 안 · 종료'),
('C','0.4995','생성','조건 인코더가 특징을 뽑아 SDXL 생성기에 넣어 화면 전체를 생성. 평균적인 도로로 뭉개지기 쉬움','병렬 최신 실행분은 0.4330'),
('E','0.4839','생성','B 윤곽 생성 틀 + C 조건 인코더를 결합해 SDXL로 생성','입력 기여 미분리'),
('B','0.4676','생성','윤곽(엣지) 조건을 SDXL 생성기에 넣어 화면을 그림. 색·거리 정보가 약함','게이트 미달'),
('D','0.4144','생성','정답 시맨틱(의미 라벨)을 조건으로 준 진단용 상한 확인','진단용 · 채택 후보 아님'),
]
unrun='점수 없음/미실행: A(부품 IoU 0.536만) · G2 · I · J · K · M(부품) · P · Q · R · S · E2(큐 대기)'
ROWH=104
H=150+58+len(rows)*(ROWH+8)+190
img=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(img)
d.rectangle([0,0,W,150],fill=NAVY)
d.text((48,28),'Reality View 대안 순위표 — 알파벳별 · 설계 특징',font=F(52,True),fill='white')
d.text((50,98),'2026-12-31 · 각 알파벳/하위 항목당 한 행 · 대표15 SSIM 최고값 · O≠O2, T≠T-G, F≠F2, V≠V2',font=F(27),fill=(205,220,240))
def wrap(text,font,maxw):
    lines=[];cur=''
    for ch in text:
        if d.textlength(cur+ch,font=font)<=maxw: cur+=ch
        else:
            if ' ' in cur:
                a,b=cur.rsplit(' ',1);lines.append(a);cur=b+ch
            else: lines.append(cur);cur=ch
    if cur:lines.append(cur)
    return lines
def textbox(x,y,text,font,maxw,fill=INK,lh=None,maxlines=3):
    lh=lh or int(font.size*1.3)
    for i,line in enumerate(wrap(text,font,maxw)[:maxlines]):
        d.text((x,y+i*lh),line,font=font,fill=fill)
y=170
d.rounded_rectangle([36,y,W-36,y+50],radius=12,fill=(213,224,240))
for x,t in [(56,'순위'),(160,'대안'),(360,'SSIM'),(510,'분류'),(720,'설계 특징 — 뭘 어떻게 하나'),(1880,'판정/주의')]:
    d.text((x,y+9),t,font=F(27,True),fill=INK)
y+=58
for i,(name,score,cls,feat,note) in enumerate(rows,1):
    fill=(255,244,204) if i<=2 else (235,240,248) if i%2==0 else (255,255,255)
    d.rounded_rectangle([36,y,W-36,y+ROWH],radius=12,fill=fill,outline=LINE,width=1)
    d.text((56,y+34),str(i),font=F(30,True),fill=INK)
    d.text((160,y+30 if len(name)<=4 else y+38),name,font=F(36 if len(name)<=4 else 24,True),fill=NAVY)
    d.text((360,y+34),score,font=F(30,True),fill=RED)
    c=GREEN if cls=='기하+생성' else BLUE if cls=='기하' else ORANGE
    d.rounded_rectangle([510,y+30,680,y+72],radius=21,fill=c)
    tw=d.textlength(cls,font=F(23,True));d.text((595-tw/2,y+37),cls,font=F(23,True),fill='white')
    textbox(720,y+14,feat,F(26),1120,lh=34)
    textbox(1880,y+14,note,F(25),440,fill=MUT,lh=33)
    y+=ROWH+8
y+=16
textbox(48,y,unrun,F(26,True),W-96,fill=MUT,lh=34,maxlines=2)
textbox(48,y+78,'주의: 해상도·GT·학습조건이 다른 점수는 같은 잣대가 아닙니다. T oracle(정답 제공·진단 상한)은 채택 후보가 아니어서 순위에서 제외했습니다.',F(26),W-96,fill=RED,lh=34,maxlines=2)
img.save(OUT)
print(OUT,img.size,os.path.getsize(OUT))
