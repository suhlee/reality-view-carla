from PIL import Image, ImageDraw, ImageFont
import os
W=2400
OUT=os.path.expanduser('~/workspace/projects/reality-view-carla/results/2027-01-02_ranking_latest/ranking_by_alphabet_features.png')
REG='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'; BOLD='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
def F(s,b=False): return ImageFont.truetype(BOLD if b else REG,s)
NAVY=(18,42,82); BG=(244,247,251); INK=(22,32,48); MUT=(82,96,116); RED=(176,32,32)
GREEN=(31,145,83); BLUE=(38,112,178); ORANGE=(205,116,35); LINE=(205,216,230)
# name, rep15, disp50, class, feature, verdict
rows=[
('T','0.7285','0.6720','기하+생성','위에서 본 지도판(atlas)에 관측 표면 고정, 빈칸만 생성 후 렌더. atlas ±20m 0.7302는 base 0.7307 이하라 대표 아님','게이트 미달 · 입력 증거 없음'),
('T2','0.7220','0.6660','기하+생성','T 미관측 분리: 관측 atlas 고정, 구멍 보간 제거, 구멍+경계만 생성. 시맨틱 팔 0.7202','게이트 미달 · 증거 약함'),
('O2','0.6866','0.6900','기하+생성','O 기하 화면을 생성기가 2D 보정. Q15 시맨틱 FiLM 최고. 시맨틱 dense 재실험 0.6591은 대표 아님','게이트 미달 · 작은 입력 증거'),
('X','0.6851','0.6892','기하+생성','기하 우선, RGB 가중치 낮게. rgblow ON 최고, RGB 축 평평','게이트 미달 · 입력 증거 없음'),
('V','0.6802','0.6896','기하+생성','Open Reality View 구조 병렬 인코더+Spatial Adapter. 재실험 0.6702','게이트 미달 · 입력 증거 없음'),
('V2','0.6802','0.6879','기하+생성','V에 이전 생성 화면 노이즈 되먹임. raw+geometry 0.6778','게이트 미달 · 입력 증거 없음'),
('G','0.6778','—','기하','어안4+깊이 점구름을 Gaussian 3D 점으로 렌더','게이트 미달'),
('O','0.6776','—','기하','어안4+깊이 점을 메시+텍스처로 렌더. 생성 없음','O2와 다른 항목'),
('T-G','0.6751','0.6515','기하+생성','T 지도판 빈곳에 Gaussian 점을 생성해 렌더','게이트 미달 · 입력 증거 없음'),
('V4','0.6733','0.6855','기하+생성','V 미관측 분리, 이전 화면 없음. sigma0.1 OFF 최고. dense 재실험 진행 중(미확정)','게이트 미달 · 입력 증거 없음'),
('V3','0.6713','0.6823','기하+생성','V2 미관측 분리, 이전 화면 있음. sigma0.1 OFF 최고. dense 재실험 진행 중(미확정)','게이트 미달 · 입력 증거 없음'),
('X2','0.6600','0.6459','기하+생성','X 미관측 분리 FLUX, 구멍+경계만 생성. rgblow ON 최고','게이트 미달 · 입력 증거 없음'),
('O3','0.6596','—','기하+생성','O 미관측 분리 FLUX, 관측 고정 구멍+경계만 생성. ON 최고','게이트 미달 · ON 증거 없음'),
('L','0.6432','—','기하+생성','GoForward 계열 외부 방법 적용 경로','종료'),
('H','0.6423','—','기하+생성','장면마다 따로 최적화하는 4D Gaussian 상한 확인용','실차 실시간 아님 · 결정 대기'),
('F','0.6314','—','기하+생성','기하 관측 고정, 미관측만 생성 후 시간 합성','F2와 다른 항목'),
('AB','0.6265','—','기하','깊이 앵커 Gaussian: 중심 고정, 색·크기·투명도만 예측. OFF 최고','게이트 미달 · 입력 증거 있음'),
('F2','0.6230','0.5883','기하+생성','이전 생성 화면 warp 힌트+현재 기하 합성. adapter/redo 0.6225/0.6222 대표 아님','게이트 미달 · 입력 증거 없음'),
('AE','0.6216','—','기하','이전 프레임 Gaussian 상태 streaming, lifespan 감쇠. OFF 최고','게이트 미달 · 입력 증거 있음'),
('U','0.5975','—','생성','Tesla식 인코더 특징 조건으로 화면 전체 생성','게이트 미달 · 입력 증거 없음'),
('VGGT','0.5787','—','기하','VGGT 추정 기하를 렌더','종료'),
('E2','0.5662','—','생성','E에 이전 구간8 노이즈 시작+최신층 주입','게이트 미달 · 입력 증거 없음'),
('B','0.5598','0.5854','생성','raw+geometry+pose 병렬 어댑터 SDXL. OFF 최고','게이트 미달 · 입력 증거 없음'),
('C2','0.5561','0.5846','생성','C 미관측 분리 SDXL, 관측 고정 구멍+경계만, ego 분리. OFF 최고','게이트 미달 · 입력 증거 없음'),
('N','0.5557','—','기하','카메라 rig SLAM 위치·지도 추정 렌더','종료'),
('C','0.5489','0.5797','생성','위치손실 병렬 인코더 SDXL, ego 분리. three-axis 진행 중(0.4581/0.4598, 미확정·대표 아님)','게이트 미달 · 입력 증거 없음'),
('Instant NuRec','0.5150','—','기하+생성','영상에서 Gaussian 장면 재구성 렌더','종료'),
('E','0.4839','0.4142','생성','B 윤곽 틀+C 조건 인코더 SDXL 생성','입력 기여 미분리'),
('D','0.4144','—','생성','정답 시맨틱 조건 진단용','진단 전용 · 채택 후보 아님'),
('W','0.3543','0.3872','생성','UVE식 시각 특징+이전 구간8 생성기 시작','게이트 미달 · 입력 증거 없음'),
('AC','0.2696','—','생성','Pixel MeanFlow Hourglass DiT, VAE 없이 픽셀 직접 생성. OFF 최고','붕괴 · 입력 증거 없음'),
]
unrun='진행 중(미확정): AF(구멍 Gaussian 생성, 서브1) · C three-axis OFF(메인) · V3/V4 dense 재실험(서브2) — 완료 전 대표 점수 아님.  점수 없음/큐: A(부품) · G2 · I · J · K(보류) · M(부품) · P · Q · R · S · Y · Z · AA · AD · G3/F3/W2/B2/E3/U2/Y2'
ROWH=104; H=150+58+len(rows)*(ROWH+8)+190
img=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(img)
d.rectangle([0,0,W,150],fill=NAVY)
d.text((48,28),'Reality View 대안 순위표 — 알파벳별 · 설계 특징',font=F(52,True),fill='white')
d.text((50,98),'2027-01-02 · 항목당 한 행 · 대표15 최고 팔 · O≠O2, T≠T-G, F≠F2, V≠V2 · T oracle은 정답 제공 · 진단 상한(순위 제외)',font=F(26),fill=(205,220,240))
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
    for i,line in enumerate(wrap(text,font,maxw)[:maxlines]): d.text((x,y+i*lh),line,font=font,fill=fill)
y=170; d.rounded_rectangle([36,y,W-36,y+50],radius=12,fill=(213,224,240))
for x,t in [(56,'순위'),(150,'대안'),(340,'대표15'),(500,'표시50'),(650,'분류'),(850,'설계 특징 — 뭘 어떻게 하나'),(1920,'판정/증거')]: d.text((x,y+9),t,font=F(26,True),fill=INK)
y+=58
for i,(name,score,disp,cls,feat,note) in enumerate(rows,1):
    fill=(255,244,204) if i<=2 else (235,240,248) if i%2==0 else (255,255,255)
    d.rounded_rectangle([36,y,W-36,y+ROWH],radius=12,fill=fill,outline=LINE,width=1)
    d.text((56,y+34),str(i),font=F(30,True),fill=INK)
    d.text((150,y+30 if len(name)<=4 else y+38),name,font=F(34 if len(name)<=4 else 23,True),fill=NAVY)
    d.text((340,y+34),score,font=F(29,True),fill=RED); d.text((500,y+34),disp,font=F(27),fill=INK)
    c=GREEN if cls=='기하+생성' else BLUE if cls=='기하' else ORANGE
    d.rounded_rectangle([650,y+30,820,y+72],radius=21,fill=c); tw=d.textlength(cls,font=F(23,True)); d.text((735-tw/2,y+37),cls,font=F(23,True),fill='white')
    textbox(850,y+14,feat,F(25),1040,lh=33); textbox(1920,y+14,note,F(24),420,fill=MUT,lh=32)
    y+=ROWH+8
y+=16; textbox(48,y,unrun,F(25,True),W-96,fill=MUT,lh=33,maxlines=2)
textbox(48,y+76,'주의: 해상도·GT·학습조건이 다른 점수는 같은 잣대가 아닙니다. T oracle은 정답 제공 · 진단 상한으로 순위 제외. 최근 재실험이 대표를 못 바꾼 항목은 특징란에 표기.',F(25),W-96,fill=RED,lh=33,maxlines=2)
img.save(OUT); print(OUT,img.size,os.path.getsize(OUT))
