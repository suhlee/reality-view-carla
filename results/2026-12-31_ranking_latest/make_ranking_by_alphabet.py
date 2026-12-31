from PIL import Image, ImageDraw, ImageFont
import os
W=1900
OUT=os.path.expanduser('~/workspace/projects/reality-view-carla/results/2026-12-31_ranking_latest/ranking_by_alphabet.png')
REG='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOLD='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
def F(s,b=False): return ImageFont.truetype(BOLD if b else REG,s)
NAVY=(18,42,82); BG=(244,247,251); INK=(22,32,48); MUT=(82,96,116); RED=(176,32,32)
GREEN=(31,145,83); BLUE=(38,112,178); ORANGE=(205,116,35); LINE=(205,216,230)

# One row per alphabet / distinct sub-item. Best representative-15 SSIM for that label.
rows=[
('T','0.7285','기하+생성','3D 공간 atlas 생성 → 렌더 (기준선)','1위 · 입력 융합 재실험 대상'),
('O2','0.6864','기하+생성','O 메시·텍스처 화면 → FLUX 보정 (Q14 semlane)','O와 다른 항목 · 게이트 미달'),
('V','0.6802','기하+생성','ORV 구조 병렬 probe · 표시50 0.6896','입력 사용 증거 없음'),
('V2','0.6802','기하+생성','V + 이전 생성 프레임 노이즈 되먹임 · 표시50 0.6879','V와 다른 항목 · 효과 미증명'),
('G','0.6778','기하','어안4+깊이 → 점구름 → 3DGS → 렌더','날씨 최고 · 기본 0.6747'),
('O','0.6776','기하','어안4+깊이 → 메시+텍스처 → 렌더','O2와 다른 항목 · 기본 0.6746'),
('T-G','0.6751','기하+생성','T atlas 빈곳에 Gaussian 점 생성 → 렌더','T와 다른 하위 항목 · 게이트 미달'),
('L','0.6432','기하+생성','GoForward 계열','종료'),
('H','0.6423','기하+생성','장면별 최적화 4D Gaussian','실차 실시간 아님'),
('F','0.6314','기하+생성','기하 고정 → 미관측 생성 채움 → 시간 합성','F2와 다른 항목'),
('F2','0.6230','기하+생성','이전 생성화면 warp 힌트 + 현재 기하','F와 다른 항목 · 힌트 효과 없음'),
('U','0.5975','생성','Tesla식 인코더 특징 조건 → SD1.5+LCM 생성','병렬 fusion은 0.3750'),
('VGGT','0.5787','기하','어안 영상 → VGGT 기하 추정 → 렌더','하나의 안으로 표시 · 종료'),
('N','0.5557','기하','rig SLAM → 렌더','종료'),
('Instant NuRec','0.5150','기하+생성','영상 → Instant NuRec Gaussian 재구성 → 렌더','하나의 안으로 표시 · 종료'),
('C','0.4995','생성','조건 인코더 → SDXL 생성','병렬 최신은 0.4330'),
('E','0.4839','생성','B+C 결합 생성 (진단 입력 포함)','입력 기여 미분리'),
('B','0.4676','생성','윤곽/조건 전용 인코더 → SDXL 생성','게이트 미달'),
('D','0.4144','생성','정답 시맨틱 조건 → 생성','진단용'),
]
unrun='점수 없음/미실행: A(부품 IoU 0.536만) · G2 · I · J · K · M(부품) · P · Q · R · S · E2(큐 대기)'
H=150+58+len(rows)*84+170
img=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(img)
d.rectangle([0,0,W,150],fill=NAVY)
d.text((48,28),'Reality View 대안 순위표 — 알파벳별',font=F(52,True),fill='white')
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
def textbox(x,y,text,font,maxw,fill=INK,lh=None,maxlines=2):
    lh=lh or int(font.size*1.28)
    for i,line in enumerate(wrap(text,font,maxw)[:maxlines]):
        d.text((x,y+i*lh),line,font=font,fill=fill)
y=170
d.rounded_rectangle([36,y,W-36,y+50],radius=12,fill=(213,224,240))
for x,t in [(56,'순위'),(170,'대안'),(360,'SSIM'),(510,'분류'),(730,'무엇인가 · 파이프라인'),(1420,'판정/주의')]:
    d.text((x,y+9),t,font=F(27,True),fill=INK)
y+=58
for i,(name,score,cls,pipe,note) in enumerate(rows,1):
    fill=(255,244,204) if i<=2 else (235,240,248) if i%2==0 else (255,255,255)
    d.rounded_rectangle([36,y,W-36,y+76],radius=12,fill=fill,outline=LINE,width=1)
    d.text((56,y+20),str(i),font=F(29,True),fill=INK)
    d.text((170,y+18 if len(name)<=4 else y+24),name,font=F(34 if len(name)<=4 else 23,True),fill=NAVY)
    d.text((360,y+20),score,font=F(29,True),fill=RED)
    c=GREEN if cls=='기하+생성' else BLUE if cls=='기하' else ORANGE
    d.rounded_rectangle([510,y+18,680,y+58],radius=20,fill=c)
    tw=d.textlength(cls,font=F(23,True));d.text((595-tw/2,y+24),cls,font=F(23,True),fill='white')
    textbox(730,y+12,pipe,F(24),660,lh=31)
    textbox(1420,y+12,note,F(24),420,lh=31)
    y+=84
y+=16
textbox(48,y,unrun,F(25,True),W-96,fill=MUT,lh=33,maxlines=2)
textbox(48,y+72,'주의: 해상도·GT·학습조건이 다른 점수는 같은 잣대가 아닙니다. T oracle(정답 제공·진단 상한)은 채택 후보가 아니어서 순위에서 제외했습니다.',F(25),W-96,fill=RED,lh=33,maxlines=2)
img.save(OUT)
print(OUT,img.size,os.path.getsize(OUT))
