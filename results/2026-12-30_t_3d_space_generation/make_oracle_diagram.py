from PIL import Image, ImageDraw, ImageFont
W,H=1600,2600
BG=(15,23,42); CARD=(30,41,59); CARD2=(23,32,52); TXT=(241,245,249); MUT=(148,163,184)
BLUE=(56,189,248); GREEN=(52,211,153); AMBER=(251,191,36); RED=(248,113,113); PUR=(167,139,250)
img=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(img)
def F(s,b=False): return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc' if b else '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',s)
def rr(x,y,w,h,fill=CARD,outline=None,r=24):
    d.rounded_rectangle([x,y,x+w,y+h],r,fill=fill,outline=outline,width=2 if outline else 1)
def wrap(t,font,mw):
    lines=[]
    for para in t.split('\n'):
        cur=''
        for ch in para:
            if d.textlength(cur+ch,font=font)>mw and cur: lines.append(cur);cur=ch
            else: cur+=ch
        lines.append(cur)
    return lines
def text(x,y,t,size=34,color=TXT,bold=False,mw=1440,lh=None):
    f=F(size,bold); lh=lh or int(size*1.45)
    for ln in wrap(t,f,mw): d.text((x,y),ln,font=f,fill=color); y+=lh
    return y
def arrow(x1,y1,x2,y2,color=BLUE):
    d.line([x1,y1,x2,y2],fill=color,width=6)
    d.polygon([(x2,y2),(x2-16,y2-10),(x2-16,y2+10)],fill=color)

text(70,55,'오라클 상한이란?',64,TXT,True)
text(70,140,'T안(3D 공간 생성) 1단계 — 왜 했고, 무엇을 위한 것인가  ·  2026-12-30',32,MUT)

# 1 definition
rr(70,215,1460,330,outline=AMBER)
text(110,245,'1. 한마디로: 정답지를 몰래 넣은 진단 실험',42,AMBER,True)
text(110,315,'오라클(oracle)은 실차에서 쓸 수 있는 방법이 아닙니다. 카메라가 못 본 땅(미관측 셀)을\n생성 모델이 아니라 정답 화면(GT)에서 가져온 진짜 색으로 채워 넣습니다.\n즉 “채움이 완벽하면 이 구조가 최대 어디까지 갈 수 있나”를 재는 천장 측정입니다.',34,TXT,mw=1380)

# 2 flow
text(70,590,'2. 어떻게 계산했나',44,BLUE,True)
boxes=[('어안4 + 깊이센서\n실제 관측','관측 셀 5.3%만\n진짜로 봄',BLUE),
('지면 아틀라스\n±15m 땅 지도','못 본 셀 94.7%\n← 여기에 정답 색 주입',AMBER),
('후방 8m·위 5m\n렌더링','관측 픽셀·비지면은\n기존 O안 그대로',GREEN),
('정답 화면과 비교\nSSIM 0.7237','O안 0.6746 대비\n+0.0491',PUR)]
x=70
for i,(t,s,c) in enumerate(boxes):
    rr(x,665,330,235,CARD2,c)
    text(x+25,695,t,32,c,True,mw=285)
    text(x+25,800,s,28,MUT,mw=285)
    if i<3: arrow(x+335,782,x+375,782)
    x+=375
text(70,935,'주의: 정답 색 주입은 진단 전용입니다. 실제 T안은 이 자리를 FLUX 같은 생성 모델이 채워야 합니다.',30,RED)

# 3 why
rr(70,1010,1460,420,outline=GREEN)
text(110,1040,'3. 왜 FLUX보다 먼저 했나 — 싼 중단/계속 판정',42,GREEN,True)
text(110,1115,'생성 모델을 붙이는 건 비싸고 오래 걸립니다. 그 전에 구조 자체가 성립하는지 먼저 가릅니다.',34)
# decision branches
rr(110,1210,680,180,(20,50,45),GREEN)
text(140,1235,'오라클이 게이트(+0.01) 미달이면',32,GREEN,True,mw=620)
text(140,1290,'완벽히 채워도 안 되는 구조 →\nFLUX 붙이기 전에 중단·재설계',32,TXT,mw=620)
rr(830,1210,660,180,(20,50,45),GREEN)
text(860,1235,'오라클이 게이트를 크게 넘으면',32,GREEN,True,mw=600)
text(860,1290,'구조는 성립 → 생성 모델이\n얼마나 회수하나가 다음 질문',32,TXT,mw=600)

# 4 bar chart
text(70,1485,'4. 수치 (대표15 SSIM, 높을수록 정답과 닮음)',44,BLUE,True)
rows=[('아틀라스 조화 채움 (고전)',0.6560,RED),('O안 최종본 (기준선)',0.6746,MUT),
('채택 게이트 (기준선+0.01)',0.6846,AMBER),('오라클 512',0.7065,BLUE),
('오라클 768 ★',0.7237,GREEN),('오라클 관측고정 없음',0.7442,PUR),
('화면 구멍 전부 정답 (절대 천장)',0.8803,MUT)]
y=1560; x0=560; scale=950/(0.90-0.60)
for name,v,c in rows:
    text(70,y,name,29,TXT,mw=470)
    bw=int((v-0.60)*scale)
    d.rounded_rectangle([x0,y+4,x0+bw,y+38],10,fill=c)
    text(x0+bw+15,y,f'{v:.4f}',29,c,True,mw=160)
    y+=58
text(70,y+10,'768 오라클 +0.0491로 게이트를 크게 통과 → T안 구조 유지, 2단계 진행 근거 확보.',32,GREEN,True)

# 5 not promise
rr(70,2055,1460,300,outline=RED)
text(110,2085,'5. 상한만큼 만들 수 있다는 뜻은 아닙니다',42,RED,True)
text(110,2155,'• FLUX가 +0.0491 중 얼마를 회수할지는 미지수입니다. 화면 보정 O2 FLUX 최고는 +0.0044였습니다.\n• 다만 아틀라스는 채울 몫이 79~95%로 커서, 생성 이득 여지가 구조적으로 더 큽니다.\n• 오라클은 옆차가 가린 셀에 차 색이 묻어 같은 시점에선 정답처럼 보여 상한이 다소 부풀려집니다.',32,TXT,mw=1380)

# 6 next
text(70,2400,'6. 그래서 다음은',44,BLUE,True)
text(70,2470,'2단계: FLUX 아틀라스 인페인팅 (768, 신뢰도 가중 관측, 비에서는 관측 셀 수정 허용,\n자차 풋프린트 마스킹). 목표는 오라클 이득의 일부라도 회수해 게이트 +0.01을 넘는 것.',34,TXT,mw=1460)
img.save('/home/hatch/workspace/projects/reality-view-carla/results/2026-12-30_t_3d_space_generation/oracle_ceiling_diagram.png')
print('saved')
