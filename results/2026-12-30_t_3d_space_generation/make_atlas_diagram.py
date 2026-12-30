#!/usr/bin/env python3
from PIL import Image, ImageDraw, ImageFont
import random, textwrap
random.seed(7)
W,H=1600,3080
BG=(18,22,32); CARD=(30,38,54); LINE=(70,85,110); TXT=(235,240,248); MUT=(165,178,198)
ACC=(84,200,255); GRN=(92,220,150); YEL=(255,205,90); RED=(255,120,120); ORG=(255,160,80)
FB="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FR="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
def f(sz,b=False): return ImageFont.truetype(FB if b else FR,sz)
img=Image.new("RGB",(W,H),BG); d=ImageDraw.Draw(img)
def wrap(s,font,maxw):
    lines=[]
    for para in s.split("\n"):
        cur=""
        for ch in para:
            if d.textlength(cur+ch,font=font)>maxw and cur:
                lines.append(cur);cur=ch
            else: cur+=ch
        lines.append(cur)
    return lines
def text(x,y,s,sz=34,col=TXT,b=False,maxw=1440,lh=None):
    font=f(sz,b); lh=lh or int(sz*1.45)
    for ln in wrap(s,font,maxw):
        d.text((x,y),ln,font=font,fill=col); y+=lh
    return y
def card(x,y,w,h,title,tcol=ACC):
    d.rounded_rectangle([x,y,x+w,y+h],18,fill=CARD,outline=LINE,width=2)
    d.text((x+28,y+20),title,font=f(40,True),fill=tcol)
    return y+84
def bullet(x,y,s,sz=33,maxw=1380,col=TXT):
    d.ellipse([x,y+12,x+12,y+24],fill=ACC)
    return text(x+30,y,s,sz,col,False,maxw-30)+8

y=44
y=text(60,y,"아틀라스(Atlas)란?",58,TXT,True)
y=text(60,y,"T안 — 3D 공간 생성에서 쓰는 ‘지면 텍스처 지도’  ·  2026-12-30",32,MUT)
y+=18
# 1 definition + schematic
cy=card(50,y,1500,620,"1. 한 줄 정의 — 차 주변 땅을 위에서 본 격자 지도")
# schematic left: top-down grid
gx,gy,gw,gh=90,cy+6,620,440
d.rounded_rectangle([gx,gy,gx+gw,gy+gh],12,fill=(22,28,40),outline=LINE,width=2)
# road vertical band
d.rectangle([gx+190,gy+8,gx+430,gy+gh-8],fill=(52,58,70))
# lane dashes
for i in range(6):
    yy=gy+24+i*72
    d.rectangle([gx+302,yy,gx+318,yy+38],fill=(240,240,230))
# observed colored cells scattered near center/car
for _ in range(260):
    cx=random.gauss(gx+gw/2,150); cyy=random.gauss(gy+gh/2,120)
    if gx+10<cx<gx+gw-18 and gy+10<cyy<gy+gh-18:
        c=random.choice([(90,140,90),(110,115,125),(150,140,110),(80,120,160),(170,170,160)])
        d.rectangle([cx,cyy,cx+14,cyy+14],fill=c)
# grid lines
for i in range(0,gw+1,40): d.line([gx+i,gy,gx+i,gy+gh],fill=(60,72,92),width=1)
for i in range(0,gh+1,40): d.line([gx,gy+i,gx+gw,gy+i],fill=(60,72,92),width=1)
# car center
cx,cy2=gx+gw//2,gy+gh//2
d.rounded_rectangle([cx-34,cy2-72,cx+34,cy2+72],16,fill=(200,60,60),outline=(255,255,255),width=3)
d.rounded_rectangle([cx-24,cy2-30,cx+24,cy2+18],8,fill=(40,50,70))
d.text((cx-28,cy2+82),"자차",font=f(28,True),fill=TXT)
d.text((gx+16,gy+12),"-15m",font=f(26),fill=MUT)
d.text((gx+gw-86,gy+gh-40),"+15m",font=f(26),fill=MUT)
d.text((gx+16,gy+gh-40),"색 있는 셀 = 관측됨",font=f(26),fill=GRN)
d.text((gx+330,gy+12),"회색 = 못 본 셀",font=f(26),fill=MUT)
# right text
tx=750; ty=cy+4
ty=bullet(tx,ty,"자차 중심 앞뒤·좌우 ±15m 땅(30m×30m)을 768×768 격자로 나눈 지도",33,760)
ty=bullet(tx,ty,"셀 1개 = 3.91cm × 3.91cm. 셀마다 ‘그 자리 땅 색’을 저장",33,760)
ty=bullet(tx,ty,"비유: 게임 미니맵 텍스처 / 모눈종이에 땅 그림을 옮겨 적은 것",33,760)
ty=bullet(tx,ty,"차선(15cm)은 약 3.8셀 너비라 512(셀 5.86cm)보다 768이 유리",33,760)
y+=640
# 2 how made
cy=card(50,y,1500,430,"2. 어떻게 만드나 — 카메라 색을 지도 셀에 찍기")
ty=cy
ty=bullet(90,ty,"어안 카메라 4대 사진 + 깊이 센서 → 각 픽셀이 3D 공간 어디인지 계산",34)
ty=bullet(90,ty,"그중 지면 높이(z −0.4~+0.3m)에 가까운 점만 골라, 해당 아틀라스 셀에 사진 색을 기록",34)
ty=bullet(90,ty,"현재 프레임만으로는 셀의 5.3%만 채워짐. 과거 8장 누적해도 20.7%  →  나머지 79~95%는 비어 있음",34)
ty=bullet(90,ty,"옆차·나무·건물 같은 비지면(땅이 아닌 것)은 아틀라스에 넣지 않음. 기존 메시 렌더가 그대로 그림",34)
y+=450
# 3 why
cy=card(50,y,1500,520,"3. 왜 아틀라스인가 — 화면 생성이 아니라 공간에 생성하기 때문")
# compare two columns
for i,(ttl,col,rows) in enumerate([
 ("O2 FLUX (화면 생성)",ORG,["완성 화면 픽셀을 보정","그 시점 전용 — 시점 옮기면 다시 생성","프레임마다 달라져 못 본 영역이 자글거림","최고 0.6816 (+0.0070)"]),
 ("T안 아틀라스 (공간 생성)",GRN,["빈 셀을 지도 안에서 채움","월드 좌표에 고정 — 어느 시점에서도 같은 자리·같은 질감","한 번 채우면 다음 프레임에도 유지 → 자글거림 감소 기대","오라클 상한 0.7237 (+0.0491)"])]):
    x=90+i*740
    d.rounded_rectangle([x,cy,x+700,cy+390],14,fill=(22,28,40),outline=col,width=2)
    d.text((x+24,cy+18),ttl,font=f(34,True),fill=col)
    ty=cy+78
    for r in rows: ty=bullet(x+24,ty,r,31,660)
y+=540
# 4 rendering
cy=card(50,y,1500,400,"4. 화면은 어떻게 되나")
ty=cy
ty=bullet(90,ty,"채워진 아틀라스를 후방 8m·위 5m 시점에서 결정론적 렌더러(계산으로 그리는 방식)가 그림",34)
ty=bullet(90,ty,"실험에서는 O안 메시 렌더의 구멍 중 ‘지면 구멍’ 픽셀만 아틀라스 색으로 교체 (구멍 58.5% 중 지면 구멍 54.4%)",34)
ty=bullet(90,ty,"생성은 새 미관측 영역이 생길 때만 증분 실행하고, 렌더만 실시간으로 분리하는 것이 목표",34)
y+=420
# 5 limits
cy=card(50,y,1500,520,"5. 한계·주의 — 아틀라스가 만능은 아님",RED)
ty=cy
ty=bullet(90,ty,"빈 셀 94.7%를 누가 채우느냐가 핵심. 고전 채움(조화)은 0.6560으로 실패 → FLUX 같은 생성 모델 필요",34)
ty=bullet(90,ty,"비에서는 깊이 점 위치가 틀어져 잘못된 셀에 색이 박힘. 관측 셀 무조건 고정은 −0.045로 위험 → 신뢰도 가중 필요",34)
ty=bullet(90,ty,"자차 아래 그림자가 지도에 묻는 아티팩트 → 자차 풋프린트(차 차지 영역) 마스킹 필요",34)
ty=bullet(90,ty,"가까운 지면은 화면 픽셀이 1.4~3.4cm라 셀 3.91cm가 병목일 수 있음 (중간 거리부터는 아님)",34)
y+=540
# next
cy=card(50,y,1500,250,"다음 단계",YEL)
ty=text(90,cy,"2단계: FLUX로 아틀라스 빈 셀 인페인팅(채우기) — 768 해상도, 신뢰도 가중 관측, 비 관측 수정 허용, 자차 풋프린트 제외. 오라클 이득 +0.0491 중 게이트 +0.01 이상 회수가 목표.",34,TXT,False,1420)
y+=270
text(60,y,"수치 출처: T안 0~1단계 보고 report_stage01.md (대표15, O안 최종본 0.6746 기준)",28,MUT)
img.save("/home/hatch/workspace/projects/reality-view-carla/results/2026-12-30_t_3d_space_generation/atlas_explain_diagram.png")
print("saved",img.size)
