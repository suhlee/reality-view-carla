from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import textwrap, math
OUT=Path(__file__).parent
W,H=2400,1600
FB='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
FR='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def F(s,b=False): return ImageFont.truetype(FB if b else FR,s)
C={'bg':(244,247,251),'ink':(24,34,48),'mut':(91,105,122),'blue':(37,99,235),'cyan':(8,145,178),'green':(22,163,74),'orange':(234,88,12),'red':(220,38,38),'purple':(124,58,237),'amber':(217,119,6),'teal':(13,148,136),'pink':(219,39,119),'gray':(100,116,139),'light':(255,255,255)}
def shade(c,f):
 return tuple(max(0,min(255,int(x*f))) for x in c)
def wrap(draw,text,font,maxw):
 lines=[]
 for para in text.split('\n'):
  cur=''
  for word in para.split(' '):
   t=(cur+' '+word).strip()
   if draw.textlength(t,font=font)<=maxw or not cur:cur=t
   else:lines.append(cur);cur=word
  lines.append(cur)
 return lines
def text(draw,xy,s,size=28,bold=False,color=None,anchor='la',maxw=None,lh=1.18,align='left'):
 color=color or C['ink']; font=F(size,bold); x,y=xy
 lines=wrap(draw,s,font,maxw) if maxw else s.split('\n')
 for i,line in enumerate(lines):
  xx=x
  if align=='center':xx=x+(maxw-draw.textlength(line,font=font))/2 if maxw else x
  draw.text((xx,y+i*size*lh),line,font=font,fill=color,anchor='la')
 return y+len(lines)*size*lh
def iso(draw,x,y,w,h,title,body,color,ts=30,bs=23,depth=18):
 # shadow, side/top/front
 draw.rounded_rectangle((x+10,y+14,x+w+depth+8,y+h+depth+8),18,fill=(210,218,229))
 draw.polygon([(x+w,y),(x+w+depth,y-depth),(x+w+depth,y+h-depth),(x+w,y+h)],fill=shade(color,.72))
 draw.polygon([(x,y),(x+depth,y-depth),(x+w+depth,y-depth),(x+w,y)],fill=shade(color,1.22))
 draw.rounded_rectangle((x,y,x+w,y+h),16,fill=(255,255,255),outline=color,width=4)
 draw.rounded_rectangle((x,y,x+w,y+58),16,fill=color)
 draw.rectangle((x,y+42,x+w,y+58),fill=color)
 text(draw,(x+18,y+10),title,ts,True,(255,255,255),maxw=w-36)
 text(draw,(x+20,y+72),body,bs,False,C['ink'],maxw=w-40,lh=1.22)
def arrow(draw,p1,p2,color=None,width=7,label=None):
 color=color or C['blue']; draw.line([p1,p2],fill=color,width=width)
 ang=math.atan2(p2[1]-p1[1],p2[0]-p1[0]); L=24
 for da in (2.65,-2.65):
  draw.line([p2,(p2[0]+L*math.cos(ang+da),p2[1]+L*math.sin(ang+da))],fill=color,width=width)
 if label:text(draw,((p1[0]+p2[0])/2-70,(p1[1]+p2[1])/2-38),label,22,True,color,maxw=180,align='center')
def canvas(title,sub,page):
 im=Image.new('RGB',(W,H),C['bg']);d=ImageDraw.Draw(im)
 d.rectangle((0,0,W,132),fill=(15,23,42));text(d,(55,24),title,48,True,(255,255,255));text(d,(58,86),sub,25,False,(203,213,225))
 d.rounded_rectangle((2180,28,2345,96),18,fill=(37,99,235));text(d,(2212,42),page,32,True,(255,255,255))
 return im,d
def save(im,name):im.save(OUT/name);print(name,im.size)

# PAGE 1 BEFORE
im,d=canvas('이전 설계 — 왜 안 됐나','조건을 안 읽어도 점수가 유지되는 shortcut 구조 · 전체 화면 재생성','1 / 4')
iso(d,60,210,390,250,'입력','어안 RGB 4대 190°\n깊이 센서\n카메라 자세·시간\n진단 정보(일부)',C['cyan'])
iso(d,560,210,430,250,'강한 바탕 화면','기하 투영 / atlas / 4DGS\n이전 생성 화면\n관측 영역까지 포함\n→ 답 대부분 제공',C['orange'])
iso(d,1100,210,430,250,'조건 순차 추가','하나씩 얹기\n채널 concat 중심\n전용 인코더 부족\n조건끼리 같은 통로 간섭',C['purple'])
iso(d,1640,210,430,250,'위치 약한 어댑터','patch xy·ray·pose 약함\natlas→출력 변환을\ncross-attention에 맡김\n주입 강도 미측정',C['pink'])
iso(d,840,620,720,270,'생성기 — 전체 화면 재생성','관측·미관측·ego를 한꺼번에 다시 그림\n이전 화면도 adapter/shortcut으로 섞임\n층 주입 ON/OFF·조건별 통로 분리 없음\n학습 prev GT ≠ 추론 자기 생성 화면',C['red'],34,26)
for a,b in [((455,335),(550,335)),((995,335),(1090,335)),((1535,335),(1630,335))]:arrow(d,a,b)
arrow(d,(1855,470),(1450,610),C['pink'])
arrow(d,(775,390),(900,610),C['orange'],13)
text(d,(650,500),'shortcut 우회',24,True,C['orange'])
iso(d,60,1040,700,330,'측정 증거','remove / far-shuffle ≈ fusion 또는 더 높음\nattention entropy ≈0.995 (거의 균일)\ngeometry cosine ≈0.999 (토큰 구분 붕괴)\ngeometry gradient ≈ raw의 1/30\n주입 RMS / hidden RMS 미기록',C['red'],32,25)
iso(d,850,1040,700,330,'구조 문제','① 바탕 화면이 정답 대부분 제공\n② 조건 위치를 attention이 찾아야 함\n③ raw·geometry·시간·진단 채널 간섭\n④ 인접 프레임 shuffle이 너무 비슷함\n⑤ cache 해상도·데이터·ray/pose 손실',C['amber'],32,25)
iso(d,1640,1040,700,330,'결론','생성기 성능만의 문제가 아님\n“입력을 읽지 않아도 되는 구조”가 핵심\n→ 관측 고정 + 구멍만 생성\n→ 조건별 전용 통로 + 위치 명시\n→ remove/far-shuffle로 강제 검증',C['green'],32,25)
text(d,(60,1480),'판정: fusion이 remove와 far-shuffle을 모두 이기지 못하면 입력 사용 증거 없음 · 점수만으로 채택 금지',30,True,C['red'])
save(im,'complete_before_3d_flow.png')

# PAGE 2 AFTER FLOW
im,d=canvas('보강된 설계 — 전체 입체 플로우','병렬 전용 인코더 → Spatial Adapter → 조건 분리 주입 → 관측 고정·구멍만 생성','2 / 4')
lanes=[
 ('RAW 어안 RGB','원본 어안 RGB\nDINOv2 token + RGB CNN\n전용 인코더',C['blue']),
 ('GEOMETRY','깊이 투영 RGB latent\n관측/구멍 마스크·거리\n출력 화면 정렬',C['green']),
 ('POSE · 시간','카메라 위치·자세·ray\nΔt·ego-motion·yaw sin/cos\n전역 token',C['purple']),
 ('진단 ★','semantic·map·waypoint\ninstance·actor box·LiDAR\n전용 인코더 · 진단 arm만',C['amber'])]
for i,(t,b,c) in enumerate(lanes):
 y=190+i*205;iso(d,55,y,470,165,t,b,c,29,22,14);arrow(d,(535,y+82),(650,565),c,6)
iso(d,665,365,560,420,'Spatial Adapter + register','모든 token: patch xy · camera ray\ncamera position/pose · 시간 · modality\n후방 yaw sin/cos · 출력 정렬\nregister token으로 경계·구멍 artifact 흡수\nbranch dropout · far-shuffle contrast',C['cyan'],34,25)
iso(d,1340,250,500,360,'생성기 층 주입','층 주입 ON / OFF 둘 다 필수\n(생성이 조금이라도 있으면)\nearly/middle/late 반복 주입\n조건 분리: geometry dense residual\nraw local/register · pose global\nadditive / FiLM / cross-attn 비교',C['pink'],34,24)
iso(d,1340,700,500,260,'이전 생성 화면','ego-motion warp + 노이즈\n생성기 시작점/hint만\nadapter로는 절대 안 넣음\n1프레임 vs 구간8 vs 구간8+최신층',C['orange'],32,24)
arrow(d,(1235,565),(1330,455),C['cyan'],8);arrow(d,(1600,695),(1600,620),C['orange'],8)
text(d,(1620,640),'시작점만',24,True,C['orange'])
iso(d,1950,330,390,430,'마스크 합성','관측 영역 고정 복사\n미관측 구멍+경계 띠만 생성\nego Model3 따로 렌더·합성\n최종: 뒤 8m · 높이 5m\n구멍/경계 지표 분리',C['green'],32,24)
arrow(d,(1845,430),(1940,500),C['green'],8)
iso(d,665,930,1175,300,'학습 압력 — 인코더가 실제로 먹히게','hard-negative / far-scene InfoNCE · branch·modality dropout · encoder bottleneck\n위치손실(차선·윤곽) · hole/boundary loss · flow consistency loss\nSelf-Forcing(자기 생성 rollout) · condition scale sweep · branch CFG 차이\n주입 RMS/hidden RMS 기록 · gate·key cosine·attention entropy 추적',C['purple'],32,24)
iso(d,55,1300,2285,205,'입력 사용 증거','fusion > remove  AND  fusion > far-shuffle 일 때만 인정 · branch별 remove/far-shuffle · pose 교란 · 관측 고정 ON/OFF · prev remove/shuffle/nowarp · 진단 제외 본선 팔 별도 판정',C['red'],32,27)
save(im,'complete_after_3d_flow.png')

# PAGE 3 CHECKLIST A
im,d=canvas('보강 전체 목록 A — 입력·인코더·어댑터','어제부터 지금까지 누적된 설계 보강을 빠짐없이 분류','3 / 4')
items=[
 ('1 전용 인코더','RGB→DINOv2/CNN\ndepth/semantic/instance→map-condition\nwaypoint/map→lane-map\nLiDAR→point-cloud\nactor box→position-token\nDINO는 RGB만 native 입력\nLoRA는 조건 융합 대체 아님',C['blue']),
 ('2 병렬 구조','순차 얹기 중단\nmodality별 병렬 encoder\nSpatial Adapter가 융합\nearly/middle/late 반복 주입\ngeometry는 증거 branch\ndominant shortcut 금지',C['cyan']),
 ('3 branch 축소','본선 raw+geometry만\ntemporal adapter 제거\n진단 branch 제거→진단 arm만\n이전 화면 adapter 금지\nraw RGB/DINO는 같은 입력이라\n추가 분리 불필요',C['green']),
 ('4 어댑터 전달','patch xy·ray·pose·시간·modality\nyaw sin/cos·출력 정렬\nbranch dropout·far-shuffle\n주입 RMS/hidden RMS\ncamera position/pose 명시\natlas 변환을 attention에 안 맡김',C['purple']),
 ('5 geometry 진단 통과','base RGB + xy embedding\nLayerNorm + token centering\nfar-scene InfoNCE 0.5만\naux 재구성 손실 제외\ncosine 0.550·gradient ratio 0.555\nshuffle gap 0.0572 L1',C['teal']),
 ('6 본학습 전 진단','correct vs far-shuffle cosine\nbranch gradient·attention entropy\n8장면 overfit probe\n조건 바뀌면 재측정\ncosine≤0.95·gradient 0.2~5.0\nentropy≤0.95·overfit≥30%',C['amber']),
 ('7 조건 통로 분리','geometry dense residual/additive\nraw local/register\npose·시간 global token\nprev 시작점+confidence mask\n진단 semantic/instance/box 분리\n같은 채널 간섭 제거',C['pink']),
 ('8 register·분리 주입','register token\nWanDrive식 조건 분리\n구조 조건은 중간층 중심\n통합 vs 분리 A/B\nregister remove/shuffle\n조건별 remove/far-shuffle',C['orange'])]
for i,(t,b,c) in enumerate(items):
 x=55+(i%4)*580;y=190+(i//4)*560;iso(d,x,y,520,470,t,b,c,32,25)
text(d,(55,1400),'원칙: 도구 native 입력/출력을 제대로 사용 · DA3 모양에 강제 금지 · 조건 맞춘 동등 튜닝 · 채널 concat은 대조군만',30,True,C['ink'])
save(im,'complete_reinforcement_a.png')

# PAGE 4 CHECKLIST B
im,d=canvas('보강 전체 목록 B — 생성·학습·판정·운영','생성 범위, 이전 화면, 부품, 해상도, 게이트까지 전부','4 / 4')
items=[
 ('9 관측/미관측 분리','관측 고정 복사\n구멍+경계 띠만 생성\nhole-only loss\n구멍/경계 SSIM·edge 분리\ngeometry=관측+구멍/경계\n관측 고정 ON/OFF 대조',C['green']),
 ('10 ego 분리','ego Model3 따로 렌더·합성\n생성기는 주변만\nego 영역 학습 가중치 0\nB/C/E 공통 규칙\nknown car blur 금지\nC 개선 사유로 확인',C['blue']),
 ('11 층 주입 ON/OFF','생성 조금이라도 있으면 필수\n같은 조건에서 ON/OFF 비교\n최신 특징 층 주입 별도 비교\n대표15/표시50·사진/영상\nremove/far-shuffle 증거 동반\n실행 중 arm은 중단 안 함',C['pink']),
 ('12 이전 화면','warp+노이즈 시작점만\n1 vs 구간8 vs 구간8+최신층\nprev remove/shuffle/nowarp\nSelf-Forcing 노출편향 방지\nadapter 경로 금지\nsigma 축 비교',C['orange']),
 ('13 부품','backward warp+BCC\nflow-guided loss\nRoboGeo pose 교란\nstatic/dynamic·SVME\nKeep/Erase/Write residual\ncamera dropout·hard-shuffle',C['purple']),
 ('14 학습 보강','hard-negative contrastive\nasymmetric branch dropout\nsharper target map·long-tail\n위치손실·lane loss·GradNorm 검토\nencoder bottleneck·pretraining\ndynamic masking·data 확장',C['cyan']),
 ('15 해상도·서버','1920 축별 표기\n생성 축소 필요하면 서브 배정\n메인 768→측정 실패 시 512\n서브 VRAM 30% 규칙\natlas 범위/해상도 분리\nlatency는 별도 할일',C['amber']),
 ('16 판정 게이트','ΔSSIM ≥ +0.01\nedge retention ≥80%·coverage≥0.85\n표시50 하락 없음·사진 확인\nblur로 산 점수 기각\nPSNR·color·speed·조건 표기\n대표15·표시50·맑음9',C['red'])]
for i,(t,b,c) in enumerate(items):
 x=55+(i%4)*580;y=190+(i//4)*520;iso(d,x,y,520,430,t,b,c,32,25)
iso(d,55,1290,2285,215,'적용 범위','T2·O3·G3·F3·V3·V4·W2·U2·X2·Y2·B2·C2·E3 미관측 분리판과 Y/Z/AA/AB/AC/AD/AE 및 기존안 보강 큐에 공통 적용 · 진단 정보는 진단 arm 전용, 본선 채택 근거 아님 · 최고 점수안의 이미지/영상/설계로 관리',C['teal'],32,26)
save(im,'complete_reinforcement_b.png')
