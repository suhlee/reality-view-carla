from PIL import Image, ImageDraw, ImageFont
import subprocess, os, math

W,H=1920,1080
FPS=30
OUT=os.path.expanduser('~/workspace/projects/reality-view-carla/results/2026-12-31_ranking_history_video/ranking_history_A_to_now_features.mp4')
REG='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOLD='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
def F(s,b=False): return ImageFont.truetype(BOLD if b else REG,s)
NAVY=(15,38,76); BG=(243,246,251); INK=(22,32,48); MUT=(84,98,118); LINE=(205,216,230)
GREEN=(31,145,83); BLUE=(38,112,178); ORANGE=(205,116,35); RED=(190,45,45); GOLD=(245,197,66)
COLORS={'기하':BLUE,'생성':ORANGE,'기하+생성':GREEN}

# Addition order: A first (part, no SSIM), then scored alternatives in the order
# they joined the alphabet/line-up. Score = best representative-15 SSIM in the
# 2026-12-31 alphabet ranking (one row per label; O!=O2, T!=T-G, F!=F2, V!=V2).
items=[
 ('B',0.4676,'생성','윤곽 조건 → SDXL로 화면 생성'),
 ('C',0.4995,'생성','조건 인코더 특징 → SDXL 전체 생성'),
 ('D',0.4144,'생성','정답 의미 라벨 조건 → 생성 (진단)'),
 ('E',0.4839,'생성','B 윤곽 틀 + C 조건 인코더 결합'),
 ('F',0.6314,'기하+생성','관측은 기하 고정, 빈곳만 생성 채움'),
 ('F2',0.6230,'기하+생성','이전 화면 warp 힌트 + 현재 기하'),
 ('G',0.6778,'기하','점구름 → Gaussian 점 → 렌더'),
 ('H',0.6423,'기하+생성','장면마다 최적화하는 4D Gaussian'),
 ('L',0.6432,'기하+생성','GoForward 계열 외부 방법 적용'),
 ('N',0.5557,'기하','카메라 rig SLAM으로 지도 추정·렌더'),
 ('O',0.6776,'기하','메시+텍스처 만들어 렌더, 생성 없음'),
 ('O2',0.6864,'기하+생성','O 기하 화면을 FLUX가 2D 보정'),
 ('T',0.7285,'기하+생성','지도판 빈칸만 생성 → 3D 렌더'),
 ('T-G',0.6751,'기하+생성','지도판 빈곳에 Gaussian 점 생성'),
 ('U',0.5975,'생성','인코더 특징 조건으로 전체 생성'),
 ('V',0.6802,'기하+생성','병렬 인코더+Adapter 융합 probe'),
 ('V2',0.6802,'기하+생성','V + 이전 화면 노이즈 되먹임'),
 ('VGGT',0.5787,'기하','VGGT가 기하 추정 → 렌더'),
 ('Instant NuRec',0.5150,'기하+생성','Gaussian 장면 재구성 → 렌더'),
]
by={x[0]:x for x in items}

def ranked(names):
    return sorted(names, key=lambda n:-by[n][1])

# Build states: list of (added_name or None, ranked_names, prev_rank dict)
states=[]
cur=[]
for name,score,cls,desc in items:
    prev={n:i+1 for i,n in enumerate(ranked(cur))}
    cur=cur+[name]
    states.append((name, ranked(cur), prev))

TOP=142; ROWH=38; GAP=4
def row_y(rank_idx): return TOP+rank_idx*(ROWH+GAP)

def ease(t): return 1-(1-t)**3

def draw_frame(added, order, prev_rank, t, phase_label):
    img=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(img,'RGBA')
    d.rectangle([0,0,W,118],fill=NAVY)
    d.text((44,20),'A부터 지금까지 — 대안 순위 변화',font=F(46,True),fill='white')
    d.text((46,76),'대표15 SSIM 최고값 기준 · 오른쪽은 각 안의 설계 특징 · O≠O2, T≠T-G, F≠F2, V≠V2',font=F(24),fill=(205,220,240))
    # phase banner right
    tw=d.textlength(phase_label,font=F(27,True))
    d.rounded_rectangle([W-56-tw-36,28,W-40,88],radius=16,fill=(255,255,255,38),outline=(255,255,255,90),width=1)
    d.text((W-56-tw-18,42),phase_label,font=F(27,True),fill='white')
    # A chip (part, unranked)
    d.rounded_rectangle([44,128,760,168],radius=12,fill=(226,232,242),outline=LINE,width=1)
    d.text((62,136),'A · 부품 (의미 특징 BEV, IoU 0.536) · SSIM 순위 없음',font=F(22,True),fill=MUT)
    d.text((1075,136),'설계 특징 — 뭘 어떻게 하나',font=F(22,True),fill=MUT)
    d.text((1500,136),'▲ 상승  ▼ 하락  NEW 새 대안',font=F(22,True),fill=MUT)
    # gridlines for score axis
    x0,x1=500,940
    for s in [0.4,0.5,0.6,0.7]:
        gx=x0+(x1-x0)*(s/0.78)
        d.line([gx,TOP+34,gx,H-64],fill=(220,228,240),width=1)
        d.text((gx-24,H-56),f'{s:.1f}',font=F(20),fill=MUT)
    d.text((x0,H-56),'SSIM',font=F(20,True),fill=MUT)
    e=ease(max(0,min(1,t)))
    # draw in reverse so moving/new rows end on top
    draw_order=list(reversed(order))
    for name in draw_order:
        score,cls,desc=by[name][1],by[name][2],by[name][3]
        new_rank=order.index(name)+1
        y_new=row_y(new_rank-1)+34
        if name==added:
            # slide in from right + fade
            y=y_new
            xoff=int((1-e)*520)
            alpha=int(60+195*e)
        elif name in prev_rank:
            y_old=row_y(prev_rank[name]-1)+34
            y=y_old+(y_new-y_old)*e
            xoff=0; alpha=255
        else:
            y=y_new; xoff=0; alpha=255
        y=int(round(y))
        is_new=(name==added)
        fill=(255,244,204,alpha) if new_rank==1 else (255,255,255,alpha)
        if is_new: fill=(219,234,254,alpha)
        d.rounded_rectangle([44+xoff,y,W-44+xoff,y+ROWH],radius=10,fill=fill,outline=(LINE[0],LINE[1],LINE[2],alpha),width=2 if is_new else 1)
        # rank
        d.text((64+xoff,y+5),str(new_rank),font=F(26,True),fill=INK+(alpha,))
        # name
        nf=F(27,True) if len(name)<=4 else F(21,True)
        d.text((140+xoff,y+(4 if len(name)<=4 else 7)),name,font=nf,fill=NAVY+(alpha,))
        # class pill
        c=COLORS[cls]
        d.rounded_rectangle([300+xoff,y+6,440+xoff,y+32],radius=13,fill=c+(alpha,))
        tw=d.textlength(cls,font=F(19,True)); d.text((370-tw/2+xoff,y+8),cls,font=F(19,True),fill=(255,255,255,alpha))
        # bar (grows for new item)
        frac=score/0.78
        if is_new: frac*=e
        bx1=max(x0+18,x0+(x1-x0)*frac)
        d.rounded_rectangle([x0+xoff,y+9,bx1+xoff,y+29],radius=8,fill=c+(alpha,))
        d.text((bx1+14+xoff,y+5),f'{score:.4f}',font=F(24,True),fill=RED+(alpha,))
        d.text((1075+xoff,y+7),desc,font=F(21),fill=INK+(alpha,))
        # change badge
        if is_new:
            label='NEW'; col=(37,99,235)
        elif name in prev_rank:
            diff=prev_rank[name]-new_rank
            if diff>0: label=f'▲{diff}'; col=GREEN
            elif diff<0: label=f'▼{-diff}'; col=RED
            else: label='—'; col=MUT
        else:
            label=''; col=MUT
        if label:
            d.text((1780+xoff,y+5),label,font=F(24,True),fill=col+(alpha,))
        # desc small, only when row is settled enough / always at right under badge area is crowded; put desc after score if fits
    # footer note
    d.text((44,H-34),'주의: 해상도·GT·학습조건이 다른 점수는 같은 잣대가 아닙니다. T oracle(정답 제공·진단 상한)은 채택 후보가 아니어서 제외했습니다.',font=F(20),fill=MUT)
    return img

def gen_frames():
  # Intro: A only
  for i in range(int(1.4*FPS)):
    img=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(img)
    d.rectangle([0,0,W,118],fill=NAVY)
    d.text((44,20),'A부터 지금까지 — 대안 순위 변화',font=F(46,True),fill='white')
    d.text((46,76),'새 대안이 추가될 때마다 순위가 올라가고 내려갑니다',font=F(24),fill=(205,220,240))
    d.rounded_rectangle([360,360,1560,640],radius=28,fill='white',outline=LINE,width=2)
    d.text((460,420),'A',font=F(110,True),fill=NAVY)
    d.text((640,440),'의미 특징 BEV 부품',font=F(44,True),fill=INK)
    d.text((640,505),'IoU 0.536 · 최종 화면을 만드는 대안이 아니라 부품이라 SSIM 순위 없음',font=F(27),fill=MUT)
    d.text((640,555),'여기서 B부터 하나씩 추가됩니다 →',font=F(27,True),fill=GREEN)
    yield img

  for added,order,prev in states:
    label=f'{added} 추가 · {len(order)}개 순위'
    for i in range(int(0.9*FPS)):
        yield draw_frame(added,order,prev,i/(0.9*FPS),label)
    for i in range(int(0.65*FPS)):
        yield draw_frame(added,order,prev,1.0,label)

  final_added,final_order,final_prev=states[-1]
  for i in range(int(3.0*FPS)):
    img=draw_frame(None,final_order,{n:i+1 for i,n in enumerate(final_order)},1.0,'최종 순위 · 2026-12-31')
    d=ImageDraw.Draw(img,'RGBA')
    d.rounded_rectangle([44,128,1040,168],radius=12,fill=(255,244,204),outline=GOLD,width=2)
    d.text((62,136),'최종 1위 T 0.7285 · 2위 O2 0.6864 · 3위 V 0.6802 · 4위 V2 0.6802',font=F(23,True),fill=INK)
    yield img

n=0
cmd=['ffmpeg','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-',
     '-an','-c:v','libx264','-pix_fmt','yuv420p','-profile:v','high','-crf','18','-preset','medium',
     '-movflags','+faststart',OUT]
p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
for fr in gen_frames():
    p.stdin.write(fr.tobytes()); n+=1
print('frames',n,'seconds',n/FPS)
p.stdin.close(); err=p.stderr.read().decode(); p.wait()
print('ffmpeg rc',p.returncode)
if p.returncode: print(err[-3000:])
print(OUT,os.path.getsize(OUT))
