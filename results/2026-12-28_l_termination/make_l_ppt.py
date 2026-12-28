#!/usr/bin/env python3
"""L안 종료 판정 PPT (B안 종료와 같은 다크 스타일, 서버명 없음)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = os.path.expanduser("~/workspace/projects/reality-view-carla/results")
OUT = os.path.join(ROOT, "2026-12-28_l_termination")
BOUND = os.path.join(ROOT, "2026-12-28_sub2_l_bound")
DENS = os.path.join(ROOT, "2026-12-28_sub2_l_density_render")
HIRES = os.path.join(ROOT, "2026-12-28_sub2_l_bound_hires")
os.makedirs(OUT, exist_ok=True)

_fp = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.family"] = _fp.get_name()
plt.rcParams["font.sans-serif"] = [_fp.get_name()]
plt.rcParams["axes.unicode_minus"] = False
FONT = "Noto Sans CJK KR"

BG = RGBColor(0x0E,0x16,0x26); CARD = RGBColor(0x1A,0x27,0x3D)
WHITE = RGBColor(0xF2,0xF5,0xFA); MUTED = RGBColor(0xA9,0xB8,0xCC)
CYAN = RGBColor(0x38,0xBD,0xF8); ORANGE = RGBColor(0xFB,0x92,0x3C)
GREEN = RGBColor(0x34,0xD3,0x99); RED = RGBColor(0xF8,0x71,0x71)
YELLOW = RGBColor(0xFB,0xBF,0x24)

# ---- 차트 ----
def chart_arms():
    labels = ["본체\n(body)","G 대조\n자유 오프셋","L 접선만\n(l_tan)","L 0.25배\n(l_tight)","L 광선만\n(l_ray)","L 앵커\n(l_anchor)","L 크기·투명도\n고정"]
    vals = [0.6222,0.6273,0.6260,0.6247,0.6188,0.6181,0.6180]
    colors = ["#64748B","#34D399","#38BDF8","#7DD3FC","#F87171","#F87171","#FB923C"]
    fig, ax = plt.subplots(figsize=(11,4.6), dpi=200)
    fig.patch.set_facecolor("#0E1626"); ax.set_facecolor("#0E1626")
    bars = ax.bar(labels, vals, color=colors, width=0.62)
    ax.set_ylim(0.60,0.635); ax.set_ylabel("대표15 SSIM (1이 만점)", color="#A9B8CC")
    ax.tick_params(colors="#F2F5FA", labelsize=10)
    for sp in ax.spines.values(): sp.set_color("#334155")
    ax.grid(axis="y", color="#1E293B")
    for b,v in zip(bars,vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.0007, f"{v:.4f}", ha="center", color="#F2F5FA", fontsize=10, fontweight="bold")
    ax.set_title("구속을 강하게 할수록 단조롭게 나빠진다", color="#F2F5FA", fontsize=14, fontweight="bold")
    plt.tight_layout(); p=os.path.join(OUT,"chart_arms.png"); plt.savefig(p, facecolor=fig.get_facecolor()); plt.close(); return p

def chart_density():
    labels=["대표15","맑음9","비6","표시50","검증29"]
    dens=[0.0042,0.0008,0.0094,0.0015,0.0020]
    rend=[0.0004,0.0009,-0.0002,0.0020,0.0011]
    x=range(len(labels)); w=0.36
    fig, ax = plt.subplots(figsize=(10,4.4), dpi=200)
    fig.patch.set_facecolor("#0E1626"); ax.set_facecolor("#0E1626")
    ax.bar([i-w/2 for i in x], dens, width=w, color="#38BDF8", label="밀도 cap150k 재학습")
    ax.bar([i+w/2 for i in x], rend, width=w, color="#FB923C", label="렌더 추론 1024")
    ax.axhline(0.01, color="#F87171", linestyle="--", label="채택 게이트 +0.01")
    ax.axhline(0, color="#64748B")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels)
    ax.set_ylabel("기준 대비 SSIM 차이", color="#A9B8CC"); ax.set_ylim(-0.002,0.013)
    ax.tick_params(colors="#F2F5FA", labelsize=11)
    for sp in ax.spines.values(): sp.set_color("#334155")
    ax.grid(axis="y", color="#1E293B")
    ax.legend(facecolor="#1A273D", labelcolor="#F2F5FA", fontsize=10)
    ax.set_title("밀도는 비에서만, 렌더는 아주 조금", color="#F2F5FA", fontsize=14, fontweight="bold")
    plt.tight_layout(); p=os.path.join(OUT,"chart_density_render.png"); plt.savefig(p, facecolor=fig.get_facecolor()); plt.close(); return p

def chart_hires():
    labels=["본체","G 대조\n자유","L 접선만","L 0.25배","L 광선만","L 앵커"]
    v720=[0.6222,0.6273,0.6260,0.6247,0.6188,0.6181]
    v1080=[0.6315,0.6438,0.6432,0.6413,0.6324,0.6305]
    x=range(len(labels)); w=0.36
    fig, ax = plt.subplots(figsize=(10,4.4), dpi=200)
    fig.patch.set_facecolor("#0E1626"); ax.set_facecolor("#0E1626")
    b1=ax.bar([i-w/2 for i in x], v720, width=w, color="#64748B", label="1280×720 / 깊이 640×360")
    b2=ax.bar([i+w/2 for i in x], v1080, width=w, color="#38BDF8", label="1920×1080 / 깊이 960×540")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels)
    ax.set_ylim(0.605,0.655); ax.set_ylabel("대표15 SSIM (1이 만점)", color="#A9B8CC")
    ax.tick_params(colors="#F2F5FA", labelsize=11)
    for sp in ax.spines.values(): sp.set_color("#334155")
    ax.grid(axis="y", color="#1E293B")
    ax.legend(facecolor="#1A273D", labelcolor="#F2F5FA", fontsize=10, loc="lower left")
    for bars in (b1,b2):
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.001, f"{b.get_height():.4f}", ha="center", color="#F2F5FA", fontsize=8.5, rotation=90)
    ax.set_title("해상도를 올려도 순서는 그대로: G 자유 > L 접선만", color="#F2F5FA", fontsize=14, fontweight="bold")
    plt.tight_layout(); p=os.path.join(OUT,"chart_hires.png"); plt.savefig(p, facecolor=fig.get_facecolor()); plt.close(); return p

CH1, CH2, CH3 = chart_arms(), chart_density(), chart_hires()

prs = Presentation(); prs.slide_width=Inches(13.333); prs.slide_height=Inches(7.5)
BLANK = prs.slide_layouts[6]; W,H=13.333,7.5; pageno=[0]

def slide(title=None, kicker=None):
    pageno[0]+=1
    s=prs.slides.add_slide(BLANK)
    bg=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,0,0,prs.slide_width,prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb=BG; bg.line.fill.background(); bg.shadow.inherit=False
    if kicker:
        tb=s.shapes.add_textbox(Inches(0.6),Inches(0.3),Inches(12),Inches(0.4))
        p=tb.text_frame.paragraphs[0]; p.text=kicker
        p.font.size=Pt(13); p.font.color.rgb=CYAN; p.font.name=FONT; p.font.bold=True
    if title:
        tb=s.shapes.add_textbox(Inches(0.6),Inches(0.66),Inches(12.1),Inches(0.85))
        tf=tb.text_frame; tf.word_wrap=True; p=tf.paragraphs[0]; p.text=title
        p.font.size=Pt(31); p.font.color.rgb=WHITE; p.font.name=FONT; p.font.bold=True
    tb=s.shapes.add_textbox(Inches(0.6),Inches(7.08),Inches(11),Inches(0.3))
    p=tb.text_frame.paragraphs[0]
    p.text="리얼리티뷰 · 깊이센서 조건 (어안 4대 + 깊이센서, 의미 정답 없음) · SSIM은 정답 화면과 닮은 정도 (1이 만점)"
    p.font.size=Pt(10.5); p.font.color.rgb=MUTED; p.font.name=FONT
    tb=s.shapes.add_textbox(Inches(12.3),Inches(7.08),Inches(0.5),Inches(0.3))
    p=tb.text_frame.paragraphs[0]; p.text=str(pageno[0]); p.alignment=PP_ALIGN.RIGHT
    p.font.size=Pt(11); p.font.color.rgb=MUTED; p.font.name=FONT
    return s

def text(s,x,y,w,h,body,size=17,color=WHITE,bold=False,align=PP_ALIGN.LEFT,spacing=1.18):
    tb=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)); tf=tb.text_frame; tf.word_wrap=True
    for i,ln in enumerate(body.split("\n")):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        # **bold** 처리
        parts=ln.split("**")
        for j,part in enumerate(parts):
            if not part: continue
            r=p.add_run(); r.text=part; r.font.size=Pt(size); r.font.name=FONT
            r.font.bold=bold or (j%2==1); r.font.color.rgb=CYAN if j%2==1 else color
        p.alignment=align; p.line_spacing=spacing; p.space_after=Pt(5)
    return tb

def card(s,x,y,w,h,fill=CARD):
    sh=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb=fill; sh.line.fill.background(); sh.shadow.inherit=False
    return sh

def pic(s,path,x,y,w=None,h=None):
    if not os.path.exists(path): return
    iw,ih=Image.open(path).size; ar=iw/ih
    if w and not h: h=w/ar
    if h and not w: w=h*ar
    if w and h:
        # contain
        if w/h>ar: w=h*ar
        else: h=w/ar
    s.shapes.add_picture(path,Inches(x),Inches(y),Inches(w),Inches(h))

def table(s,rows,x,y,w,colw=None,size=13,rowh=0.42):
    n,m=len(rows),len(rows[0])
    shp=s.shapes.add_table(n,m,Inches(x),Inches(y),Inches(w),Inches(rowh*n)); t=shp.table
    if colw:
        for i,cw in enumerate(colw): t.columns[i].width=Inches(cw)
    for i,row in enumerate(rows):
        t.rows[i].height=Inches(rowh)
        for j,val in enumerate(row):
            c=t.cell(i,j); c.text=""; c.vertical_anchor=MSO_ANCHOR.MIDDLE
            c.margin_left=Inches(0.08); c.margin_right=Inches(0.05)
            c.fill.solid(); c.fill.fore_color.rgb=RGBColor(0x1E,0x3A,0x5F) if i==0 else CARD
            p=c.text_frame.paragraphs[0]; r=p.add_run(); r.text=str(val)
            r.font.size=Pt(size); r.font.name=FONT; r.font.bold=(i==0)
            r.font.color.rgb=CYAN if i==0 else WHITE
            p.alignment=PP_ALIGN.LEFT if j==0 else PP_ALIGN.CENTER
    return shp

# 1 표지
s=slide()
text(s,0.7,1.15,12,0.5,"리얼리티뷰 깊이센서 재실험 · 대안 L",size=16,color=CYAN,bold=True)
text(s,0.7,1.75,12.2,1.6,"L안 종료 판정\n깊이 구속 가우시안 (GoForward식)",size=44,bold=True,spacing=1.1)
text(s,0.7,3.75,12,1.2,"깊이 점에 가우시안을 묶어도 자유 오프셋(G 대조)을 이기지 못했다.\n밀도·렌더·카메라/깊이 해상도를 올려도 구속 효과는 살아나지 않았다.",size=20,color=MUTED)
for i,(lab,val,col) in enumerate([("L 최고 (접선만)","0.6260",CYAN),("G 대조 (자유)","0.6273",GREEN),("본체","0.6222",MUTED),("판정","종료",RED)]):
    x=0.7+i*3.05; card(s,x,5.25,2.8,1.25)
    text(s,x+0.25,5.42,2.3,0.35,lab,size=13,color=MUTED)
    text(s,x+0.25,5.78,2.3,0.55,val,size=28,color=col,bold=True)
text(s,0.7,6.75,12,0.35,"2026-12-28 최종본 · 위 카드는 1280×720 1차, 최종 해상도 확인(1920×1080) 포함 · 동영상·이미지·원본 보고서 동봉",size=13,color=MUTED)

# 2 L안이 뭐야
s=slide("L안은 G안에 ‘구속’을 더한 것이다","정의")
text(s,0.6,1.65,7.4,4.8,
"• **G안**: 어안 4대 + 깊이 → 점구름(3D 점 무리) → 헤드(점마다 가우시안 덩어리의 크기·투명도·색·위치 이동을 정하는 작은 신경망) → 3DGS 렌더(덩어리를 화면에 그리기) → 자차 합성\n"
"• **L안**: 여기에 **깊이 구속**을 추가. 가우시안이 깊이센서가 잰 점에서 멀리 벗어나지 못하게 묶는다\n"
"• 위치 이동(오프셋)을 **광선 방향**(깊이 거리 방향)과 **접선 방향**(표면을 따라 옆으로)으로 나눠 각각 허용량을 조절\n"
"• 기대: 점이 제자리를 벗어나 생기는 번짐·스머징이 줄어든다",size=17)
card(s,8.35,1.65,4.35,4.9)
text(s,8.65,1.9,3.8,4.4,"왜 해볼 만했나\n\n• 추정 깊이에서는 점 위치 오차가 커서 구속이 도움이 될 수 있다 (GoForward 계열의 전제)\n\n• 우리 조건은 **깊이센서 실측 깊이**라 오차가 이미 작다\n\n• 그래서 ‘묶을 이탈이 있는가’ 자체가 검증 질문이었다",size=16)

# 3 파이프라인 그림
s=slide("파이프라인과 판정 한눈에","구조")
pic(s,os.path.join(BOUND,"l_pipeline_verdict_diagram.png"),0.6,1.55,w=12.1,h=5.3)

# 4 조건
s=slide("공정 비교 조건","실험 설계")
table(s,[
["항목","내용"],
["입력","어안 4대 + 깊이센서 (깊이만, 의미 정답 없음)"],
["자차 / 시점","CARLA Tesla Model3 자산 합성 / 뒤 8m · 위 5m"],
["학습 풀","맑음 251장, 800스텝, 씨앗(무작위 초기값) 0/1/2 전부"],
["레시피","전 팔 동일: edge 손실 8 + 입력 특징 36 + 증강 + 같은 초기화"],
["평가","대표15 · 맑음9 · 비6 · 표시50(연속 영상) · 검증29 = 94장"],
["채택 게이트","본체 대비 ΔSSIM +0.01 이상 · 윤곽 유지 80% 이상 · 덮임 0.85 이상 · 사진 확인"],
],0.6,1.7,12.1,colw=[3.0,9.1],size=15,rowh=0.58)
text(s,0.6,5.95,12.1,0.9,"주의: 학습 풀이 251장이라 G 최고 후보(1,301장·카메라 1920)와 절대값 비교는 하지 않는다. 같은 풀 쌍비교 차이로만 판정한다.",size=15,color=YELLOW)

# 5 결과 차트
s=slide("결과: 구속이 강할수록 나빠진다","1차 실험 · 대표15")
pic(s,CH1,0.7,1.6,w=8.6,h=3.6)
card(s,9.6,1.6,3.1,3.6)
text(s,9.85,1.8,2.65,3.2,"읽는 법\n\n• G 대조 0.6273이 최고\n• L 최고(접선만) 0.6260, 차이 **-0.0013**\n• 씨앗 3개 모두 같은 방향\n• 윤곽·덮임은 통과, ΔSSIM만 미달",size=15)
text(s,0.6,5.45,12.1,1.3,"표시50(연속 영상 구간)에서만 G 대조와 L 접선만이 게이트를 통과했다 (+0.0165 / +0.0155). 대표15·맑음9·비6·검증29에서는 전 팔 게이트 실패.",size=17)

# 6 결과 표
s=slide("구간별 수치 (씨앗 평균 SSIM)","1차 실험")
table(s,[
["팔 (조건)","대표15","맑음9","비6","표시50","검증29"],
["본체 body","0.6222","0.6442","0.5892","0.5893","0.6645"],
["G 대조 (자유 오프셋)","0.6273","0.6490","0.5947","0.6058","0.6699"],
["L 접선만 (핵심)","0.6260","0.6488","0.5920","0.6048","0.6690"],
["L 0.25배 구속","0.6247","0.6462","0.5925","0.5996","0.6664"],
["L 광선만","0.6188","0.6376","0.5906","0.5830","0.6592"],
["L 앵커 (완전 고정)","0.6181","0.6369","0.5899","0.5809","0.6569"],
["L 접선만+크기·투명도 고정","0.6180","0.6337","0.5945","0.5836","0.6561"],
],0.6,1.7,12.1,colw=[4.1,1.6,1.6,1.6,1.6,1.6],size=15,rowh=0.52)
text(s,0.6,5.85,12.1,1.0,"크기·투명도까지 규칙값으로 고정하면 맑음9 -0.0105로 크게 무너진다. L 원정의 그 부분은 현재 헤드에서는 해롭다.",size=16,color=ORANGE)

# 7 화면 사진
s=slide("화면으로 보기: 정답 | 본체 | G 대조 | L 접선만","사진")
pic(s,os.path.join(BOUND,"contact_sheet_gt_body_g_l.jpg"),0.6,1.55,w=12.1,h=4.9)
text(s,0.6,6.55,12.1,0.4,"패널 차이는 눈으로 구분하기 어렵다. 블러는 구속으로 사라지지 않았다.",size=15,color=MUTED)

# 8 왜 실패했나
s=slide("왜 안 먹혔나","원인")
text(s,0.6,1.65,12.1,5.0,
"• **묶을 이탈이 애초에 적다**: 학습된 위치 이동 평균 **0.041m**로 허용 상한 0.15m의 27%뿐\n"
"• **깊이센서 깊이는 이미 정확**해서 광선 방향 오차가 작다. GoForward식 구속이 먹히는 조건(추정 깊이의 큰 오차)이 이 모드에는 없다\n"
"• 접선 이동은 깊이 격자 양자화(계단 오차)를 보정하는 실효 성분이라 **유지해야** 한다\n"
"• 번짐의 원인은 오프셋 자유도가 아니라 **점 밀도·크기** 쪽이다. 실제로 크기 0.8배(scale08)와 카메라 해상도 1920이 효과가 있었다\n"
"• 추론 때만 접선 구속을 걸어도 이득은 없었다 (대표15 +0.0048, 자유 대비 우위 없음)",size=18)

# 9 마지막 확인: 밀도·렌더
s=slide("마지막 확인: 밀도와 렌더를 각각 올려봤다","2차 실험 · 카메라 1920×1080 · 깊이 960×540")
pic(s,CH2,0.7,1.6,w=8.4,h=3.7)
card(s,9.4,1.6,3.3,3.7)
text(s,9.65,1.8,2.9,3.3,"결론\n\n• 밀도: 비에서만 +0.0094\n• 렌더 추론: +0.0004 수준\n• 학습 렌더 768: 오히려 악화\n• **L-G 차이 -0.0006~**\n  **-0.0003, 구속 효과 없음**",size=15)
text(s,0.6,5.55,12.1,1.2,"점구름 밀도 = 과거 프레임 점 상한 75,000 → 150,000개 재학습. 렌더 = 그리는 화면 해상도 768 → 1024. 둘 다 본체 요소로는 조금 먹지만 L 구속을 살리지는 못했다.",size=16)

# 10 밀도·렌더 사진
s=slide("밀도·렌더 화면 비교","사진")
pic(s,os.path.join(DENS,"contact_density.jpg"),0.6,1.55,w=5.95,h=4.9)
pic(s,os.path.join(DENS,"contact_render.jpg"),6.8,1.55,w=5.95,h=4.9)
text(s,0.6,6.55,12.1,0.4,"왼쪽 밀도 비교 · 오른쪽 렌더 비교. 차이는 수치로만 보이고 눈으로는 거의 구분되지 않는다.",size=15,color=MUTED)

# 11 최종 확인: 카메라·깊이 해상도 상향
s=slide("최종 확인: 카메라·깊이 해상도를 올려도 구속은 안 산다","3차 실험 · RGB 1280×720→1920×1080 · 깊이 640×360→960×540")
pic(s,CH3,0.7,1.6,w=8.4,h=3.7)
card(s,9.4,1.6,3.3,3.7)
text(s,9.65,1.8,2.9,3.3,"결론\n\n• L 접선만 **0.6432** (+0.0117)\n• G 대조 **0.6438** (+0.0123)\n• 차이 **-0.0006**\n• 둘 다 게이트 통과,\n  이득은 점이 많아진 덕",size=15)
text(s,0.6,5.55,12.1,1.2,"바뀐 것은 해상도뿐이다: 같은 프레임(학습 맑음 251장·검증 29장), 같은 팔 5종 × 씨앗 3개, 800스텝, edge8 + 입력 특징 36 + 증강 + 학습률 1e-3→1e-4, 본체 가중치 초기화. 본체만으로 +0.0093(0.6222→0.6315), 헤드 재학습 시 +0.0165~+0.0171.",size=16)

# 12 최종 해상도 수치·사진
s=slide("최종 해상도 화면: 정답 | 본체 | G 대조 | L 접선만","사진 · 1920×1080")
pic(s,os.path.join(HIRES,"contact_sheet_gt_body_g_l.jpg"),0.6,1.55,h=4.9)
card(s,6.4,1.55,6.3,4.9)
text(s,6.7,1.8,5.8,4.4,"구간별 L-G 차이 (대표15 -0.0006)\n\n• 맑음9 **+0.0011** · 비6 **-0.0032**\n• 표시50 **+0.0004** · 검증29 **0.0000**\n\n• 강한 구속(광선만 0.6324·앵커 0.6305)은 맑음에서 본체(0.6553)보다 나쁘다\n• 경계 F1: 본체 0.2434, G 0.2613, L 0.2614로 동률\n• 학습 이동 평균 0.043m로 720(0.041m)과 비슷하게 작다\n\n**묶을 이탈이 없다는 해석이 최종 확인됐다.**",size=16)
text(s,0.6,6.55,12.1,0.4,"왼쪽 사진 열 순서: 정답 | 본체 | G 대조 | L 접선만. 패널 차이는 눈으로 구분하기 어렵다.",size=15,color=MUTED)

# 13 남는 가치 / 동영상 안내
s=slide("남는 가치와 동영상","기록")
text(s,0.6,1.65,7.6,5.0,
"• **밀도 cap150k 재학습**은 비 운용 후보로 남는다 (비6 +0.0094, 전 구간 양수). 맑음 이득은 +0.0008뿐이라 상시 적용보다 비 감지 시 전환이 맞다\n"
"• 렌더 추론 1024는 표시 해상도가 정해지면 켜면 된다. 지금 켤 이유는 약하다\n"
"• **카메라 1920×1080·깊이 960×540 상향 자체는 효과 있음** (본체 +0.0093). 구속이 아니라 G 본선에 반영할 가치다. 단 단계 합 300→1,026ms/프레임으로 느려진다\n"
"• L 자체의 남은 가치는 없다. 카메라별 실제 원점·거리 비례 허용 같은 후속도 기대 이득 +0.001 수준이라 우선순위 낮음\n"
"• 원본 어안 모드(추정 깊이)에서는 다를 수 있으나 이번 범위 밖",size=17)
card(s,8.55,1.65,4.15,4.9)
text(s,8.85,1.9,3.6,4.4,"동봉 동영상\n(GT | 결과 2분할)\n\n• 상황 5개: 비·흐림·노을·폭우·맑음\n• L 접선만 표시50\n• G 대조 표시50 (비교용)\n• 밀도 cap150k 재학습\n• 렌더 1024 / 학습768\n• 최종 해상도 L·G (hires)\n\n전부 H.264 1024×288\n10fps 재생 규격",size=14)

# 14 최종 판정
s=slide("최종 판정: L안 종료","결론")
text(s,0.6,1.7,12.1,3.6,
"• 가장 좋은 L(접선만)조차 자유 오프셋 G 대조를 이기지 못했다: 720에서 **0.6260 vs 0.6273**, 최종 1080 확인에서도 **0.6432 vs 0.6438**\n"
"• 구속을 강하게 할수록 단조롭게 나빠지고, 밀도·렌더·카메라/깊이 해상도를 올려도 구속 효과는 0 근처에서 움직이지 않는다\n"
"• 원인은 명확하다: **깊이센서 깊이가 이미 정확해 묶을 이탈이 없다**\n"
"• 다음은 G 본선(데이터 확장 + 카메라 1920 + alpha0 헤드)과 O안 메시 상한 측정에 집중한다",size=19)
card(s,0.6,5.35,12.1,1.25,fill=RGBColor(0x3B,0x1D,0x1D))
text(s,0.95,5.6,11.4,0.9,"재개 조건: 추정 깊이 모드로 돌아가거나, 점 위치 오차가 실제로 큰 조건이 생길 때만 다시 본다.",size=17,color=RED,bold=True)

out=os.path.join(OUT,"l-summary.pptx"); prs.save(out); print(out, len(prs.slides.__iter__.__self__._sldIdLst))
