#!/usr/bin/env python3
"""E안 기각 판정 PPT + 차트 + 한 장 요약 그림 (다크 스타일, 서버명 없음)."""
import os, sys
ROOT = os.path.expanduser("~/workspace/projects/reality-view-carla/results")
OUT = os.path.join(ROOT, "2026-12-30_e_termination")

if "--charts" in sys.argv:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    _fp = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams["font.family"] = _fp.get_name(); plt.rcParams["axes.unicode_minus"] = False
    def bar(fname, labels, vals, title, lines, ylim=(0.40,0.72)):
        fig, ax = plt.subplots(figsize=(11,4.6), dpi=200)
        fig.patch.set_facecolor("#0E1626"); ax.set_facecolor("#0E1626")
        colors=["#64748B","#38BDF8","#38BDF8","#FBBF24"][:len(vals)]
        bars=ax.bar(labels, vals, color=colors, width=0.55)
        for y,c,lab in lines: ax.axhline(y, color=c, linestyle="--", label=lab)
        ax.set_ylim(*ylim); ax.set_ylabel("대표15 SSIM (1이 만점)", color="#A9B8CC")
        ax.tick_params(colors="#F2F5FA", labelsize=11)
        for sp in ax.spines.values(): sp.set_color("#334155")
        ax.grid(axis="y", color="#1E293B"); ax.legend(facecolor="#1A273D", labelcolor="#F2F5FA", fontsize=10)
        for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2, v+0.008, f"{v:.4f}", ha="center", color="#F2F5FA", fontsize=12, fontweight="bold")
        ax.set_title(title, color="#F2F5FA", fontsize=14, fontweight="bold")
        plt.tight_layout(); p=os.path.join(OUT,fname); plt.savefig(p, facecolor=fig.get_facecolor()); plt.close(); print(p)
    bar("chart_attempts.png",
        ["B안 대조\n(윤곽선만)","E 깊이1920\n재검증","E 마스크\n게이트","E 대조학습\n(최종)"],
        [0.4662,0.4659,0.4669,0.4674],
        "세 번 구조를 바꿔도 B안 대조 근처 — 최종 +0.0012, 게이트 +0.01의 12%",
        [(0.4762,"#F87171","채택선 0.4762 (B+0.01)"),(0.6746,"#34D399","O안 0.6746")])
    bar("chart_context.png",
        ["E안 최종","C안 최고\n(17번)","O안\nmesh+texture","G안\n가우시안"],
        [0.4674,0.4995,0.6746,0.6747],
        "E안은 C안보다도 낮고, 기하 본선 O·G안과는 -0.207 격차",
        [(0.4762,"#F87171","E 채택선 0.4762")])
    # 한 장 요약 그림
    from PIL import Image, ImageDraw, ImageFont
    W,H=1600,2380
    im=Image.new("RGB",(W,H),(14,22,38)); d=ImageDraw.Draw(im)
    FB="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"; FR="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    def F(p,s): return ImageFont.truetype(p,s)
    def txt(x,y,s,f,c=(242,245,250)): d.text((x,y),s,font=f,fill=c)
    txt(70,60,"리얼리티뷰 · 깊이센서 재실험",F(FB,34),(56,189,248))
    txt(70,120,"E안 (B+C 결합) 기각 판정",F(FB,72))
    txt(70,220,"윤곽선 조건 + 학습 조건을 합쳐도 화면 배치를 못 바꾼다",F(FR,36),(169,184,204))
    cards=[("판정: 기각 (종료)","Lee 지시 2026-12-30 14:25 KST\n현재 수준으로 종료",(248,113,113)),
           ("최종 대표15 SSIM","0.4674 (대조학습)\nB안 대조 0.4662 대비 +0.0012",(251,191,36)),
           ("채택 게이트","+0.01 필요 → 12% 수준\n표시50도 0.4047로 하락",(251,146,60))]
    for i,(h,b,c) in enumerate(cards):
        x=70+i*500; d.rounded_rectangle([x,320,x+460,560],24,fill=(26,39,61))
        txt(x+30,350,h,F(FB,34),c)
        for j,ln in enumerate(b.split("\n")): txt(x+30,420+j*52,ln,F(FR,31))
    chart=Image.open(os.path.join(OUT,"chart_attempts.png")); chart.thumbnail((1460,640))
    im.paste(chart,(70,620))
    y=1330
    txt(70,y,"해본 것 세 가지 — 전부 게이트 미달",F(FB,42),(56,189,248)); y+=80
    rows=["1. 깊이1920 재검증  0.4659  (B 대비 -0.0003) — 최신 조건을 줘도 동률",
          "2. 관측 마스크 게이트  0.4669  (+0.0007) — 작용 위치를 강제해도 배치 불변",
          "3. 조건 대조학습  0.4674  (+0.0012) — 조건 구분을 강제해도 표시50 하락"]
    for r in rows: txt(70,y,r,F(FR,34)); y+=62
    y+=30; txt(70,y,"왜 안 되나",F(FB,42),(56,189,248)); y+=80
    reasons=["· B 갈래가 정한 평균 직선 도로를 C 갈래가 뒤집지 못한다",
             "· 조건은 소비되지만(섞으면 -0.0018~-0.0024) 배치를 바꿀 만큼 강하지 않다",
             "· 옆차·교차로·횡단보도가 사라지고 없는 가드레일이 생긴다",
             "· 배경 움직임 정답 대비 약 154%로 프레임마다 과하게 흔들린다",
             "· 생성 약 15.5초/장, 시점 고정 — 실시간 불가"]
    for r in reasons: txt(70,y,r,F(FR,34)); y+=62
    y+=30
    d.rounded_rectangle([70,y,1530,y+170],24,fill=(26,39,61))
    txt(100,y+28,"의견: 같은 결합을 더 학습시키는 방향은 접는다. 데이터 확대·관측 합성은",F(FR,34),(52,211,153))
    txt(100,y+88,"F/O2 계열이나 새 설계와 겹치므로, 본선은 기하 O·G안과 O2 FLUX다.",F(FR,34),(52,211,153))
    txt(70,H-70,"깊이센서 조건: 어안 4대 + 깊이센서 (깊이만, 의미 정답 없음) · SSIM은 정답 화면과 닮은 정도 (1이 만점)",F(FR,26),(169,184,204))
    im.save(os.path.join(OUT,"e_rejection_summary.png")); print("summary png")
    sys.exit(0)

from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
FONT="Noto Sans CJK KR"
BG=RGBColor(0x0E,0x16,0x26); CARD=RGBColor(0x1A,0x27,0x3D)
WHITE=RGBColor(0xF2,0xF5,0xFA); MUTED=RGBColor(0xA9,0xB8,0xCC)
CYAN=RGBColor(0x38,0xBD,0xF8); ORANGE=RGBColor(0xFB,0x92,0x3C)
GREEN=RGBColor(0x34,0xD3,0x99); RED=RGBColor(0xF8,0x71,0x71); YELLOW=RGBColor(0xFB,0xBF,0x24)
prs=Presentation(); prs.slide_width=Inches(13.333); prs.slide_height=Inches(7.5)
BLANK=prs.slide_layouts[6]; pageno=[0]
def slide(title=None,kicker=None):
    pageno[0]+=1; s=prs.slides.add_slide(BLANK)
    bg=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,0,0,prs.slide_width,prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb=BG; bg.line.fill.background(); bg.shadow.inherit=False
    if kicker:
        tb=s.shapes.add_textbox(Inches(0.6),Inches(0.3),Inches(12),Inches(0.4)); p=tb.text_frame.paragraphs[0]
        p.text=kicker; p.font.size=Pt(13); p.font.color.rgb=CYAN; p.font.name=FONT; p.font.bold=True
    if title:
        tb=s.shapes.add_textbox(Inches(0.6),Inches(0.66),Inches(12.1),Inches(0.85)); tf=tb.text_frame; tf.word_wrap=True
        p=tf.paragraphs[0]; p.text=title; p.font.size=Pt(29); p.font.color.rgb=WHITE; p.font.name=FONT; p.font.bold=True
    tb=s.shapes.add_textbox(Inches(0.6),Inches(7.08),Inches(11),Inches(0.3)); p=tb.text_frame.paragraphs[0]
    p.text="리얼리티뷰 · 깊이센서 조건 (어안 4대 + 깊이센서, 의미 정답 없음) · SSIM은 정답 화면과 닮은 정도 (1이 만점)"
    p.font.size=Pt(10.5); p.font.color.rgb=MUTED; p.font.name=FONT
    tb=s.shapes.add_textbox(Inches(12.3),Inches(7.08),Inches(0.5),Inches(0.3)); p=tb.text_frame.paragraphs[0]
    p.text=str(pageno[0]); p.alignment=PP_ALIGN.RIGHT; p.font.size=Pt(11); p.font.color.rgb=MUTED; p.font.name=FONT
    return s
def text(s,x,y,w,h,body,size=17,color=WHITE,bold=False,align=PP_ALIGN.LEFT,spacing=1.18):
    tb=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)); tf=tb.text_frame; tf.word_wrap=True
    for i,ln in enumerate(body.split("\n")):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.text=ln; p.font.size=Pt(size); p.font.color.rgb=color; p.font.name=FONT; p.font.bold=bold
        p.alignment=align; p.line_spacing=spacing; p.space_after=Pt(4)
    return tb
def card(s,x,y,w,h,head,body,head_color=CYAN,size=15.5):
    sh=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb=CARD; sh.line.fill.background(); sh.shadow.inherit=False
    text(s,x+0.25,y+0.16,w-0.5,0.45,head,size=16,color=head_color,bold=True)
    text(s,x+0.25,y+0.62,w-0.5,h-0.75,body,size=size)
def table(s,x,y,w,rows,col_w,size=13.5):
    shp=s.shapes.add_table(len(rows),len(rows[0]),Inches(x),Inches(y),Inches(w),Inches(0.42*len(rows)))
    tbl=shp.table
    for j,cw in enumerate(col_w): tbl.columns[j].width=Inches(cw)
    for i,row in enumerate(rows):
        for j,val in enumerate(row):
            c=tbl.cell(i,j); c.text=str(val); c.fill.solid()
            c.fill.fore_color.rgb=CARD if i else RGBColor(0x12,0x20,0x36); c.vertical_anchor=MSO_ANCHOR.MIDDLE
            for p in c.text_frame.paragraphs:
                p.font.size=Pt(size); p.font.name=FONT; p.font.color.rgb=CYAN if i==0 else WHITE
                p.font.bold=(i==0); p.alignment=PP_ALIGN.LEFT if j==0 else PP_ALIGN.CENTER
    return shp
def crop_top(src,dst,frac=0.62):
    im=Image.open(src); w,h=im.size; im.crop((0,0,w,int(h*frac))).save(dst,quality=90); return dst

# 1 표지
s=slide()
text(s,0.6,1.15,12.1,0.5,"리얼리티뷰 · 깊이센서 재실험",size=17,color=CYAN,bold=True)
text(s,0.6,1.75,12.1,1.6,"E안 (B+C 결합) 기각 판정",size=54,bold=True)
text(s,0.6,2.85,12.1,1.0,"윤곽선 조건과 학습 조건을 합쳐도 화면 배치를 못 바꾼다",size=22,color=MUTED)
card(s,0.6,4.35,3.9,1.85,"판정: 기각 (종료)","Lee 지시\n2026-12-30 14:25 KST\n현재 수준으로 종료",head_color=RED,size=16)
card(s,4.7,4.35,3.9,1.85,"최종 대표15 SSIM","0.4674 (대조학습)\nB안 대조 0.4662 대비 +0.0012\n게이트 +0.01의 12%",head_color=YELLOW,size=16)
card(s,8.8,4.35,3.9,1.85,"핵심 사유","B 갈래 평균 도로를\nC 갈래가 뒤집지 못함\n표시50도 0.4047로 하락",head_color=ORANGE,size=16)
# 2 결론
s=slide("한 줄 결론: 세 번 구조를 바꿔도 B안 대조 근처를 못 벗어난다","결론 먼저")
text(s,0.6,1.6,12.1,1.2,"깊이1920 재검증, 관측 마스크 게이트, 조건 대조학습까지 했지만 대표15는 0.4659~0.4674에 머물렀고,\n채택 게이트(B안 대비 +0.01, 엣지 유지 80%, 표시50 하락 없음)를 통과한 시도가 없다.",size=18)
s.shapes.add_picture(os.path.join(OUT,"chart_attempts.png"),Inches(1.65),Inches(2.85),width=Inches(10.0))
# 3 구조
s=slide("E안 구조: 윤곽선 갈래와 학습 조건 갈래를 합산한다","무엇을 했나")
steps=[("입력","어안 4대 RGB\n1920×1080\n+ 센서 깊이"),("B 갈래","깊이 투영 윤곽선\n+ 동결 ControlNet\n(윤곽 그림 조건)"),("C 갈래","67채널 숫자 지도\n+ 학습 조건 인코더\n(색·깊이·특징)"),("합산","두 갈래 잔차를\n생성 본체에 합산\n(SDXL 동결+LoRA)"),("출력","512×288 생성\nModel3 에고 합성\n후방 8m·상방 5m"),("평가","768×432 지표\n대표15 주 판정\n표시50 영상 구간")]
for i,(h,b) in enumerate(steps):
    x=0.6+i*2.08; card(s,x,1.9,1.92,2.5,h,b,size=13.5)
    if i<5: text(s,x+1.88,2.85,0.3,0.4,"›",size=24,color=CYAN,bold=True,align=PP_ALIGN.CENTER)
card(s,0.6,4.75,6.0,1.95,"왜 이 구조였나","B안(윤곽선만)은 정보가 얇고 C안(학습 조건만)은 전달이 약했다. 둘을 합치면 윤곽이 구조를 잡고 학습 조건이 내용을 채울 것으로 기대했다.",size=15)
card(s,6.85,4.75,5.85,1.95,"실제로 일어난 일","B 갈래가 정한 평균 직선 도로가 화면을 지배했고, C 갈래 정보가 얹혀도 배치가 바뀌지 않았다. 세 생성본이 육안으로 거의 구분되지 않는다.",size=15)
# 4 조건
s=slide("조건과 평가: 같은 잣대로 세 번 비교했다","어떻게 쟀나")
card(s,0.6,1.7,6.0,2.3,"실험 조건 (깊이센서 모드)","· 어안 4대 1920×1080 + 깊이센서 (깊이만, 의미 정답 없음)\n· 에고 CARLA Model3, 후방 8m·상방 5m\n· 학습 303쌍/2,424스텝, 생성 512×288, 평가 768×432",size=15.5)
card(s,6.85,1.7,5.85,2.3,"B안 대조 (윤곽선만)","대표15 0.4662, 표시50 0.4065\n엣지 0.3226\nE안은 이 대조를 +0.01 넘어야 채택",size=15.5)
card(s,0.6,4.3,6.0,2.3,"채택 게이트","대표15 ΔSSIM ≥ +0.01, 엣지 유지 ≥80%,\n표시50 하락 없음, 사진 육안 확인.\n흐리게 만들어 점수만 올리는 경우는 기각.",size=15.5)
card(s,6.85,4.3,5.85,2.3,"비교 기준선","O안 0.6746, G안 0.6747, C안 최고 0.4995.\nE안 최종 0.4674는 C안보다도 낮고\n기하 본선과는 -0.207 격차다.",size=15.5)
# 5 붕괴 양상
s=slide("붕괴 양상: 평균 직선 도로가 장면을 덮는다","무엇이 잘못됐나")
img=os.path.join(OUT,"images/03_contact_contrastive.jpg")
s.shapes.add_picture(crop_top(img,os.path.join(OUT,"images/contact_contrastive_crop.jpg")),Inches(0.6),Inches(1.65),width=Inches(7.6))
card(s,8.5,1.65,4.2,4.9,"사진·영상 확인","· 정답 | B안 | 마스크 게이트 |\n  대조학습 순서 (위쪽 일부)\n· 세 생성본 육안 구분 어려움\n· 넓고 곧은 평균 도로,\n  없는 가드레일 생성\n· 옆차·교차로·횡단보도·\n  비 반사 소실\n· 배경 움직임 정답 대비\n  약 154% — 프레임마다\n  과하게 흔들림",size=15)
# 6 시도 1
s=slide("시도 ① 깊이1920 재검증: 최신 조건을 줘도 동률","해본 것")
table(s,0.6,1.75,12.1,[
 ["팔","대표15","B안 대비","표시50","판정"],
 ["B안 대조 enc0","0.4662","—","0.4065","주 대조"],
 ["E안 enc0.3 (주 팔)","0.4659","-0.0003","0.4065 동률","기각"],
 ["E안 enc0.6 (강하게)","0.4663","+0.0001","—","기각"],
 ["E안 guidance3 진단","0.4846","B guidance3 대비 +0.0023","—","기각"],
 ["E안 생성768 진단","0.4405","-0.0015","—","기각"],
 ["최신 C안 깊이1920","0.4995","E guidance3보다 +0.0149","—","참고"],
],[3.4,1.8,3.4,1.7,1.8])
text(s,0.6,5.0,12.1,1.4,"강도·guidance·생성 해상도를 바꿔도 결론이 같아 특정 설정 탓이 아니다.\n구간별로도 town15 +0.0008, rain -0.0011, train3 -0.0007로 의미 있는 개선이 없다.",size=16,color=MUTED)
# 7 시도 2
s=slide("시도 ② 관측 마스크 게이트: 작용 위치를 강제해도 배치 불변","해본 것")
table(s,0.6,1.75,12.1,[
 ["팔","대표15","B안 대비","표시50","판정"],
 ["기존 E안 enc0.3","0.4659","-0.0003","0.4065","—"],
 ["마스크 게이트 enc0.6 (주 팔)","0.4669","+0.0007","0.4087 (+0.0022)","기각"],
 ["마스크 게이트 enc1.0 진단","0.4684","seed0 기준 +0.0011","—","기각"],
 ["조건 섞기 진단","0.4646","올바른 조건 대비 -0.0024","—","조건은 소비됨"],
],[3.4,1.8,3.4,1.7,1.8])
text(s,0.6,4.6,12.1,1.8,"관측된 위치에서만 C 갈래가 작용하게 강제했지만 주 팔 +0.0007은 게이트의 7% 수준이다.\n조건을 섞으면 떨어지므로 조건이 무시되는 건 아니다. \"어디서 작용할지\"는 강제했지만 \"무엇을 그릴지\"를 바꾸지 못했다.\n비 구간은 -0.0020으로 오히려 하락 — 비 깊이 오염이 마스크 안쪽에 그대로 들어온다.",size=16,color=MUTED)
# 8 시도 3
s=slide("시도 ③ 조건 대조학습: 조건 구분을 강제해도 표시50 하락","해본 것")
table(s,0.6,1.75,12.1,[
 ["팔","대표15","B안 대비","표시50","판정"],
 ["마스크 게이트 E안","0.4669","+0.0007","0.4087","—"],
 ["대조학습 enc0.6 (주 팔)","0.4674","+0.0012","0.4047 (-0.0018)","기각"],
 ["대조학습 enc0.3 진단","0.4683","seed0 진단","—","기각"],
 ["조건 섞기 진단","0.4654","올바른 조건 대비 -0.0018","—","민감도 증거 약함"],
],[3.4,1.8,3.4,1.7,1.8])
text(s,0.6,4.6,12.1,1.8,"올바른 조건과 섞은 조건의 오차 차이를 벌리는 학습을 붙였지만, 실제 차이는 목표 0.005의 22%인 0.0011에 머물렀다.\ntown15만 +0.0042, rain·train3은 하락해 일관된 개선이 아니라 구간별 흔들림이다. 엣지 유지 99.6%만 통과했다.",size=16,color=MUTED)
# 9 사유
s=slide("안 되는 사유: 조건이 배치를 바꾸지 못한다","왜 안 되나")
card(s,0.6,1.7,3.95,4.9,"B 갈래가 배치를 정한다","윤곽선 조건이 평균 직선 도로를\n먼저 정하고, C 갈래 잔차는\n그 위에 얹힐 뿐 뒤집지 못한다.\n강도를 0.3→1.0으로 올려도\n같은 결론이었다.",size=15)
card(s,4.7,1.7,3.95,4.9,"조건 신호가 약하다","조건 섞기 낙폭이 -0.0018~\n-0.0024로 작다. 조건은 소비\n되지만 옆차·교차로를 제자리에\n그릴 만큼 강하지 않다.\nC안 종료 사유와 같은 병목이다.",size=15)
card(s,8.8,1.7,3.9,4.9,"영상·속도도 부적합","배경 움직임 정답 대비 약 154%\n로 프레임마다 과하게 흔들리고,\n생성 약 15.5초/장·시점 고정이라\n실시간·시점 변경 모두 불가다.\n배포 등급: 생성형 상한 확인용.",size=15)
# 10 맥락
s=slide("맥락: E안은 C안보다도 낮고 기하 본선과 -0.207 격차","어디에 서 있나")
s.shapes.add_picture(os.path.join(OUT,"chart_context.png"),Inches(1.65),Inches(1.7),width=Inches(10.0))
text(s,0.6,6.15,12.1,0.8,"데이터를 늘리면 좋아질 가능성은 있으나 B 갈래 배치 한계가 커서, 같은 결합에 더 투자할 근거가 약하다.",size=16,color=MUTED)
# 11 판정
s=slide("최종 판정: E안 기각, 본선은 기하 O·G안과 O2 FLUX","판정")
card(s,0.6,1.7,3.95,2.6,"기각 확정","Lee 지시 2026-12-30 14:25 KST\n세 번 시도 전부 게이트 미달\n채택 항목 0개",head_color=RED,size=16)
card(s,4.7,1.7,3.95,2.6,"최종 수치","최고 0.4674 (대조학습)\nB안 대비 +0.0012, 표시50 하락\nO·G안과 -0.207 격차",head_color=YELLOW,size=16)
card(s,8.8,1.7,3.9,2.6,"남기는 것","이 패키지의 사진·영상·보고서\n조건 전달 병목이라는 교훈\n재개 시 새 설계로만",head_color=GREEN,size=16)
text(s,0.6,4.8,12.1,1.6,"의견: E안은 같은 결합을 더 학습시키는 방향으로는 접는 것이 맞다. 훨씬 큰 데이터, 관측 영역 화면 합성,\n조건 인코더 교체는 사실상 F/O2 계열이나 새 설계와 겹치므로, 노력은 기하 렌더와 O2 FLUX에 쓰는 편이 최종 화면에 가깝다.",size=18)
prs.save(os.path.join(OUT,"e-summary.pptx")); print("saved", pageno[0], "slides")
