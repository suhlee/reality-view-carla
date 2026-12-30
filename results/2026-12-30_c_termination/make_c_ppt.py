#!/usr/bin/env python3
"""C안 종료 판정 PPT (B/F/L/N안 종료와 같은 다크 스타일, 서버명 없음)."""
import os, sys
ROOT = os.path.expanduser("~/workspace/projects/reality-view-carla/results")
OUT = os.path.join(ROOT, "2026-12-30_c_termination")
os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
os.makedirs(os.path.join(OUT, "videos"), exist_ok=True)

if "--charts" in sys.argv:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    _fp = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams["font.family"] = _fp.get_name(); plt.rcParams["axes.unicode_minus"] = False
    def bar(fname, labels, vals, title, base=None, ylim=(0.44,0.72)):
        fig, ax = plt.subplots(figsize=(11,4.6), dpi=200)
        fig.patch.set_facecolor("#0E1626"); ax.set_facecolor("#0E1626")
        colors=["#64748B" if v<0.4898 else "#38BDF8" for v in vals]
        bars=ax.bar(labels, vals, color=colors, width=0.62)
        if base: ax.axhline(base, color="#FBBF24", linestyle="--", label=f"기준선 {base}")
        ax.axhline(0.6746, color="#34D399", linestyle="--", label="O안 0.6746")
        ax.set_ylim(*ylim); ax.set_ylabel("대표15 SSIM (1이 만점)", color="#A9B8CC")
        ax.tick_params(colors="#F2F5FA", labelsize=10)
        for sp in ax.spines.values(): sp.set_color("#334155")
        ax.grid(axis="y", color="#1E293B"); ax.legend(facecolor="#1A273D", labelcolor="#F2F5FA", fontsize=10)
        for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2, v+0.006, f"{v:.4f}", ha="center", color="#F2F5FA", fontsize=10, fontweight="bold")
        ax.set_title(title, color="#F2F5FA", fontsize=14, fontweight="bold")
        plt.tight_layout(); p=os.path.join(OUT,fname); plt.savefig(p, facecolor=fig.get_facecolor()); plt.close(); print(p)
    bar("chart_queue.png",
        ["기준선\ncam1920","1 색지도","2 과거누적","3 깊이지도","4 스텝2배","5c 상태메모리","6 DINO원본","7 PCA없음","9 DINO대","11 전면144","13 예측의미","16 정답의미","17 깊이1920"],
        [0.4898,0.4926,0.4886,0.4900,0.4901,0.4944,0.4907,0.4967,0.4942,0.4908,0.4881,0.4906,0.4995],
        "보강 17개 항목 전부 기준선 근처 — 최고 0.4995도 O안과 -0.1751", base=0.4898)
    bar("chart_gain.png",
        ["조건 끔","기준선\n조건 켬","13 예측의미","16 정답의미\n(진단)","D안 정답윤곽\n(진단)"],
        [0.4638,0.4898,0.4881,0.4906,0.4143],
        "조건을 줘도 이득이 작다: 정답 의미 지도를 줘도 +0.0008", base=0.4898, ylim=(0.36,0.72))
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
def crop_top(src,dst,frac=0.5):
    im=Image.open(src); w,h=im.size; im.crop((0,0,w,int(h*frac))).save(dst,quality=90); return dst

# 1 표지
s=slide()
text(s,0.6,1.15,12.1,0.5,"리얼리티뷰 · 깊이센서 재실험",size=17,color=CYAN,bold=True)
text(s,0.6,1.75,12.1,1.6,"C안 종료 판정",size=54,bold=True)
text(s,0.6,2.85,12.1,1.0,"학습한 조건 인코더 + SDXL 생성 — 풍부한 조건을 줘도 화면 배치를 못 따라간다",size=22,color=MUTED)
card(s,0.6,4.35,3.9,1.85,"판정: 종료 (기각)","Lee 종료 지시\n2026-12-30 02:05 KST\n보강 큐 1~17번 전부 소진",head_color=RED,size=16)
card(s,4.7,4.35,3.9,1.85,"최선 대표15 SSIM","0.4995 (17번 깊이1920)\n기준선 0.4898과 +0.0097\nO안 0.6746과 -0.1751",head_color=YELLOW,size=16)
card(s,8.8,4.35,3.9,1.85,"핵심 사유","병목은 정보 부족이 아니라\n조건 전달 — 정답 의미 지도를\n줘도 +0.0008 동률",head_color=ORANGE,size=16)
# 2 결론
s=slide("한 줄 결론: 17번 보강해도 기준선 근처를 못 벗어난다","결론 먼저")
text(s,0.6,1.6,12.1,1.2,"색·깊이·의미 지도, 과거 누적, 시간 입력, DINO 크기, 전면 144채널, 깊이 해상도까지 전부 바꿔 봤지만\n대표15는 0.488~0.500 구간에 머물렀고, 채택 게이트(+0.01·표시50 하락 없음)를 통과한 항목이 없다.",size=18)
s.shapes.add_picture(os.path.join(OUT,"chart_queue.png"),Inches(1.65),Inches(2.85),width=Inches(10.0))
# 3 구조
s=slide("C안 구조: 조건 지도를 학습한 인코더로 읽어 생성한다","무엇을 했나")
steps=[("입력","어안 4대 RGB\n1920×1080\n+ 센서 깊이"),("특징 추출","DINO 특징 +\n높이·거리·관측\n+ 윤곽 = 68채널"),("위에서 본 지도","BEV 120×120\n(위에서 내려다본\n격자 지도)"),("조건 인코더","학습한 CNN이\n68채널을 읽어\n조건 토큰 생성"),("생성 본체","SDXL 동결 +\nLoRA 학습\n512×288 생성"),("출력","Model3 에고 합성\n후방 8m · 상방 5m\n768×432 평가")]
for i,(h,b) in enumerate(steps):
    x=0.6+i*2.08; card(s,x,1.9,1.92,2.5,h,b,size=13.5)
    if i<5: text(s,x+1.88,2.85,0.3,0.4,"›",size=24,color=CYAN,bold=True,align=PP_ALIGN.CENTER)
card(s,0.6,4.75,6.0,1.95,"왜 이 구조였나","B안(윤곽 그림만 조건)은 정보가 얇았다. C안은 색·깊이·의미까지 풍부한 숫자 지도를 직접 학습한 인코더로 읽게 해, 생성 모델이 장면 배치를 따라가길 기대했다.",size=15)
card(s,6.85,4.75,5.85,1.95,"실제로 일어난 일","생성 모델이 조건 지도를 거의 무시하고 평균적인 직선 도로를 그렸다. 교차로·곡선·옆차가 사라지고, 배경 움직임은 정답의 절반 수준이었다.",size=15)
# 4 조건
s=slide("조건과 평가: 같은 잣대로 17번 비교했다","어떻게 쟀나")
card(s,0.6,1.7,6.0,2.3,"실험 조건 (깊이센서 모드)","· 어안 4대 1920×1080 + 깊이센서 (깊이만, 의미 정답 없음)\n· 에고 CARLA Model3, 후방 8m·상방 5m\n· 학습 303쌍/2,424스텝, 생성 512×288, 평가 768×432",size=15.5)
card(s,6.85,1.7,5.85,2.3,"기준선 (카메라1920)","대표15 0.4898, 조건 이득 +0.0260\n엣지 0.2914, 표시50 0.4194\n배경 움직임 정답 대비 약 54%",size=15.5)
card(s,0.6,4.3,6.0,2.3,"채택 게이트","대표15 ΔSSIM ≥ +0.01, 엣지 유지 ≥80%,\n표시50 하락 없음, 사진 육안 확인.\n흐리게 만들어 점수만 올리는 경우는 기각.",size=15.5)
card(s,6.85,4.3,5.85,2.3,"비교 기준선","O안 mesh+texture 0.6746, G안 0.6747.\nC안 최고 0.4995와는 -0.175 격차로,\n보강으로 메울 크기가 아니다.",size=15.5)
# 5 붕괴 양상
s=slide("붕괴 양상: 평균 직선 도로가 장면을 덮는다","무엇이 잘못됐나")
img=os.path.join(OUT,"images/contact_17_depth1920.jpg")
if os.path.exists(img): s.shapes.add_picture(crop_top(img,os.path.join(OUT,"images/contact_17_crop.jpg"),0.62),Inches(0.6),Inches(1.65),width=Inches(7.6))
card(s,8.5,1.65,4.2,4.9,"사진·영상 확인","· 교차로·곡선이 직선으로 펴짐\n· 옆차·표지판 소실\n· 조건 끄면 0.4638, 켜면 0.4898\n  → 점수의 약 95%가 평균 장면\n· 배경 움직임 프레임 변화\n  정답 대비 54%, 처음-마지막 36%\n· 원본 C안(2026-12-18)부터\n  같은 붕괴, 움직임 좋은\n  원본 버전은 기록에 없음",size=15)
# 6 큐 1-5
s=slide("보강 큐 1~5번: 정보와 시간을 늘려도 무효","해본 것 ①")
table(s,0.6,1.75,12.1,[
 ["항목","바꾼 것","대표15","기준선 대비","표시50","판정"],
 ["1 색 지도 채널","68→72채널 (색+관측 마스크)","0.4926","+0.0028","0.4143","기각"],
 ["2 과거 프레임 누적","과거 4프레임 병합","0.4886","-0.0012","0.4246","기각"],
 ["3 깊이 지도 채널","깊이 분포 7채널 추가","0.4900","+0.0002","0.4226","기각"],
 ["4 데이터·스텝 확장","스텝 2배 4,848","0.4901","+0.0003","—","기각"],
 ["5a 이전 프레임 조건","135채널","0.4800","-0.0098","—","기각"],
 ["5b 이전 결과 입력","강도 0.25/0.50","0.4293/0.4219","큰 하락","—","기각"],
 ["5c 상태·메모리","상태 입력 추가","0.4944","+0.0046","0.4272","기각 (상태 기여 ≈0)"],
],[2.6,3.6,1.6,1.7,1.3,1.3])
text(s,0.6,5.35,12.1,1.2,"관측 커버리지를 12.4%→28.7%로 올려도, 시간을 넣어도 점수와 배경 움직임이 함께 오르지 않았다.\n학습량을 늘리면 오히려 나빠졌다 (c512: 스텝 2배 -0.0201, 데이터 682쌍 -0.0054).",size=16,color=MUTED)
# 7 큐 6-11
s=slide("보강 큐 6~11번: 특징을 키워도 무효","해본 것 ②")
table(s,0.6,1.75,12.1,[
 ["항목","바꾼 것","대표15","기준선 대비","표시50","판정"],
 ["6 DINO 입력 원본","축소 없이 입력","0.4907","+0.0009","—","기각"],
 ["7 PCA 압축 없음","384차원 전부, 388채널","0.4967","+0.0069","0.4053 하락","기각"],
 ["8 DINO 중간 모델","ViT-B/14","0.4900","+0.0002","—","기각"],
 ["9 DINO 큰 모델","ViT-L/14","0.4942","+0.0044","0.4149","기각"],
 ["10 DINO 아주 큰 모델","ViT-g/14","0.4906","+0.0008","—","기각"],
 ["11 전면 보강","144채널 전부","0.4908","+0.0010","0.4072 하락","기각"],
],[2.6,3.6,1.6,1.7,1.3,1.3])
text(s,0.6,5.0,12.1,1.4,"가장 좋았던 7번(PCA 없음)도 표시50이 떨어져 게이트 미달. 11번은 씨앗 편차(0.0102)가 항목 차이(0.0010)의 10배라\n조건 정보량이 병목이 아니라는 증거다. 카메라 해상도 1280→1920도 +0.0028뿐이었다.",size=16,color=MUTED)
# 8 큐 12-17
s=slide("보강 큐 12~17번: 정답을 줘도, 깊이를 키워도 무효","해본 것 ③")
table(s,0.6,1.75,12.1,[
 ["항목","바꾼 것","대표15","기준선 대비","표시50","판정"],
 ["12 깊이 해상도 (1차)","조건 어긋난 실행","0.489~0.493","동률","—","17번으로 재검증"],
 ["13 예측 의미 지도","사진에서 예측한 의미 8그룹","0.4881","-0.0017","0.4117","기각"],
 ["14 ViewNeXt","큰 생성 모델 교체","실행 불가","—","—","라이선스 한국 제외"],
 ["15 D안 재점검 (진단)","정답 의미 윤곽","0.4143","조건 이득 ≈0","0.3629","진단 종료"],
 ["16 정답 의미 지도 (진단)","의미 정답 8그룹 직접 입력","0.4906","+0.0008","0.4226","진단 종료"],
 ["17 깊이 해상도 재검증","깊이 640/960/1920","0.4995 (1920)","+0.0097","0.4254","게이트 0.0003 미달"],
],[2.6,3.6,1.6,1.7,1.3,1.3],size=13)
text(s,0.6,5.35,12.1,1.2,"14번 ViewNeXt는 본체 라이선스가 한국을 제외해 실행 자체가 불가능했다 (입력 슬롯·74GiB 메모리도 부적합).\n17번 깊이1920이 전 항목 최고지만 게이트에 0.0003 모자라고, O안과는 여전히 -0.1751이다.",size=16,color=MUTED)
# 9 사유 1
s=slide("안 되는 사유 ① 조건 전달이 병목이다","왜 안 되나")
s.shapes.add_picture(os.path.join(OUT,"chart_gain.png"),Inches(0.6),Inches(1.7),width=Inches(7.8))
card(s,8.7,1.7,4.0,4.9,"증거","· 조건 이득이 +0.026으로 작음\n  (조건 끈 0.4638과 큰 차이 없음)\n· 예측 의미 지도 0.4881,\n  정답 의미 지도 0.4906 —\n  정답을 줘도 안 오름\n· D안은 조건 켜고 끄고 동일\n  (이득 -0.0001)\n→ 정보가 없어서가 아니라,\n생성 본체가 조건 지도를\n화면 배치로 바꾸지 못한다.",size=15)
# 10 사유 2
s=slide("안 되는 사유 ② 성김·학습량·변환 학습의 한계","왜 안 되나")
card(s,0.6,1.7,3.95,4.9,"조건이 성기다","실관측 커버리지 약 12%\n(채운 뒤 41%). 깊이 커버리지\n25%, 윤곽 6%. 기준선 68채널에\n원본 색이 직접 없다.\n과거 누적·색 채널로 메워도\n점수가 오르지 않았다.",size=15)
card(s,4.7,1.7,3.95,4.9,"변환을 못 배운다","위에서 본 지도(BEV)를 후방\n화면으로 바꾸는 변환을\n303쌍/2,424스텝으로 배워야\n한다. 스텝·데이터를 늘리면\n조건 이득이 오히려 줄었다\n(데이터 682쌍 이득 +0.0021).",size=15)
card(s,8.8,1.7,3.9,4.9,"생성 해상도 천장","생성 512×288이 상한이고\n768 학습은 0.3675로 붕괴했다.\n프레임마다 독립 생성이라\n시간 연속성도 없다\n(배경 움직임 정답의 절반).",size=15)
# 11 남은 것
s=slide("남은 후보와 왜 C안 종료와 별개인가","경계 정리")
card(s,0.6,1.7,6.0,2.3,"FLUX/SD3 생성 본체 교체 (별도 진행)","SDXL보다 큰 생성 모델로 바꾸는 실험은 C안 보강이 아니라 본체 교체다. O2 구조 FLUX는 입력 0.6746 대비 0.6177로 하락했고, 약하게 섞은 다듬기가 0.6777까지 왔다. C FLUX는 아직 미실행.",size=15)
card(s,6.85,1.7,5.85,2.3,"E안 (B+C) — 하지 않음","B안이 이미 종료됐고 C안 조건 전달이 병목이라, 둘을 합쳐도 같은 병목이 남는다. Lee도 승인하지 않았다.",size=15)
card(s,0.6,4.3,6.0,2.3,"I/J/M안 — 미실행 대안","BevGAN·DreamJEPA·GRACE는 C안 보강이 아니라 별도 대안이다. 실행 여부는 Lee 결정 사항으로 남긴다.",size=15)
card(s,6.85,4.3,5.85,2.3,"재개 조건","조건 인코더 구조·주입 방식을 근본적으로 바꾸거나, 기하 렌더를 이미지 조건으로 주는 구조(O2/FLUX 계열)로 갈 때만 재개한다. 채널 추가·학습량 조정으로는 재개하지 않는다.",size=15)
# 12 판정
s=slide("최종 판정: C안 종료, 본선은 기하 렌더 G·O안","판정")
card(s,0.6,1.7,3.95,2.6,"종료 확정","Lee 지시 2026-12-30 02:05 KST\n보강 큐 1~17번 전부 소진\n채택 항목 0개",head_color=RED,size=16)
card(s,4.7,1.7,3.95,2.6,"최종 수치","최고 0.4995 (17번 깊이1920)\n기준선 0.4898, 게이트 미달\nO안 0.6746 / G안 0.6747과\n-0.175 격차",head_color=YELLOW,size=16)
card(s,8.8,1.7,3.9,2.6,"남기는 것","이 패키지의 사진·영상·보고서\n조건 전달 병목이라는 교훈\nFLUX 계열은 별도 트랙으로",head_color=GREEN,size=16)
text(s,0.6,4.8,12.1,1.6,"의견: C안은 정보·특징·학습량을 늘리는 방향으로는 더 파지 않는 것이 맞다. 정답 의미 지도를 줘도 오르지 않는다는 것이\n결정적 증거이며, 같은 노력을 기하 렌더(G·O안) 품질과 FLUX 약한 보정에 쓰는 편이 최종 화면에 가깝다.",size=18)
prs.save(os.path.join(OUT,"c-summary.pptx")); print("saved", pageno[0], "slides")
