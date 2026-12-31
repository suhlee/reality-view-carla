from PIL import Image, ImageDraw, ImageFont
import os, math

OUT = os.path.expanduser("~/workspace/projects/reality-view-carla/results/2026-12-31_e2_c_structure_diagram/e2_c_structure_diagram.png")
W, H = 2800, 2050
img = Image.new("RGB", (W, H), (247, 249, 252))
d = ImageDraw.Draw(img)
REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

def F(size, bold=False):
    return ImageFont.truetype(BOLD if bold else REG, size)

def box(x,y,w,h,fill,outline=(70,85,110),radius=22,width=3):
    d.rounded_rectangle([x,y,x+w,y+h], radius=radius, fill=fill, outline=outline, width=width)

def text(x,y,s,size=28,bold=False,color=(25,35,55),anchor="la",spacing=7):
    d.multiline_text((x,y),s,font=F(size,bold),fill=color,anchor=anchor,spacing=spacing)

def arrow(x1,y1,x2,y2,color=(70,85,110),width=5):
    d.line([x1,y1,x2,y2],fill=color,width=width)
    ang=math.atan2(y2-y1,x2-x1)
    for da in (2.65,-2.65):
        d.line([x2,y2,x2+22*math.cos(ang+da),y2+22*math.sin(ang+da)],fill=color,width=width)

# Title
text(60,38,"E2안 · C 위치손실 재실험 구조",58,True)
text(60,112,"둘 다 병렬 인코더 + Spatial Adapter + SDXL 생성기 · 차이는 E2의 이전 화면 피드백과 C의 위치 손실 강화",30,False,(75,90,115))

# Panel backgrounds
box(50,170,1320,1510,(255,255,255),(180,125,35),28,4)
box(1430,170,1320,1510,(255,255,255),(45,115,165),28,4)
text(85,195,"E2안 — E안 + 이전 생성 화면 피드백",42,True,(145,90,20))
text(85,255,"E안(B+C 결합)에 이전 출력을 ego-motion warp 정렬 후 노이즈 섞어 생성기 시작점으로 넣음",27,False,(90,75,50))
text(1465,195,"C 위치손실 재실험 — C 병렬 구조 + 위치 벌점 강화",42,True,(25,90,140))
text(1465,255,"C 병렬 구조는 유지하고 차선·횡단보도·윤곽 위치를 틀리면 손실을 크게 벌함",27,False,(55,80,105))

# Helper branch boxes
def branches(x0, accent):
    items=[
        ("Raw branch","어안 4대 RGB\nDINOv2 + RGB CNN",(224,238,255)),
        ("Geometry branch","깊이 투영 · 관측/구멍 마스크\n높이 · canny",(222,246,230)),
        ("Temporal branch","이전 프레임 특징\n상대 ego pose",(255,241,214)),
        ("Diagnostic branch","시맨틱 · LiDAR · 웨이포인트\n전용 인코더 분리 · 진단용",(255,228,232)),
    ]
    ys=[330,545,760,955]
    hs=[190,190,170,190]
    for (title,body,fill),y,h in zip(items,ys,hs):
        box(x0,y,500,h,fill)
        text(x0+28,y+18,title,31,True)
        text(x0+28,y+68,body,25,False,(45,58,78),spacing=6)
        arrow(x0+505,y+h//2,x0+565,735,accent,4)

branches(85,(180,125,35))
branches(1465,(45,115,165))

# E2 adapter + generator
box(650,430,300,610,(235,230,255),(105,80,170),24,4)
text(680,460,"Spatial\nAdapter",38,True,(80,55,145),spacing=4)
text(680,565,"branch 토큰을\ncross-attention으로\n합쳐 SDXL 초기·중간·\n후기 층에 반복 주입\n\nbranch dropout\nfar-shuffle 대조",25,False,(45,50,80),spacing=6)
arrow(955,735,1010,735,(180,125,35),5)
box(1010,430,310,610,(255,238,205),(180,125,35),24,4)
text(1040,460,"SDXL 생성기",36,True,(145,90,20))
text(1040,525,"E안 기반\n• B LoRA\n• ControlNet canny\n• Adapter 조건 주입\n\n관측 영역 고정\n빈 영역 중심 생성",26,False,(70,58,35),spacing=7)

# E2 previous screen path (separate, not adapter)
box(650,1090,670,300,(255,243,220),(210,130,40),24,4)
text(680,1115,"이전 생성 화면 경로 — 어댑터로 가지 않음",32,True,(160,95,20))
text(680,1170,"이전 생성 화면/구간\n→ ego-motion warp 정렬 → 노이즈 혼합\n→ 생성기 시작점/힌트로만 입력",27,False,(80,62,35),spacing=8)
arrow(1165,1090,1165,1045,(210,130,40),6)
text(680,1300,"목적: 시간 연속성 유지\n오류 이월은 warp/노이즈 비율로 통제",25,False,(110,80,40),spacing=6)

# E2 arms
box(85,1420,1235,220,(255,250,235),(190,150,60),22,3)
text(115,1445,"E2 3개 비교",34,True,(150,105,20))
text(115,1505,"1) 1프레임 생성 · 이전 1개 입력     2) 8프레임 구간 생성 · 이전 8개 입력\n3) 8프레임 구간 + 생성 중 최신 카메라/어댑터 특징 층 주입\n대조: prev remove/shuffle · warp 유/무 · 노이즈 비율 · fusion > remove/shuffle일 때만 입력 사용 증거",26,False,(70,58,35),spacing=7)

# C adapter + generator
box(2030,430,300,610,(235,230,255),(105,80,170),24,4)
text(2060,460,"Spatial\nAdapter",38,True,(80,55,145),spacing=4)
text(2060,565,"branch 토큰을\ncross-attention으로\n합쳐 SDXL 초기·중간·\n후기 층에 반복 주입\n\nbranch dropout 강화\nfar-shuffle 대조 강화",25,False,(45,50,80),spacing=6)
arrow(2335,735,2390,735,(45,115,165),5)
box(2390,430,310,610,(225,245,255),(45,115,165),24,4)
text(2420,460,"SDXL 생성기",36,True,(25,90,140))
text(2420,525,"C안 기반\n• 조건 인코더 융합\n• Adapter 조건 주입\n\n생성 768 우선\n측정 실패 시에만\n512 복귀",26,False,(40,65,90),spacing=7)

# C position loss
box(2030,1090,670,300,(232,248,238),(60,140,90),24,4)
text(2060,1115,"위치 손실 강화 — 이번 재실험 핵심",32,True,(35,115,65))
text(2060,1170,"위치 가중 MSE = 1 + 18×차선/횡단보도 + 9×canny\n관측 영역 고정 · 빈 영역만 생성",28,True,(35,80,55),spacing=8)
text(2060,1285,"목적: 평균 도로로 뭉개지 못하게 하고\nbranch 위치 신호를 실제로 읽게 함",25,False,(55,90,70),spacing=6)
arrow(2545,1090,2545,1045,(60,140,90),6)

# C gate
box(1465,1420,1235,220,(240,248,255),(45,115,165),22,3)
text(1495,1445,"C 재실험 판정",34,True,(25,90,140))
text(1495,1505,"게이트: 대표15 SSIM ≥ 0.5095 · 엣지 유지율 ≥ 80% · 표시50 하락 없음\n대조: branch remove/shuffle · fusion > remove/shuffle일 때만 입력 사용 증거\n기존 C 병렬 0.4330에서 위치 손실 강화로 얼마나 회복되는지 확인",26,False,(40,65,90),spacing=7)

# Common adapter principles
box(50,1715,2700,285,(245,242,255),(105,80,170),24,4)
text(85,1745,"공통 어댑터 전달 원칙 — 다음 팔부터 적용",36,True,(80,55,145))
text(85,1810,"토큰마다 patch xy · camera ray · 카메라 위치/자세 · 시간 · modality 임베딩  |  rear yaw는 sin/cos  |  기하 투영으로 출력 화면 정렬\nbranch dropout + far-shuffle 대조  |  hidden 대비 주입 RMS 비율 기록  |  본학습 전 cosine · branch gradient · attention entropy · 8장면 overfit probe",28,False,(50,55,85),spacing=9)

img.save(OUT)
print(OUT)
