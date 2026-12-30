from PIL import Image, ImageDraw, ImageFont
import textwrap, os
W=1600
FONT="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
def f(sz,bold=False): return ImageFont.truetype(BOLD if bold else FONT, sz)
# estimate height dynamically by drawing on tall canvas then crop
H=3400
img=Image.new("RGB",(W,H),(18,20,28)); d=ImageDraw.Draw(img)
def wrap(text, font, maxw):
    lines=[]
    for para in text.split("\n"):
        cur=""
        for ch in para:
            if d.textlength(cur+ch,font=font)>maxw and cur:
                lines.append(cur); cur=ch
            else: cur+=ch
        lines.append(cur)
    return lines
def box(x,y,w,title,body,fill,accent):
    tf=f(34,True); bf=f(27)
    tlines=wrap(title,tf,w-40); blines=wrap(body,bf,w-40)
    h=24+len(tlines)*44+8+len(blines)*38+20
    d.rounded_rectangle([x,y,x+w,y+h],radius=18,fill=fill,outline=accent,width=3)
    d.rectangle([x,y,x+14,y+h],fill=accent)
    cy=y+18
    for l in tlines: d.text((x+32,cy),l,font=tf,fill=(255,255,255)); cy+=44
    cy+=6
    for l in blines: d.text((x+32,cy),l,font=bf,fill=(220,225,235)); cy+=38
    return y+h

y=36
d.text((48,y),"서브2 O2 FLUX 실행 큐",font=f(52,True),fill=(255,255,255)); y+=72
d.text((48,y),"기하+생성: O안 기하 렌더(메시+픽셀 텍스처) 입력 → FLUX.1 schnell이 구멍·흐린 영역 보정  ·  2026-12-30 02:28 KST 기준",font=f(27),fill=(170,180,200)); y+=52
y=box(48,y,W-96,"현재 기준선 · 채택 게이트",
"입력 O 렌더 대표15 0.6746 · 표시50 0.6632 · 엣지 0.5233   |   최고 feather48_a30 0.6790 (+0.0044, 표시36 -0.0017)   |   GPU 직접 최고 강도0.15+blend50 0.6775 (+0.0029, 표시50 +0.0021)\n병목: 합성 비율이 아니라 생성의 기하 충실도 (수리 마스크 화면 70.2%, 차선·옆차·표지판 위치 환각)\n게이트(변경 없음): 대표15 ΔSSIM ≥ +0.01 · 엣지 유지 ≥80% · 표시50 하락 없음 · 사진 육안 위치 확인",
(38,44,62),(90,160,255))+28

items=[
("Q1  주파수 분리 블렌딩  — 오프라인 먼저 (제미나이 아이디어 1, 신규 축)",
 "큰 구조(저주파: 조명·차선 위치)는 입력 유지, 미세 질감(고주파)만 생성본에서.\n1a 픽셀 Laplacian Pyramid: 기존 생성본 재사용, GPU 없음 · 레벨 3/4/5 × 저주파 입력 90/95/100% × 고주파 비율 그리드\n1b 잠재 공간(FLUX VAE): 1a에서 신호 있을 때만 (GPU)   |   예측 +0.008~+0.012는 미검증",(70,160,120)),
("Q2  낮은 강도 직접 생성 + 최고 합성 결합  — GPU (기존 1순위)",
 "강도 0.05/0.08/0.10/0.12/0.15/0.18/0.22/0.25 직접 생성, raw 전부 저장\n각 raw에 원본 마스크·blend25·blend50·feather48_a30·holefeather32_a30·Q1 승자 합성 적용\n최고가 +0.005 이하면 추론 조정 천장이 낮다고 기록",(90,160,255)),
("Q3  마스크 재설계 + 불확실성 맵  — 화면 70%를 다시 그리지 않게",
 "구멍 코어만 생성 · 거리 기반 알파(경계 0~5% → 중간 10~15% → 중심 30~50%) · 믿을 만한 관측 영역은 마스크 0\n동적 객체 제외는 시맨틱 GT 없이 깊이 불연속·시간 차이로만 · 자차 고정, 관측 픽셀 고정\n+ 마스크 인지 동적 블렌딩: 영역 중요도(중앙·근거리 높음)별 생성 강도 차등",(150,110,230)),
("Q4  조건 강화  — 깊이·엣지·법선 지도를 FLUX에 직접 주기",
 "4a 무학습 깊이·엣지 가이던스(속도 비용 먼저 측정) → 4b ControlNet 어댑터(라이선스 확인, 깊이/엣지 팔 분리)\n4c 깊이+법선 지도 주입 (제미나이 추천 1위) — 픽셀 정렬된 그림이라 C안 숫자 채널과 다름\n실패 기준: SSIM 0.675 이하 정체 또는 색감 왜곡",(230,150,70)),
("Q5  학습 보정  — LoRA · 경량 어댑터",
 "5a 1스텝 잔차 복원 어댑터(실시간 후보, 미검증) · 5b LoRA(O 렌더+마스크 → GT, 미관측 가중·관측 유지 벌점)\n5c LoRA 도메인 적응: CARLA 스타일 학습, 비→마른 도로 환각 직격 (제미나이 추천 2위)\n학습/평가 구간 분리, 과적합 점검. Q5까지 +0.01 미달이면 종료 판단 Lee에게",(230,90,110)),
("Q6  보조 지표 병기  — 게이트는 그대로",
 "LPIPS(학습 기반 지각 유사도)를 대표15/표시50에 병기\n차선 IoU·차량 박스 오차는 시맨틱 GT 필요 → 진단 전용, Lee 승인 없이는 실행 안 함\nSSIM +0.01 게이트 폐기 권고는 반영 안 함 (Lee 결정 사항)",(120,130,150)),
("Q7  UV 텍스처 공간 인페인팅  — 신규, 난이도 최상 (착수 전 Lee 재판단)",
 "화면 공간이 아니라 3D 메시 UV 공간에서 구멍을 메우고 렌더링\n선행 문제: O안 메시는 프레임마다 새로 만들어져 안정적 UV가 없음 → 메시 시간축 고정 작업 선행 필요\n실패 기준: 텍스처 왜곡으로 표지판·차량 뭉개짐",(120,130,150)),
("Q8  다중 시점 디노이징  — 마무리 단계 (큐 맨 뒤)",
 "인접 프레임·다른 어안 카메라 잠재 벡터 참조로 시간 흔들림·환각 감소\n단일 프레임 기하 충실도(Q1~Q5)가 먼저. 실패 기준: 프레임 간 튐 미개선",(120,130,150)),
]
for title,body,accent in items:
    y2=box(110,y,W-158,title,body,(30,34,46),accent)
    # arrow
    d.polygon([(W//2-14,y2+4),(W//2+14,y2+4),(W//2,y2+24)],fill=(170,180,200))
    y=y2+30

y=box(48,y,W-96,"큐 밖에 둔 것 (Lee 결정 필요) · 중단 기준",
"· H안 감독1024 감시자와 실행 순서: VRAM이 비면 H가 먼저 GPU를 잡음 → O2 GPU 단계(Q1b·Q2·Q4·Q5) 먼저 돌리려면 순서 고정 또는 일회 예외 필요\n· G2 FLUX(G안 렌더에 같은 보정): 가능하지만 큐에 넣지 않음   ·   SD3 비교·프롬프트·시드 앙상블은 Q1~Q8 뒤\n· 중단: Q1~Q5 해도 +0.01 미달 / 표시50 계속 하락 / 환각 미감소 / 속도 대비 이득 +0.005 이하 → 약한 질감 보정으로 기록, 본선 O/G 기하 렌더 유지\n· 각 단계 완료 시 사진·영상·의견 따로 보고, 게이트 통과 시 Lee 채택 판단. GPU 단계 VRAM 규칙(사용 ≤48,943MiB)·여유<6,144MiB 가드 유지",
(52,40,40),(230,90,110))+40

img=img.crop((0,0,W,y))
out=os.path.expanduser("~/workspace/projects/reality-view-carla/results/2026-12-30_sub2_o2_flux_queue/o2_flux_queue_diagram.png")
img.save(out)
print(out, img.size)
