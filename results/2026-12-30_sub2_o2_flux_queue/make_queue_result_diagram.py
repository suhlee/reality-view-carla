from PIL import Image, ImageDraw, ImageFont
import os
W=1600; H=4200
FONT="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
def f(sz,bold=False): return ImageFont.truetype(BOLD if bold else FONT, sz)
img=Image.new("RGB",(W,H),(18,20,28)); d=ImageDraw.Draw(img)
def wrap(text,font,maxw):
    lines=[]
    for para in text.split("\n"):
        cur=""
        for ch in para:
            if d.textlength(cur+ch,font=font)>maxw and cur:
                lines.append(cur); cur=ch
            else: cur+=ch
        lines.append(cur)
    return lines
def box(x,y,w,title,body,fill,accent,badge=None,badge_color=None):
    tf=f(33,True); bf=f(26)
    tlines=wrap(title,tf,w-260 if badge else w-40); blines=wrap(body,bf,w-40)
    h=22+len(tlines)*42+6+len(blines)*36+18
    d.rounded_rectangle([x,y,x+w,y+h],radius=18,fill=fill,outline=accent,width=3)
    d.rectangle([x,y,x+14,y+h],fill=accent)
    if badge:
        bw=d.textlength(badge,font=f(26,True))+36
        d.rounded_rectangle([x+w-bw-18,y+16,x+w-18,y+62],radius=23,fill=badge_color)
        d.text((x+w-bw,y+24),badge,font=f(26,True),fill=(15,17,24))
    cy=y+16
    for l in tlines: d.text((x+32,cy),l,font=tf,fill=(255,255,255)); cy+=42
    cy+=4
    for l in blines: d.text((x+32,cy),l,font=bf,fill=(220,225,235)); cy+=36
    return y+h

y=36
d.text((48,y),"서브2 O2 FLUX 큐 결과 — 한 것 · 안 한 것",font=f(50,True),fill=(255,255,255)); y+=70
d.text((48,y),"2026-12-30 09:38 KST 업데이트 (Q1~Q3 완료 · Q4 가드 중단/부분 결과) · 입력 O 0.6746 · 게이트 0.6846",font=f(26),fill=(170,180,200)); y+=50

# legend
for label,color in [("완료",(80,200,130)),("부분 실행",(240,190,80)),("진행 중",(90,170,255)),("안 함",(130,140,160))]:
    pass
x=48
for label,color in [("● 완료",(80,200,130)),("● 부분 실행",(240,190,80)),("● 진행 중",(90,170,255)),("● 안 함",(130,140,160))]:
    d.text((x,y),label,font=f(28,True),fill=color); x+=int(d.textlength(label,font=f(28,True)))+48
y+=52

y=box(48,y,W-96,"큐 앞단에서 이미 끝난 것 (Q1~Q11 이전)",
"첫 실행 강도 스윕: 강도0.7 0.6177 · 0.85/1.0 0.4360 붕괴 (표시50은 VRAM 가드로 36/50 중단)\n약하게 섞기: 강도0.7 생성본 15%+경계 페더 0.6777 (+0.0031, 표시 하락)\n비율 조합 100팔: 최고 feather48_a30 0.6790 (+0.0044, 표시36 -0.0017) — 비율 조정 천장 약 +0.0044",
(38,44,62),(90,160,255),"완료",(80,200,130))+26

items=[
("Q1  주파수 분리 블렌딩","144팔 완료: 최고 대표15 0.6789 (+0.0043), 표시36 -0.0016 하락 — 게이트 미달, 채택 없음\n제미나이 예측 +0.008~+0.012 빗나감, 비율 천장(+0.0044)과 같은 수준. Q1b 잠재 버전은 신호 없어 건너뜀.",(80,200,130),"완료"),
("Q2  낮은 강도 직접 생성 + 최고 합성","완료: 강도0.05+blend25 대표15 0.6780 (+0.0034), 표시50 +0.0028 — 게이트 미달\n강도 0.05~0.25 생성본이 전부 동일해 낮은 강도 축은 닫힘. 병목은 합성 천장.",(80,200,130),"완료"),
("Q3  마스크 재설계 + 불확실성 맵","완료: 신규 19팔 최고 core-only25% 0.6781 (+0.0035), 표시50 0.6643 — 게이트 미달\n거리 알파·불확실성·동적 중요도 모두 같은 천장. 병목은 생성 내용의 기하 충실도.",(80,200,130),"완료"),
("Q4  조건 강화 (깊이·엣지·법선 / ControlNet)","진행 중 부분 결과: ControlNet 어댑터는 dev 기반 비상업·연구 격리라 본선 제외\n무학습 기하 조건 오버레이(edge/lod/both) 실행 중 VRAM 가드로 중단, 부분 미디어 제작 중.",(90,170,255),"진행 중"),
("Q5  학습 보정 (LoRA · 경량 어댑터)","안 함. 캐시 94장이 전부 평가셋이라 학습하면 평가 누수 → 새 수집 선행 필요.",(130,140,160),"안 함"),
("Q6  보조 지표 병기 (LPIPS)","안 함. SSIM +0.01 게이트 유지 중.",(130,140,160),"안 함"),
("Q7  UV 텍스처 공간 인페인팅","안 함. O안 메시 프레임마다 재생성 → 안정적 UV 없음. T안 3D 공간 생성 흡수 논의 중.",(130,140,160),"안 함"),
("Q8  다중 시점 디노이징","안 함. 인접 프레임·다른 카메라 잠재 벡터 참조 미실행.",(130,140,160),"안 함"),
("Q9  프롬프트","연속성 프롬프트+강도0.3 합성 0.6791 (+0.0045) 선행 결과만 있음\n표시50 생성본 없어 하락 여부 모름 → 채택 판단 불가, 게이트 미달.",(240,190,80),"부분 실행"),
("Q10  시드 앙상블  ★ 현재 최고 (채택 아님)","시드 4개 평균+feather48_a30: 대표15 0.6816 (+0.0070) — O2 FLUX 최고, 게이트까지 0.0030 부족\n표시50 0.6630 (입력 0.6632 대비 -0.0002 동률) → 영상 구간 이득 미확정, 채택 불가. 사진·영상 생성 완료.\n시드 8개·중앙값 합성은 안 함. 고해상도 생성 팔 0.6786 (+0.0040, 표시50 -0.0017)도 완료·게이트 미달, 사진·영상 완료.",(80,200,130),"완료"),
("Q11  SD3 동일 조건 비교","안 함. 라이선스 확인·실행 남음.",(130,140,160),"안 함"),
]
for title,body,accent,badge in items:
    fill=(30,34,46) if badge!="안 함" else (26,28,38)
    y2=box(110,y,W-158,title,body,fill,accent,badge,accent)
    d.polygon([(W//2-14,y2+4),(W//2+14,y2+4),(W//2,y2+24)],fill=(170,180,200))
    y=y2+28

y=box(48,y,W-96,"지금 상태 · 속도 · 의견",
"지금: Q1~Q3 완료, Q4 부분 결과 후 가드 중단. H안은 O2 뒤 순서로 일시정지 유지\n속도 정정: 끝단 추정 단일 시드 약 5.4초/장, 시드4 앙상블 약 13.5초/장 (직접 끝단 측정 아님)\n효과 있었던 것: 시드 앙상블이 환각을 평균으로 눌러 0.6790 → 0.6816\n부족한 것: 게이트까지 0.0030, 표시50 동률. Q1~Q3 모두 합성 천장 — 병목은 생성의 기하 충실도\n다음: Q4 완주/재개 판단 → Q5 학습 보정은 새 수집·학습/평가 분리 선행. 채택 팔 아직 없음",
(52,44,34),(240,190,80))+40

img=img.crop((0,0,W,y))
out=os.path.expanduser("~/workspace/projects/reality-view-carla/results/2026-12-30_sub2_o2_flux_queue/o2_flux_queue_result_diagram.png")
img.save(out); print(out,img.size)
