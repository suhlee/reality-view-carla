from PIL import Image, ImageDraw, ImageFont
import os
W=1600; H=5200
FONT="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
def f(sz,bold=False): return ImageFont.truetype(BOLD if bold else FONT,sz)
img=Image.new("RGB",(W,H),(17,19,27)); d=ImageDraw.Draw(img)
def wrap(text,font,maxw):
    out=[]
    for para in text.split("\n"):
        cur=""
        for ch in para:
            if d.textlength(cur+ch,font=font)>maxw and cur:
                out.append(cur);cur=ch
            else:cur+=ch
        out.append(cur)
    return out
def box(x,y,w,title,body,fill,accent,badge=None):
    tf=f(34,True);bf=f(27)
    tl=wrap(title,tf,w-(300 if badge else 44));bl=wrap(body,bf,w-44)
    h=24+len(tl)*44+8+len(bl)*38+20
    d.rounded_rectangle([x,y,x+w,y+h],radius=20,fill=fill,outline=accent,width=3)
    d.rectangle([x,y,x+15,y+h],fill=accent)
    if badge:
        bw=d.textlength(badge,font=f(27,True))+38
        d.rounded_rectangle([x+w-bw-18,y+17,x+w-18,y+65],radius=24,fill=accent)
        d.text((x+w-bw+1,y+25),badge,font=f(27,True),fill=(14,16,23))
    cy=y+17
    for l in tl:d.text((x+34,cy),l,font=tf,fill=(255,255,255));cy+=44
    cy+=5
    for l in bl:d.text((x+34,cy),l,font=bf,fill=(222,227,238));cy+=38
    return y+h

y=38
d.text((48,y),"현재 업무 상세 — 서버별 진행·대기·다음",font=f(52,True),fill=(255,255,255));y+=74
d.text((48,y),"2026-12-30 07:52 KST 실측 기준 · 깊이센서 모드 · 어안 4대 + 깊이센서 · 후방 8m/높이 5m",font=f(27),fill=(172,183,204));y+=48
x=48
for label,color in [("● 실제 실행",(90,205,140)),("● 조건 대기",(245,195,85)),("● 일시정지",(245,130,130)),("● 완료/판정",(120,175,255))]:
    d.text((x,y),label,font=f(28,True),fill=color);x+=int(d.textlength(label,font=f(28,True)))+44
y+=54

y=box(48,y,W-96,"한 줄 결론",
"메인 E안 구조변경 학습과 서브1 T안 3단계가 실제로 돌고 있다.\n서브2 O2 FLUX Q2는 다른 사용자 GPU 점유 때문에 시작 규칙을 약 1.1GB 초과해 대기 중이다.\nG2 FLUX와 H안은 순서 규칙 때문에 일시정지 상태이며, 자동 재개되지 않는다.",
(42,48,68),(120,175,255),"요약")+28

y=box(48,y,W-96,"메인 서버 — E안(B 윤곽선 + C 숫자지도 결합) 구조변경",
"지금: 마스크 게이트 조건 학습 실행 중 · 경과 22분 · 학습 1,800/2,424스텝 · GPU 순간 18% · VRAM 6,493/8,192MiB\n왜: 깊이1920 재검증에서 E안 대표15 0.4659, B안 단독 0.4662보다 -0.0003이라 결합 효과가 없었다.\n무엇을 바꾸나: 관측 영역을 보존하는 마스크를 조건 전달 구조에 넣어, 생성 모델이 본 영역까지 평균 도로로 덮는 문제를 줄이는지 검증한다.\n판정: 대표15에서 B안 대비 +0.01 이상, 엣지 유지 80% 이상, 표시50 하락 없음. 실패하면 E안 종료 패키지 여부를 Lee가 결정한다.\n큐: E안 구조변경 뒤에 확정된 메인 큐 없음. C안은 2026-12-30 종료 결정, 종료 패키지는 메인 Desktop/c에 있음.",
(31,45,43),(90,205,140),"실행 중")+28

y=box(48,y,W-96,"서브1 — T안(3D 공간 생성) 3단계 학습형 아틀라스 완성",
"지금: 학습형 아틀라스 완성 작업 실행 중 · 경과 16분 41초 · 학습 데이터 준비 파일이 07:52에도 생성 중 · CPU 워커 8개 · GPU 순간 0%\n자원: VRAM 사용 6,529/97,887MiB(일시정지 G2 6,338MiB) · RAM 가용 49GiB · 부하 8.48 · 루트 디스크 여유 42GB(98%)라 산출물은 /mnt/data 사용\n앞 단계: 오라클 상한 0.7237은 정답 색을 넣은 진단값이라 실차 방법이 아니다. FLUX 아틀라스 2단계 최고 0.6613, 같은 조건 기준 0.6863보다 낮아 게이트 실패.\n이번 단계: 관측된 지면 색은 세계 좌표 아틀라스에 고정하고, 못 본 셀만 학습 모델이 채운다. 의미 정답(GT)은 쓰지 않고 학습/평가 구간을 분리한다.\n목표: 화면 한 장을 생성하는 방식과 달리 생성 텍스처가 3D 공간에 고정돼 시점을 움직여도 같은 장소가 유지되는지 확인한다.\n끝난 것: G안 헤드특징·데이터 큐 종료. 최고 data_weather_prop 0.6778(+0.0031)도 게이트 미달이라 G 기본값 0.6747 유지. 맑음 6구역 30초 영상 제작 완료, 4~6번 전달이 남아 있다.",
(31,45,43),(90,205,140),"실행 중")+24

y=box(110,y,W-158,"서브1 뒤 순서 — G2안(G안 렌더 + FLUX 보정)",
"상태: 일시정지 · VRAM 6,338MiB 점유 · 결과 없음 · 자동 재개 없음\n순서: G안 큐 → T안 전체 → G2안. T안이 끝나거나 Lee가 명시적으로 풀어줘야 재개한다.\n내용: G안 기하 렌더를 FLUX 생성 모델로 보정하는 O2안의 G안 버전. 화면 생성이라 시점은 고정된다.",
(48,36,40),(245,130,130),"일시정지")+28

y=box(48,y,W-96,"서브2 — O2안(O안 렌더 + FLUX 보정) 큐 Q2 대기",
"지금: Q2 낮은 강도 직접 생성 러너가 60초마다 VRAM 조건 확인 중 · 우리 GPU 점유 0MiB\n자원: 전체 VRAM 사용 50,022/97,887MiB · GPU 98% · 80°C. 시작 규칙은 사용 48,943MiB 이하라 1,079MiB 초과. 07:52 로그도 대기 확인.\n이유: 다른 사용자 작업이 GPU를 쓰고 있어 건드리지 않는다. 일회 예외를 승인하면 가드(여유 6,144MiB 미만이면 우리 작업만 중단)를 유지한 채 즉시 시작할 수 있다.\n방금 끝난 Q1: 주파수 분리 블렌딩 144팔 최고 0.6789(+0.0043), 표시36 하락, 게이트 미달.\n현재 최고: Q10 시드 앙상블 0.6816(+0.0070)이지만 게이트 +0.01 미달이고 표시50 0.6630으로 입력 0.6632와 동률이라 채택 아님.\n다음 순서: Q2 낮은 강도 → Q3 마스크 재설계 → Q4 조건 강화 → Q5 학습 보정 → Q6 보조 지표 → Q7 UV/T안 흡수 판단 → Q8 다중 시점 → Q9 프롬프트 → Q10 시드 확장 → Q11 SD3 비교.",
(52,45,31),(245,195,85),"조건 대기")+24

y=box(110,y,W-158,"서브2 뒤 순서 — H안(4D 가우시안, 장면별 최적화)",
"상태: 감독 해상도 1024 감시자 일시정지 · O2 큐가 H안보다 먼저라는 규칙 유지 · 자동 재개 없음\n현재 최고: vcam768 대표15 0.6347. 장면마다 따로 최적화하는 천장 확인용이라 실차 실시간 방식이 아니다.\n재개 뒤: 맑음 30초 수집 실패 원인 확인/재시도, 감독 해상도 1024 강화. 종료 여부는 아직 결정되지 않았다.",
(48,36,40),(245,130,130),"일시정지")+28

y=box(48,y,W-96,"채택 상태와 남은 결정",
"기본값 유지: G안 0.6747 · O안 0.6746. O2 FLUX 최고 0.6816, G 데이터 확장 0.6778, O 노출보정 0.6776 모두 +0.01 게이트 미달이라 기본값 교체 없음.\n결정 1: 서브2 Q2를 일회 VRAM 예외로 지금 시작할지, 다른 사용자 작업이 비울 때까지 기다릴지.\n결정 2: E안 구조변경 실패 시 종료 패키지로 닫을지, 다른 구조를 한 번 더 할지.\n결정 3: T안 3단계 결과 뒤 G2안을 풀지, T안을 더 강화할지.\n기록: 최근 결과들의 Space 로그·GitHub 커밋·순위표 동기화가 일부 남아 있어, 결과 보고와 분리해 중복 없이 등록해야 한다.",
(42,42,58),(170,150,255),"판정")+40

img=img.crop((0,0,W,y))
out=os.path.expanduser("~/workspace/projects/reality-view-carla/results/2026-12-30_current_work/current_work_diagram.png")
img.save(out);print(out,img.size)
