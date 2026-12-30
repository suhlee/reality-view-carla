import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
for f in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc']:
    try: font_manager.fontManager.addfont(f)
    except Exception as e: print(e)
from matplotlib.font_manager import FontProperties
fp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family']=fp.get_name()
plt.rcParams['axes.unicode_minus']=False

# name, score, kind, color, chips[(title, detail, style)], why(lines)
rows=[
 ("T안 오라클",0.7237,"기하+생성 · 진단","#f59e0b",
  [("어안4 + 깊이","RGB·깊이 1920","in"),("지면 아틀라스","768 · ±15m · 관측 고정","geo"),("정답 색 주입","빈칸만 정답으로 채움","diag"),("렌더 + 자차","뒤 8m · 위 5m · Model3","out")],
  "정답을 준 상한이라 채택 후보 아님\n실제 채움: FLUX 0.6613 · UNet 0.6803\n→ 빈칸 채움 품질이 병목"),
 ("O2 FLUX 앙상블",0.6816,"기하+생성","#7c3aed",
  [("어안4 + 깊이","깊이센서 입력","in"),("O 메시 렌더","입력 화면 0.6746","geo"),("FLUX schnell","4스텝 · 강도 0.7 · 시드4 평균","gen"),("페더 합성","feather48_a30 + 자차","out")],
  "입력 대비 +0.0070, 게이트 +0.01 미달\n표시50은 동률 수준\nQ1~Q5 보강도 전부 미달 (최고 Q5 0.6803)"),
 ("G안 weather_prop",0.6778,"기하","#2563eb",
  [("어안4 + 깊이1920","RGB·깊이 모두 1920","in"),("점군 + 과거 누적","과거 4프레임 · cap 300k","geo"),("가우시안 헤드","36차원 → 크기·투명도·색","learn"),("렌더 + 자차","768 · alpha0 · scale08","out")],
  "기본값 0.6747 대비 +0.0031 미달\n날씨 비율 학습 팔이 최고\nO안과 병행 본선 유지"),
 ("O안 exposure",0.6776,"기하","#0f766e",
  [("어안4 + 깊이","RGB 1920 · 깊이 960","in"),("점군 → 메시","삼각형 표면 만들기","geo"),("픽셀 텍스처","trilinear + 노출 fixed_gain100","geo"),("렌더 + 자차","768 · 구멍 보완","out")],
  "기본값 0.6746 대비 +0.0030 미달\n엣지·배경 움직임은 가장 강함\nG안과 병행 본선 유지"),
 ("L안 GoForward",0.6432,"기하","#9ca3af",
  [("어안4 + 깊이","깊이센서 입력","in"),("가우시안 헤드","G형 예측","learn"),("깊이 구속","중심을 깊이 광선에 묶음 ±0.15m","geo"),("렌더 + 자차","뒤 8m · 위 5m","out")],
  "자유 오프셋(G 대조)을 못 이김\n깊이가 이미 정확해 구속 이득 없음\n기각 · 종료"),
 ("H안 vcam1024s1",0.6423,"기하 · 상한선","#d97706",
  [("어안4 + 깊이1920","RGB·깊이 1920","in"),("점군 기하 감독","감독 1024×576 · stride1","geo"),("장면별 4DGS 학습","6개 런 · 각 20,000스텝","learn"),("렌더 + 자차","768 평가","out")],
  "vcam768 0.6347 대비 +0.0076\n채택 +0.01 미달 · 장면별 학습이라\n실차 실시간 방식 아님"),
 ("F안",0.6314,"기하+생성","#9ca3af",
  [("기하 관측 고정","본 곳은 그대로","geo"),("못 본 곳만 생성","빈 영역만 채움","gen"),("시간 기억","과거 프레임 활용","learn"),("합성 + 자차","관측 보존 합성","out")],
  "구조는 맞았으나 채움 품질 부족\n종료 (warping은 기록만)\nO2·T가 이 방향을 이어받음"),
 ("메인 기하",0.6240,"기하","#8b5cf6",
  [("어안4 + 깊이","깊이센서 입력","in"),("점군 만들기","깊이 → 3D 점","geo"),("가우시안 헤드","color 0.25 + edge 4","learn"),("렌더 + 자차","뒤 8m · 위 5m","out")],
  "기하 기준선\n이후 G·O가 누적·메시로 개선\n단독으로는 구멍·흐림 남음"),
 ("VGGT",0.5787,"기하","#9ca3af",
  [("RGB 영상","깊이센서 입력 슬롯 없음","in"),("VGGT 재구성","pointmap 예측","learn"),("가우시안 렌더","예측 점으로 그림","geo"),("자차 합성","Model3","out")],
  "깊이센서를 못 받아 조건 불리\n센서 깊이를 버리는 구조\n종료 (다시 돌리기 전 경고)"),
 ("N안 LichtFeld",0.5557,"기하","#6b7280",
  [("어안4 + 깊이1920","RGB·깊이 1920","in"),("LichtFeld SLAM","rig GPU SLAM","geo"),("가우시안 지도","depth1920 팔 최고","geo"),("렌더 + 자차","768 평가","out")],
  "0.60 중단 기준 미달\n2차 시도까지 했으나 부족\n기각 · 종료 (GPL 격리)"),
 ("Instant NuRec",0.5150,"기하","#9ca3af",
  [("RGB + 자세","깊이 입력 없음","in"),("피드포워드 가우시안","한 번에 예측","learn"),("확장 학습","상한 0.08m · 200스텝 최고","learn"),("렌더 + 자차","768 평가","out")],
  "깊이센서를 못 씀\n진짜 NuRec(장면별)과 다름\n종료"),
 ("C안 조건 인코더",0.4995,"생성","#dc2626",
  [("어안4 + 깊이1920","카메라·깊이 1920","in"),("DINO + 조건 인코더","숫자지도로 압축 전달","learn"),("SDXL 화면 생성","512 생성 → 768 평가","gen"),("자차 합성","Model3","out")],
  "보강 17개 전부 게이트 미달\n정답 시맨틱을 줘도 동률\n→ 조건 전달이 병목, 기각 · 종료"),
 ("E안 B+C",0.4674,"생성","#9ca3af",
  [("B 윤곽선 + C 숫자지도","두 조건 결합","in"),("마스크 게이트","관측 영역 표시","learn"),("대조학습","맞는/섞은 조건 구분","learn"),("SDXL 생성 + 자차","512 생성 → 768 평가","gen")],
  "B안 0.4662 대비 +0.0012뿐\n표시50은 오히려 하락\n조건이 배치를 못 바꿔 기각 · 종료"),
 ("B안 윤곽선",0.4283,"생성","#9ca3af",
  [("윤곽선 조건","선 그림만 전달","in"),("ControlNet","선 따라가기 학습","learn"),("SDXL 화면 생성","전체를 새로 그림","gen"),("자차 합성","Model3","out")],
  "색·거리 정보가 없어 평균 도로 환각\n옆차·교차로가 사라짐\n종료"),
 ("D안 시맨틱 진단",0.4144,"생성 · 진단","#9ca3af",
  [("정답 시맨틱 지도","종류별 색 지도 제공","diag"),("SDXL 화면 생성","전체를 새로 그림","gen"),("자차 합성","Model3","out"),("진단 전용","채택 후보 아님","diag")],
  "정답 정보를 줘도 배치 실패\n정보 부족이 아니라 생성 방식 한계\n진단 전용"),
]
STYLE={
 'in':   ('#e0f2fe','#0369a1','#075985'),
 'geo':  ('#ccfbf1','#0f766e','#134e4a'),
 'gen':  ('#fee2e2','#dc2626','#7f1d1d'),
 'learn':('#fef3c7','#d97706','#78350f'),
 'out':  ('#ede9fe','#7c3aed','#4c1d95'),
 'diag': ('#ffedd5','#ea580c','#7c2d12'),
}

fig=plt.figure(figsize=(26,31))
fig.patch.set_facecolor('white')
ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis('off')

ax.text(2,98.2,"리얼리티뷰 깊이센서 모드 — 대안 순위 + 조합 상세",fontsize=30,weight='bold',color='#111827',va='center')
ax.text(2,96.3,"공통 조건: 어안 4대 + 깊이센서(깊이만, 시맨틱 정답 금지 · 진단 팔 제외) · 자차 Model3 · 시점 뒤 8m·위 5m · 대표15 SSIM(정답 화면과 닮은 정도) · 대안별 최고 팔 · 2026-12-30 16:03 KST",
        fontsize=13.5,color='#4b5563',va='center')
legend=[("입력","in"),("기하 부품","geo"),("생성 부품","gen"),("학습 부품","learn"),("출력","out"),("정답 제공(진단)","diag")]
lx=2
for txt,st in legend:
    fc,ec,tc=STYLE[st]
    ax.text(lx,94.4,f"  {txt}  ",fontsize=13,weight='bold',color=tc,va='center',
            bbox=dict(boxstyle='round,pad=0.45',facecolor=fc,edgecolor=ec,linewidth=1.4))
    lx+=3.2+0.95*len(txt)
ax.text(98,94.4,"채택 게이트: ΔSSIM +0.01 이상 · 엣지 유지 80% 이상 · 사진 확인",fontsize=13,weight='bold',color='#92400e',ha='right',va='center',
        bbox=dict(boxstyle='round,pad=0.45',facecolor='#fffbeb',edgecolor='#f59e0b',linewidth=1.4))

# column headers
ax.text(2,92.3,"순위 · 점수",fontsize=16,weight='bold',color='#111827',va='center')
ax.text(19,92.3,"어떤 조합으로 했나  (입력 → 부품 → 부품 → 출력, 칩 아래는 세부 조건)",fontsize=16,weight='bold',color='#111827',va='center')
ax.text(74,92.3,"왜 이 점수인가 · 상태",fontsize=16,weight='bold',color='#111827',va='center')

top=90.6; rh=5.45
for i,(name,score,kind,color,chips,why) in enumerate(rows):
    cy=top-rh*i-rh/2
    # band
    ax.add_patch(FancyBboxPatch((1.2,cy-rh/2+0.18),97.6,rh-0.36,boxstyle='round,pad=0.12,rounding_size=0.7',
                                facecolor='#f8fafc' if i%2==0 else 'white',edgecolor='#e5e7eb',linewidth=1.1,zorder=1))
    diag = '진단' in kind
    ax.text(2.2,cy+1.55,f"{i+1}위  {name}",fontsize=16.5,weight='bold',color='#111827',va='center',zorder=3)
    ax.text(2.2,cy+0.15,kind,fontsize=11.5,color='#6b7280',va='center',zorder=3)
    # score bar (scale 0.8 -> 14 width)
    ax.add_patch(FancyBboxPatch((2.2,cy-1.75),14.5,1.05,boxstyle='round,pad=0.05,rounding_size=0.4',
                                facecolor='#e5e7eb',edgecolor='none',zorder=2))
    ax.add_patch(FancyBboxPatch((2.2,cy-1.75),14.5*score/0.8,1.05,boxstyle='round,pad=0.05,rounding_size=0.4',
                                facecolor=color,edgecolor='#92400e' if diag else 'none',linewidth=1.2 if diag else 0,
                                hatch='///' if diag else None,zorder=3))
    ax.text(2.2+14.5*score/0.8+0.5,cy-1.22,f"{score:.4f}",fontsize=15,weight='bold',color='#111827',va='center',zorder=3)
    # chips
    x0=19.0; total=53.5; m=len(chips); slot=total/m
    for j,(title,detail,st) in enumerate(chips):
        fc,ec,tc=STYLE[st]
        cx=x0+slot*j+slot/2; w=slot-1.7
        ax.add_patch(FancyBboxPatch((cx-w/2,cy-1.95),w,3.9,boxstyle='round,pad=0.1,rounding_size=0.7',
                                    facecolor=fc,edgecolor=ec,linewidth=1.7,zorder=2))
        ax.text(cx,cy+0.95,title,ha='center',va='center',fontsize=13.5 if len(title)<=11 else 11.5,
                weight='bold',color=tc,zorder=3)
        # detail wrap by length
        d=detail
        if len(d)>16:
            mid=len(d)//2
            # break near space
            k=d.rfind(' ',0,mid+4)
            if k>4: d=d[:k]+'\n'+d[k+1:]
        ax.text(cx,cy-0.95,d,ha='center',va='center',fontsize=10.5,color=tc,zorder=3,linespacing=1.35)
        if j<m-1:
            ax.annotate('',xy=(x0+slot*(j+1)-0.15,cy),xytext=(x0+slot*(j+1)-1.55,cy),
                        arrowprops=dict(arrowstyle='-|>',color='#334155',lw=2.4),zorder=3)
    ax.text(74,cy,why,fontsize=11.5,color='#374151',va='center',zorder=3,linespacing=1.45)

bot=top-rh*len(rows)
ax.text(2,bot-1.2,
 "읽는 법: 왼쪽이 점수, 가운데가 그 점수를 만든 조합(칩 색 = 부품 종류), 오른쪽이 왜 그 점수인지와 상태예요. 기하 = 측정한 점/면을 재배치 · 생성 = 생성 모델이 새로 그림 · 기하+생성 = 기하 화면 + 생성 보정.\n"
 "주의: 서버·데이터·깊이 격자가 달라 절대값 직접 비교에는 한계가 있어요. 같은 데이터 비교는 O 0.6720 vs G 0.6625. 상위 실제 측정(O2·G·O)은 모두 게이트 미달 팔이라 기본값 G 0.6747 / O 0.6746 유지, O·G 병행.\n"
 "미실행·기록만: I BevGAN · J DreamJEPA · M GRACE(부품) · K MPGS-SLAM · P MoGe-4D · Q AMPS · R DrivENVS · S ARROW. A안은 최종 화면을 못 만드는 부품(의미 BEV, IoU 0.536).",
 fontsize=12.5,color='#92400e',va='top',linespacing=1.55,
 bbox=dict(boxstyle='round,pad=0.7',facecolor='#fffbeb',edgecolor='#f59e0b',linewidth=1.4))

out='/home/hatch/workspace/projects/reality-view-carla/results/2026-12-30_alternatives_ranking/alternatives_ranking_combo_detailed_20261230.png'
plt.savefig(out,dpi=140,bbox_inches='tight')
print(out)
