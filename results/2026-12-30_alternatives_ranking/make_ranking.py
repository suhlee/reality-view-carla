import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc']:
    try: font_manager.fontManager.addfont(f)
    except Exception as e: print(e)
from matplotlib.font_manager import FontProperties
fp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family']=fp.get_name()
plt.rcParams['axes.unicode_minus']=False

# name, score, kind(기하/생성/기하+생성), desc, status, color
KIND_COLOR={'기하':'#0f766e','생성':'#dc2626','기하+생성':'#7c3aed'}
rows=[
 ("T안 오라클",0.7237,"기하+생성","3D 공간 생성 진단 상한 · 정답 색을 못 본 768 아틀라스 셀에 주입 · 3단계 UNet 0.6803 미달·확산 학습 중","정답 제공 · 진단 상한","#f59e0b"),
 ("O2 FLUX 앙상블",0.6816,"기하+생성","O 기하 렌더 + FLUX 시드4 평균·페더48px 30% (O 하위, Q10) · 끝단 추정 단일시드 약5.4초/장·시드4 약13.5초/장","게이트 미달·표시50 동률","#7c3aed"),
 ("G안",0.6778,"기하","피드포워드 3DGS · 날씨데이터 팔(기본 0.6747) · 헤드+렌더 301ms/장 · 전체 11.179초","병행 · 게이트 미달","#2563eb"),
 ("O안",0.6776,"기하","메시(삼각형 면)+원본 픽셀 텍스처 · 노출보정 팔 (기본 0.6746)","병행 · 노출보정 미채택","#0f766e"),
 ("L안",0.6432,"기하","깊이 구속 가우시안","기각·종료","#9ca3af"),
 ("H안 vcam768",0.6347,"기하","4D 가우시안 DriveStudio · 감독 768","일시정지(FLUX 뒤) · 장면별 상한선","#d97706"),
 ("F안",0.6314,"기하+생성","관측 영역은 기하로 고정 + 못 본 영역만 생성 채움 + 시간 기억","종료","#9ca3af"),
 ("메인 기하",0.6240,"기하","측정한 점들을 그대로 후방 시점에 뿌려 그림 · 색 진폭 0.25+엣지 손실","기하 기준선","#8b5cf6"),
 ("VGGT",0.5787,"기하","피드포워드 재구성 (깊이 입력 불가)","종료","#9ca3af"),
 ("N안",0.5557,"기하","LichtFeld GPU SLAM · 깊이1920 팔","기각·종료","#6b7280"),
 ("Instant NuRec",0.5150,"기하","피드포워드 RGB+자세 (깊이 입력 없음)","종료","#9ca3af"),
 ("C안",0.4995,"생성","학습 조건 인코더+SDXL · 17번 깊이1920 최고","기각 정리 (2026-12-30)","#dc2626"),
 ("E안",0.4669,"생성","B 윤곽선+C 숫자지도 결합 · 마스크 게이트 구조변경 (대조학습 중)","게이트 미달","#9ca3af"),
 ("B안",0.4283,"생성","SDXL 윤곽선 조건 · ControlNet","종료","#9ca3af"),
 ("D안",0.4144,"생성","정답 시맨틱 지도 상한 (진단 전용)","진단 전용","#9ca3af"),
]
fig,ax=plt.subplots(figsize=(17,14.0))
fig.patch.set_facecolor('white'); ax.set_facecolor('white')
y=list(range(len(rows)))[::-1]
for yi,(name,score,kind,desc,status,color) in zip(y,rows):
    is_diagnostic = name.startswith('T안 오라클')
    ax.barh(yi,score,height=0.58,color=color,edgecolor='#92400e' if is_diagnostic else 'none',
            linewidth=1.2 if is_diagnostic else 0,hatch='///' if is_diagnostic else None)
    ax.text(-0.082,yi+0.12,f"{len(rows)-yi}위  {name}",ha='right',va='center',fontsize=15,weight='bold',color='#111827')
    ax.text(-0.038,yi+0.12,kind,ha='center',va='center',fontsize=10.5 if len(kind)>2 else 12,weight='bold',color='white',
            bbox=dict(boxstyle='round,pad=0.35',facecolor=KIND_COLOR[kind],edgecolor='none'))
    ax.text(0.005,yi-0.42,desc,ha='left',va='center',fontsize=11,color='#374151')
    ax.text(score+0.008,yi+0.10,f"{score:.4f}",ha='left',va='center',fontsize=16,weight='bold',color='#111827')
    ax.text(score+0.008,yi-0.28,status,ha='left',va='center',fontsize=11,color='#6b7280')
ax.set_xlim(-0.30,0.88); ax.set_ylim(-1.1,len(rows)-0.2)
ax.set_xticks([0,0.2,0.4,0.6]); ax.tick_params(axis='x',labelsize=12,colors='#6b7280')
ax.set_yticks([])
for s in ['top','right','left']: ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color('#d1d5db')
ax.xaxis.grid(True,color='#e5e7eb',linewidth=0.8); ax.set_axisbelow(True)
ax.set_title("리얼리티뷰 깊이센서 모드 — 대안 순위 (전체 갱신)",loc='left',fontsize=24,weight='bold',color='#111827',pad=38)
fig.text(0.07,0.945,"어안 4대 + 깊이센서 · 대표15 SSIM (정답 화면과 닮은 정도, 높을수록 좋음) · 대안별 최고 측정값 · 2026-12-30 09:31 KST",fontsize=13,color='#4b5563')
fig.text(0.07,0.918,"종류 표시:  기하 = 카메라·깊이로 측정한 점/면을 후방 시점으로 재배치해 그림 (없는 곳은 비거나 뭉개짐)   ·   생성 = 생성 모델이 화면을 새로 그림 (그럴듯하지만 환각 가능)   ·   기하+생성 = 기하 화면 + 생성 보정",
 fontsize=12.5,color='#111827',weight='bold',
 bbox=dict(boxstyle='round,pad=0.55',facecolor='#eff6ff',edgecolor='#93c5fd'))
fig.text(0.07,0.875,
 "메인기하 · F · G · O 차이:   메인 기하 = 측정한 점들을 그대로 뿌림 (구멍·성김, 기준선)   ·   G안 = 점마다 학습된 가우시안(작은 번진 덩어리)의 크기·투명도·색을 한 번에 예측 + 과거 프레임 누적\n"
 "O안 = 점들을 삼각형 메시 면으로 잇고 원본 사진 픽셀을 텍스처로 입힘 (구멍은 G 채움)   ·   F안 = 관측 영역은 기하로 고정하고 못 본 영역만 생성 모델로 채움 + 시간 기억 (기하+생성)",
 fontsize=12.5,color='#111827',weight='bold',
 bbox=dict(boxstyle='round,pad=0.55',facecolor='#ecfdf5',edgecolor='#6ee7b7'))
fig.text(0.07,0.025,
 "속도 주의: G 301ms는 점 구성·특징·과거 병합을 제외한 헤드+렌더 구간이라 끝단이 아니에요. 전체 기존 측정은 11.179초/프레임이지만 과거 병합 5.162초가 지배해 실차 속도 판단에는 못 써요. O2 약2.7초는 FLUX 생성만 추정한 값이라, O 기하 입력 2.706초를 더한 끝단 추정치는 단일시드 약5.4초·시드4 약13.5초예요(서버·조건이 달라 직접 측정은 아니에요).\n"
 "주의: 서버·수집 데이터·깊이 격자가 달라 절대값 직접 비교에는 한계가 있어요. 같은 데이터 직접 비교에서는 O 0.6720 vs G 0.6625로 O가 우세했고, G·O 병행 결정(2026-12-29) 유지 중이에요.\n"
 "실제 측정 상위 3개(O2 FLUX 앙상블·G 날씨데이터·O 노출보정)는 모두 채택 게이트(+0.01) 미달 팔이라 기본값은 G 0.6747 / O 0.6746 그대로예요. H안은 장면마다 따로 학습한 상한선이라 일반화 점수가 아니에요.\n맨 위 T안 오라클 0.7237은 H안처럼 일단 표에 넣은 진단 상한이에요. 정답을 제공한 값이라 채택 후보가 아니고, FLUX 2단계 0.6613·UNet 3단계 0.6803(기준 0.6863) 게이트 미달, 작은 확산 모델 학습 중이에요. O2 Q1 0.6789·Q2 0.6780·Q3 0.6781도 게이트 미달(합성 천장), Q4 진행 중.\n"
 "미실행: I BevGAN · J DreamJEPA · M GRACE · K MPGS-SLAM(보류) · P MoGe-4D · Q AMPS(보류) · R DrivENVS · S ARROW (기록만). A안은 부품(IoU 0.536)이라 SSIM 순위에 없어요.",
 fontsize=11.5,color='#92400e',
 bbox=dict(boxstyle='round,pad=0.7',facecolor='#fffbeb',edgecolor='#f59e0b'))
plt.tight_layout(rect=[0.17,0.125,0.99,0.86])
out='/home/hatch/workspace/projects/reality-view-carla/results/2026-12-30_alternatives_ranking/alternatives_ranking_20261230.png'
plt.savefig(out,dpi=150,bbox_inches='tight')
print(out)
