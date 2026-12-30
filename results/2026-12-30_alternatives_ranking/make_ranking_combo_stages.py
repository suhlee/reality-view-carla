import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
for f in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc']:
    try: font_manager.fontManager.addfont(f)
    except Exception: pass
from matplotlib.font_manager import FontProperties
fp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family']=fp.get_name(); plt.rcParams['axes.unicode_minus']=False
KIND={'기하':'#0f766e','생성':'#dc2626','기하+생성':'#7c3aed'}
# stages: (text, style) in/geo/gen/learn/out/diag ; 실제 파이프라인을 4칸으로 뭉개지 않고 단계별로 펼침
rows=[
 ("T안 오라클",0.7237,"기하+생성","정답 제공·진단 상한","#f59e0b",
  [("어안4\nRGB1920","in"),("깊이센서\n1920","in"),("점군\n투영","geo"),("지면 아틀라스\n768·±15m","geo"),("관측 셀\n고정","geo"),("빈칸에\n정답 색 주입","diag"),("비지면\n메시 유지","geo"),("뒤8m·위5m\n렌더768","out"),("Model3\n자차 합성","out")]),
 ("O2 FLUX 앙상블",0.6816,"기하+생성","게이트 미달","#7c3aed",
  [("어안4\nRGB1920","in"),("깊이센서","in"),("점군\n만들기","geo"),("삼각형\n메시","geo"),("원본 픽셀\n텍스처","geo"),("O 화면\n렌더","geo"),("구멍·흐림\n마스크","geo"),("FLUX schnell\n4스텝·강도0.7","gen"),("시드4\n평균","gen"),("feather48_a30\n합성","out")]),
 ("G안",0.6778,"기하","병행·기본 0.6747","#2563eb",
  [("어안4\nRGB1920","in"),("깊이센서\n1920","in"),("점군\n만들기","geo"),("과거 4프레임\n누적·cap300k","geo"),("36차원\n특징","learn"),("헤드: 크기·\n투명도·색 예측","learn"),("alpha0\nscale08","learn"),("가우시안\n렌더768","out"),("Model3\n자차 합성","out")]),
 ("O안",0.6776,"기하","병행·기본 0.6746","#0f766e",
  [("어안4\nRGB1920","in"),("깊이센서\n960","in"),("점군\n만들기","geo"),("삼각형\n메시","geo"),("원본 픽셀\n텍스처","geo"),("픽셀 삼선형\n보간","geo"),("노출 보정\n(최고 팔)","geo"),("렌더768\n구멍은 G 채움","out"),("Model3\n자차 합성","out")]),
 ("L안",0.6432,"기하","기각·종료","#9ca3af",
  [("어안4\nRGB","in"),("깊이센서","in"),("점군\n만들기","geo"),("깊이 구속\n가우시안 배치","geo"),("가우시안\n렌더","out"),("Model3\n자차 합성","out")]),
 ("H안 vcam1024s1",0.6423,"기하","장면별 상한선","#d97706",
  [("어안4\nRGB1920","in"),("깊이센서\n1920","in"),("점군\n만들기","geo"),("점군 기하\n감독 렌더1024","geo"),("장면별 4DGS\n20,000스텝 학습","learn"),("시간축\n가우시안","learn"),("렌더768","out"),("Model3\n자차 합성","out")]),
 ("F안",0.6314,"기하+생성","종료","#9ca3af",
  [("어안4+깊이","in"),("기하 화면\n관측 영역","geo"),("관측 고정\n마스크","geo"),("못 본 곳만\n생성","gen"),("시간 기억\n과거 참조","learn"),("관측+생성\n합성","out"),("Model3\n자차 합성","out")]),
 ("메인 기하",0.6240,"기하","기하 기준선","#8b5cf6",
  [("어안4\nRGB","in"),("깊이센서","in"),("점군\n만들기","geo"),("과거 프레임\n누적","geo"),("점 그대로\n뿌려 그리기","geo"),("구멍\n채움","geo"),("Model3\n자차 합성","out")]),
 ("VGGT",0.5787,"기하","종료·깊이 입력 불가","#9ca3af",
  [("RGB 영상\n(깊이 없음)","in"),("VGGT 특징\n추출","learn"),("카메라·깊이·\n점맵 예측","learn"),("점군\n재구성","geo"),("렌더","out"),("Model3\n자차 합성","out")]),
 ("N안",0.5557,"기하","기각·종료","#6b7280",
  [("어안4\nRGB1920","in"),("깊이센서\n1920","in"),("LichtFeld\nSLAM 추적","geo"),("가우시안 지도\n구축","geo"),("지도에서\n렌더","out"),("Model3\n자차 합성","out")]),
 ("Instant NuRec",0.5150,"기하","종료·깊이 입력 없음","#9ca3af",
  [("RGB 영상","in"),("카메라\n자세 입력","in"),("피드포워드\n특징 추출","learn"),("가우시안\n예측","learn"),("렌더","out"),("Model3\n자차 합성","out")]),
 ("C안",0.4995,"생성","기각·종료","#dc2626",
  [("어안4\nRGB1920","in"),("깊이센서\n1920","in"),("DINO 특징\n추출","learn"),("학습 조건\n인코더","learn"),("SDXL 생성\n512×288","gen"),("768로 확대\n평가","out"),("Model3\n자차 합성","out")]),
 ("E안",0.4674,"생성","기각·종료","#9ca3af",
  [("어안4+깊이\n1920","in"),("B안 윤곽선\n조건","gen"),("C안 숫자지도\n조건","learn"),("마스크 게이트\n조건 세기 조절","learn"),("대조학습\n조건 구분 훈련","learn"),("SDXL 생성\n512×288","gen"),("Model3\n자차 합성","out")]),
 ("B안",0.4283,"생성","종료","#9ca3af",
  [("어안4\nRGB","in"),("윤곽선\n추출","geo"),("ControlNet\n조건 입력","learn"),("SDXL 화면\n생성","gen"),("Model3\n자차 합성","out")]),
 ("D안",0.4144,"생성","진단 전용","#9ca3af",
  [("정답 시맨틱\n지도 제공","diag"),("조건\n인코딩","learn"),("SDXL 화면\n생성","gen"),("Model3\n자차 합성","out")]),
]
STYLE={'in':('#e0f2fe','#0369a1','#075985'),'geo':('#ccfbf1','#0f766e','#134e4a'),
'gen':('#fee2e2','#dc2626','#7f1d1d'),'learn':('#fef3c7','#d97706','#78350f'),
'out':('#ede9fe','#7c3aed','#4c1d95'),'diag':('#ffedd5','#ea580c','#7c2d12')}
fig=plt.figure(figsize=(30,17)); fig.patch.set_facecolor('white')
ax=fig.add_axes([0.095,0.10,0.245,0.76]); ax2=fig.add_axes([0.385,0.10,0.60,0.76])
ax2.set_facecolor('#f8fafc')
n=len(rows); y=list(range(n))[::-1]
for yi,(name,score,kind,status,color,combo) in zip(y,rows):
    diag=name.startswith('T안 오라클')
    ax.barh(yi,score,height=0.56,color=color,edgecolor='#92400e' if diag else 'none',
            linewidth=1.2 if diag else 0,hatch='///' if diag else None,zorder=3)
    ax.text(-0.015,yi,f"{n-yi}위 {name}",ha='right',va='center',fontsize=15,weight='bold',color='#111827')
    ax.text(score+0.012,yi+0.13,f"{score:.4f}",ha='left',va='center',fontsize=16,weight='bold',color='#111827')
    ax.text(score+0.012,yi-0.24,status,ha='left',va='center',fontsize=10.5,color='#6b7280')
    ax.text(0.012,yi,kind,ha='left',va='center',fontsize=10,weight='bold',color='white',
            bbox=dict(boxstyle='round,pad=0.28',facecolor=KIND[kind],edgecolor='none'),zorder=4)
ax.set_xlim(0,0.90); ax.set_ylim(-0.8,n-0.2); ax.set_xticks([0,0.2,0.4,0.6,0.8])
ax.tick_params(axis='x',labelsize=12,colors='#6b7280'); ax.set_yticks([])
for s in ['top','right','left']: ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color('#d1d5db'); ax.xaxis.grid(True,color='#e5e7eb',linewidth=0.8); ax.set_axisbelow(True)
ax.set_title("순위 · 대표15 SSIM",loc='left',fontsize=19,weight='bold',color='#111827',pad=12)
ax2.set_xlim(0,100); ax2.set_ylim(-0.8,n-0.2); ax2.axis('off')
ax2.set_title("실제 파이프라인 단계 전부 (4칸으로 뭉개지 않음 · 단계 수는 안마다 다름)",loc='left',fontsize=19,weight='bold',color='#111827',pad=12)
for yi,(name,score,kind,status,color,combo) in zip(y,rows):
    if yi%2==0:
        ax2.add_patch(FancyBboxPatch((0.3,yi-0.44),99.4,0.88,boxstyle='round,pad=0.15,rounding_size=0.6',
                                     facecolor='white',edgecolor='#e5e7eb',linewidth=1,zorder=1))
    m=len(combo); slot=98.0/m
    for i,(txt,st) in enumerate(combo):
        fc,ec,tc=STYLE[st]; cx=1.0+slot*i+slot/2; w=slot-2.0
        ax2.add_patch(FancyBboxPatch((cx-w/2,yi-0.34),w,0.68,boxstyle='round,pad=0.10,rounding_size=0.5',
                                     facecolor=fc,edgecolor=ec,linewidth=1.5,zorder=2))
        fs=11.5 if m<=6 else (10.5 if m<=8 else 9.5)
        ax2.text(cx,yi,txt,ha='center',va='center',fontsize=fs,weight='bold',color=tc,zorder=3,linespacing=1.25)
        if i<m-1:
            ax2.annotate('',xy=(1.0+slot*(i+1)-0.2,yi),xytext=(1.0+slot*(i+1)-1.8,yi),
                         arrowprops=dict(arrowstyle='-|>',color='#334155',lw=2.0),zorder=3)
fig.text(0.028,0.965,"리얼리티뷰 깊이센서 모드 — 대안 순위 + 파이프라인 단계 상세",fontsize=28,weight='bold',color='#111827')
fig.text(0.028,0.938,"어안 4대 + 깊이센서 · 대표15 SSIM (정답 화면과 닮은 정도, 높을수록 좋음) · 대안별 최고 측정값 · 2026-12-30 16:06 KST 요청 반영 (이전 조합 그림 형식 유지, 단계만 펼침)",
         fontsize=14,color='#4b5563')
legend=[("입력","in"),("기하 부품","geo"),("생성 부품","gen"),("학습 부품","learn"),("출력","out"),("정답 제공(진단)","diag")]
lx=0.028
for txt,st in legend:
    fc,ec,tc=STYLE[st]
    fig.text(lx,0.908,f"  {txt}  ",fontsize=13,weight='bold',color=tc,
             bbox=dict(boxstyle='round,pad=0.45',facecolor=fc,edgecolor=ec,linewidth=1.4))
    lx+=0.018+0.0092*len(txt)
fig.text(0.028,0.022,
 "읽는 법: 왼쪽 막대가 점수, 오른쪽이 그 점수를 만든 실제 단계 순서예요. 단계 수는 안마다 달라요 (D안 4단계 ~ O2 10단계). 기하 = 측정한 점/면을 재배치, 생성 = 생성 모델이 새로 그림, 기하+생성 = 기하 화면 + 생성 보정.\n"
 "주의: 서버·데이터·깊이 격자가 달라 절대값 직접 비교에는 한계가 있어요. 같은 데이터 비교 O 0.6720 vs G 0.6625. 상위 실제 측정(O2·G·O)은 모두 채택 게이트(+0.01) 미달 팔이라 기본값 G 0.6747 / O 0.6746 유지.\n"
 "T 오라클 0.7237은 정답을 준 진단 상한(채택 후보 아님). H는 장면별 학습 상한선이라 실차 실시간 방식이 아니에요. 미실행: I BevGAN · J DreamJEPA · M GRACE(부품) · K/P/Q/R/S 기록만. A안은 부품(IoU 0.536).",
 fontsize=12.5,color='#92400e',bbox=dict(boxstyle='round,pad=0.65',facecolor='#fffbeb',edgecolor='#f59e0b'))
out='/home/hatch/workspace/projects/reality-view-carla/results/2026-12-30_alternatives_ranking/alternatives_ranking_combo_stages_20261230.png'
plt.savefig(out,dpi=140,bbox_inches='tight'); print(out)
