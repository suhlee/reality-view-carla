import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
for f in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc']:
    try: font_manager.fontManager.addfont(f)
    except Exception as e: print(e)
from matplotlib.font_manager import FontProperties
fp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family']=fp.get_name()
plt.rcParams['axes.unicode_minus']=False

KIND_COLOR={'기하':'#0f766e','생성':'#dc2626','기하+생성':'#7c3aed'}
# name, score, kind, status, color, combo chips [(text, style)] style: in/geo/gen/learn/out/diag
rows=[
 ("T안 오라클",0.7237,"기하+생성","정답 제공·진단 상한","#f59e0b",
  [("어안4+깊이","in"),("지면 아틀라스","geo"),("정답 색 주입","diag"),("렌더+자차","out")]),
 ("O2 FLUX 앙상블",0.6816,"기하+생성","게이트 미달","#7c3aed",
  [("어안4+깊이","in"),("O 메시 렌더","geo"),("FLUX 시드4 평균","gen"),("페더 합성","out")]),
 ("G안",0.6778,"기하","병행·기본 0.6747","#2563eb",
  [("어안4+깊이1920","in"),("점군+과거 누적","geo"),("가우시안 헤드 예측","learn"),("렌더+자차","out")]),
 ("O안",0.6776,"기하","병행·기본 0.6746","#0f766e",
  [("어안4+깊이","in"),("점군→삼각형 메시","geo"),("원본 픽셀 텍스처","geo"),("렌더(구멍 G 채움)","out")]),
 ("L안",0.6432,"기하","기각·종료","#9ca3af",
  [("어안4+깊이","in"),("깊이 구속 가우시안","geo"),("렌더+자차","out")]),
 ("H안 vcam1024s1",0.6423,"기하","장면별 상한선","#d97706",
  [("어안4+깊이","in"),("점군 기하 감독","geo"),("장면별 4DGS 학습","learn"),("렌더+자차","out")]),
 ("F안",0.6314,"기하+생성","종료","#9ca3af",
  [("기하 관측 고정","geo"),("못 본 곳만 생성","gen"),("시간 기억","learn"),("합성+자차","out")]),
 ("메인 기하",0.6240,"기하","기하 기준선","#8b5cf6",
  [("어안4+깊이","in"),("점군 만들기","geo"),("그대로 뿌려 그리기","geo"),("자차 합성","out")]),
 ("VGGT",0.5787,"기하","종료·깊이 입력 불가","#9ca3af",
  [("RGB 영상","in"),("VGGT 재구성","learn"),("렌더+자차","out")]),
 ("N안",0.5557,"기하","기각·종료","#6b7280",
  [("어안4+깊이1920","in"),("LichtFeld SLAM","geo"),("가우시안 지도","geo"),("렌더+자차","out")]),
 ("Instant NuRec",0.5150,"기하","종료·깊이 입력 없음","#9ca3af",
  [("RGB+자세","in"),("피드포워드 가우시안","learn"),("렌더+자차","out")]),
 ("C안",0.4995,"생성","기각·종료","#dc2626",
  [("어안4+깊이","in"),("DINO+조건 인코더","learn"),("SDXL 화면 생성","gen"),("자차 합성","out")]),
 ("E안",0.4674,"생성","기각·종료","#9ca3af",
  [("B 윤곽선","gen"),("C 숫자지도","learn"),("마스크게이트·대조학습","learn"),("SDXL 생성","gen")]),
 ("B안",0.4283,"생성","종료","#9ca3af",
  [("윤곽선 조건","in"),("ControlNet","learn"),("SDXL 화면 생성","gen"),("자차 합성","out")]),
 ("D안",0.4144,"생성","진단 전용","#9ca3af",
  [("정답 시맨틱 지도","diag"),("SDXL 화면 생성","gen"),("자차 합성","out")]),
]
STYLE={
 'in':   ('#e0f2fe','#0369a1','#075985'),
 'geo':  ('#ccfbf1','#0f766e','#134e4a'),
 'gen':  ('#fee2e2','#dc2626','#7f1d1d'),
 'learn':('#fef3c7','#d97706','#78350f'),
 'out':  ('#ede9fe','#7c3aed','#4c1d95'),
 'diag': ('#ffedd5','#ea580c','#7c2d12'),
}

fig=plt.figure(figsize=(24,15.5))
fig.patch.set_facecolor('white')
# left ranking axis, right combo axis (same y)
ax=fig.add_axes([0.115,0.10,0.34,0.76]); ax.set_facecolor('white')
ax2=fig.add_axes([0.505,0.10,0.48,0.76]); ax2.set_facecolor('#f8fafc')
n=len(rows); y=list(range(n))[::-1]
for yi,(name,score,kind,status,color,combo) in zip(y,rows):
    diag=name.startswith('T안 오라클')
    ax.barh(yi,score,height=0.56,color=color,edgecolor='#92400e' if diag else 'none',
            linewidth=1.2 if diag else 0,hatch='///' if diag else None,zorder=3)
    ax.text(-0.015,yi,f"{n-yi}위 {name}",ha='right',va='center',fontsize=15,weight='bold',color='#111827')
    ax.text(score+0.012,yi+0.13,f"{score:.4f}",ha='left',va='center',fontsize=16,weight='bold',color='#111827')
    ax.text(score+0.012,yi-0.24,status,ha='left',va='center',fontsize=10.5,color='#6b7280')
    # kind badge inside bar left
    ax.text(0.012,yi,kind,ha='left',va='center',fontsize=10,weight='bold',color='white',
            bbox=dict(boxstyle='round,pad=0.28',facecolor=KIND_COLOR[kind],edgecolor='none'),zorder=4)
ax.set_xlim(0,0.90); ax.set_ylim(-0.8,n-0.2)
ax.set_xticks([0,0.2,0.4,0.6,0.8]); ax.tick_params(axis='x',labelsize=12,colors='#6b7280')
ax.set_yticks([])
for s in ['top','right','left']: ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color('#d1d5db')
ax.xaxis.grid(True,color='#e5e7eb',linewidth=0.8); ax.set_axisbelow(True)
ax.set_title("순위 · 대표15 SSIM",loc='left',fontsize=19,weight='bold',color='#111827',pad=12)

ax2.set_xlim(0,100); ax2.set_ylim(-0.8,n-0.2); ax2.axis('off')
ax2.set_title("어떤 조합으로 했나  (입력 → 부품 → 부품 → 출력)",loc='left',fontsize=19,weight='bold',color='#111827',pad=12)
for yi,(name,score,kind,status,color,combo) in zip(y,rows):
    # row band
    if yi%2==0:
        ax2.add_patch(FancyBboxPatch((0.3,yi-0.42),99.4,0.84,boxstyle='round,pad=0.15,rounding_size=0.6',
                                     facecolor='white',edgecolor='#e5e7eb',linewidth=1,zorder=1))
    m=len(combo); slot=98.0/m
    for i,(txt,st) in enumerate(combo):
        fc,ec,tc=STYLE[st]
        cx=1.0+slot*i+slot/2
        w=slot-3.2
        ax2.add_patch(FancyBboxPatch((cx-w/2,yi-0.30),w,0.60,boxstyle='round,pad=0.12,rounding_size=0.55',
                                     facecolor=fc,edgecolor=ec,linewidth=1.6,zorder=2))
        fs=13.5 if len(txt)<=9 else (12 if len(txt)<=13 else 10.5)
        ax2.text(cx,yi,txt,ha='center',va='center',fontsize=fs,weight='bold',color=tc,zorder=3)
        if i<m-1:
            ax2.annotate('',xy=(1.0+slot*(i+1)-0.4,yi),xytext=(1.0+slot*(i+1)-2.8,yi),
                         arrowprops=dict(arrowstyle='-|>',color='#334155',lw=2.2),zorder=3)

fig.text(0.035,0.965,"리얼리티뷰 깊이센서 모드 — 대안 순위 + 조합",fontsize=27,weight='bold',color='#111827')
fig.text(0.035,0.935,"어안 4대 + 깊이센서 · 대표15 SSIM (정답 화면과 닮은 정도, 높을수록 좋음) · 대안별 최고 측정값 · 2026-12-30 16:02 KST 갱신 (H vcam1024s1 0.6423 · E 0.4674 기각 반영)",
         fontsize=13.5,color='#4b5563')
legend=[("입력","in"),("기하 부품","geo"),("생성 부품","gen"),("학습 부품","learn"),("출력","out"),("정답 제공(진단)","diag")]
lx=0.035
for txt,st in legend:
    fc,ec,tc=STYLE[st]
    fig.text(lx,0.905,f"  {txt}  ",fontsize=12.5,weight='bold',color=tc,
             bbox=dict(boxstyle='round,pad=0.45',facecolor=fc,edgecolor=ec,linewidth=1.4))
    lx+=0.022+0.0115*len(txt)
fig.text(0.035,0.025,
 "읽는 법: 왼쪽 막대가 점수, 오른쪽이 그 점수를 만든 조합이에요. 기하 = 측정한 점/면을 재배치, 생성 = 생성 모델이 새로 그림, 기하+생성 = 기하 화면 + 생성 보정.\n"
 "주의: 서버·데이터·깊이 격자가 달라 절대값 직접 비교에는 한계가 있어요. 같은 데이터 비교 O 0.6720 vs G 0.6625. 상위 실제 측정(O2·G·O)은 모두 채택 게이트(+0.01) 미달 팔이라 기본값 G 0.6747 / O 0.6746 유지.\n"
 "T 오라클 0.7237은 정답을 준 진단 상한(채택 후보 아님). H는 장면별 학습 상한선이라 실차 실시간 방식이 아니에요. 미실행: I BevGAN · J DreamJEPA · M GRACE(부품) · K/P/Q/R/S 기록만. A안은 부품(IoU 0.536).",
 fontsize=12,color='#92400e',
 bbox=dict(boxstyle='round,pad=0.65',facecolor='#fffbeb',edgecolor='#f59e0b'))
out='/home/hatch/workspace/projects/reality-view-carla/results/2026-12-30_alternatives_ranking/alternatives_ranking_combo_20261230.png'
plt.savefig(out,dpi=140,bbox_inches='tight')
print(out)
