"""차체 가림 1차 정량화 (합성 기하 모델, 2026-12-15).

가정:
- 차체 = 2-box 근사: 하부(전장 4.72m x 전폭 1.85m, 높이 0.95m)
  + 캐빈(x -1.25..0.95, 폭 1.70m, 높이 1.44m). Model3급 치수.
- 카메라 = 현재 rig.yaml: front(2.0,0,1.5) rear(-2.2,0,1.5)
  left(0,-1.0,1.5) right(0,1.0,1.5), 어안 4대.
- 지면 평면(z=0)의 점이 어느 카메라에서든 차체를 통과하지 않고
  보이는지를 광선-박스 교차로 판정. FOV 190도 제한과 해상도는
  적용하지 않음(기하 가림만). 차체 footprint 자체는 렌더링으로
  대체되는 영역이라 분모에서 제외.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap

RES = 0.02
HX, HY = 2.36, 0.925
BOXES = [(-2.36, 2.36, -0.925, 0.925, 0.95),
         (-1.25, 0.95, -0.85, 0.85, 1.44)]
CAMS = {"front": (2.0, 0.0, 1.5), "rear": (-2.2, 0.0, 1.5),
        "left": (0.0, -1.0, 1.5), "right": (0.0, 1.0, 1.5)}

xs = np.arange(-5, 5 + RES, RES); ys = np.arange(-5, 5 + RES, RES)
X, Y = np.meshgrid(xs, ys)
inside = (np.abs(X) <= HX) & (np.abs(Y) <= HY)
dist = np.hypot(np.maximum(np.abs(X) - HX, 0), np.maximum(np.abs(Y) - HY, 0))

def interval(c, P, a, b):
    d = P - c; nz = np.abs(d) > 1e-9
    t1 = np.where(nz, (a - c) / np.where(nz, d, 1), 0)
    t2 = np.where(nz, (b - c) / np.where(nz, d, 1), 0)
    lo = np.where(nz, np.minimum(t1, t2), np.where((c > a) & (c < b), -1e9, 1e9))
    hi = np.where(nz, np.maximum(t1, t2), np.where((c > a) & (c < b), 1e9, -1e9))
    return lo, hi

def visible(cam):
    cx, cy, cz = cam; blocked = np.zeros_like(inside)
    for xmin, xmax, ymin, ymax, h in BOXES:
        tstart = 1 - h / cz if cz > h else 0.001
        lox, hix = interval(cx, X, xmin, xmax)
        loy, hiy = interval(cy, Y, ymin, ymax)
        lo = np.maximum(np.maximum(lox, loy), tstart)
        hi = np.minimum(np.minimum(hix, hiy), 1.0)
        blocked |= lo < hi - 1e-9
    return ~blocked

def evaluate(cams):
    v = np.zeros_like(inside)
    for c in cams.values():
        v |= visible(c)
    out = {}
    for dmax in (0.5, 1.0, 3.0):
        m = (~inside) & (dist <= dmax)
        out[f"band_0_{dmax}m"] = {
            "visible_pct": round(100 * float(v[m].mean()), 1),
            "blind_m2": round(float((m & ~v).sum() * RES * RES), 2)}
    for name, cond, coord in [
            ("front", (np.abs(Y) < RES / 2) & (X > HX), X - HX),
            ("rear", (np.abs(Y) < RES / 2) & (X < -HX), -X - HX),
            ("side", (np.abs(X) < RES / 2) & (Y > HY), Y - HY)]:
        blind = cond & ~v
        out[f"{name}_blind_width_m"] = round(float(coord[blind].max()), 2) if blind.any() else 0.0
    return v, out

vis, current = evaluate(CAMS)
_, lower = evaluate({k: (x, y, 1.3) for k, (x, y, z) in CAMS.items()})
_, edge = evaluate({"front": (2.36, 0, 0.75), "rear": (-2.36, 0, 0.85),
                    "left": (0.85, -1.0, 1.05), "right": (0.85, 1.0, 1.05)})
result = {"assumptions": "2-box body 4.72x1.85m, lower h0.95 + cabin h1.44; "
          "current rig cameras; ground plane only; FOV/resolution not applied; "
          "footprint excluded (rendered car body)",
          "current_rig": current, "cameras_z1.3": lower,
          "cameras_at_body_surface": edge}
print(json.dumps(result, ensure_ascii=False, indent=2))
with open("report.json", "w") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

# 그림: 0=보임, 1=가림, 2=차체 footprint
img = np.zeros_like(X, dtype=int)
img[(~inside) & ~vis] = 1
img[inside] = 2
from matplotlib import font_manager
font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.family"] = font_manager.FontProperties(
    fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()
fig, ax = plt.subplots(figsize=(7.2, 7.2), dpi=160)
ax.imshow(img, origin="lower", extent=[-5, 5, -5, 5],
          cmap=ListedColormap(["#dcefe2", "#e5484d", "#3a3f4a"]),
          interpolation="nearest")
ax.add_patch(Rectangle((-HX, -HY), 2 * HX, 2 * HY, fill=False,
                       edgecolor="white", lw=1.2))
for name, (cx, cy, cz) in CAMS.items():
    ax.plot(cx, cy, "o", color="#ffd60a", ms=7, mec="black")
    ax.annotate(name, (cx, cy), textcoords="offset points",
                xytext=(6, 6), fontsize=9, color="black")
ax.annotate("앞 가림 띠 0.62m", (HX + 0.31, 1.18), ha="center", fontsize=10,
            color="#7a0c10", fontweight="bold")
ax.annotate("뒤 0.26m", (-HX - 0.13, 1.18), ha="center", fontsize=10,
            color="#7a0c10", fontweight="bold")
ax.set_xlabel("x 전방 (m)"); ax.set_ylabel("y 오른쪽 (m)")
ax.set_title("차체 가림 지도 — 어안 4대 현재 rig (합성 기하 모델)\n"
             "빨강=어느 카메라도 직접 못 보는 지면, 회색=차체(모델 렌더링 영역)",
             fontsize=11)
ax.set_xlim(-4.5, 4.5); ax.set_ylim(-3.2, 3.2); ax.set_aspect("equal")
fig.tight_layout(); fig.savefig("occlusion_map.png")
print("saved occlusion_map.png, report.json")
