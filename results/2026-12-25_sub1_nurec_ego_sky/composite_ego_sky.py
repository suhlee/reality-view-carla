#!/usr/bin/env python3
"""서브1 NuRec 기존 GT시점 렌더에 자차(절차적 ego)+하늘 합성 재평가. CPU 전용.
팔: base / ego / sky / ego+sky. 3대·5대 각각 18프레임.
하늘: 렌더 배경색(0.62,0.75,0.88)에 가까운 픽셀을 하늘/미커버로 보고
ClearNoon 일반 수직 그라데이션으로 교체(깃털 블렌드). GT 색은 쓰지 않음.
자차: geo_ego.draw_ego_v2 절차적 메시(추출 자산이 서브1에 없어 폴백, 명시).
"""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.expanduser("~/carla-work/reality-view-carla"))
from geo_ego import draw_ego_v2  # noqa

RENDER = os.path.expanduser("~/carla-work/nurec-render")
CLIP = os.path.expanduser("~/carla-work/nurec-data/town10_clear/clip00")
OUT = os.path.expanduser("~/carla-work/nurec-ego-sky")
os.makedirs(OUT, exist_ok=True)
BG = np.array([0.62, 0.75, 0.88], np.float32)


def box(x, k=11):
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    c = np.pad(np.cumsum(xp, axis=0), ((1, 0), (0, 0)))
    x = (c[k:] - c[:-k]) / k
    c = np.pad(np.cumsum(x, axis=1), ((0, 0), (1, 0)))
    return (c[:, k:] - c[:, :-k]) / k


def ssim(a, b):
    def ch(x, y):
        C1, C2 = 0.01**2, 0.03**2
        mx, my = box(x), box(y)
        vx, vy = box(x*x)-mx*mx, box(y*y)-my*my
        cov = box(x*y)-mx*my
        return float((((2*mx*my+C1)*(2*cov+C2))/((mx*mx+my*my+C1)*(vx+vy+C2))).mean())
    return float(np.mean([ch(a[..., c], b[..., c]) for c in range(3)]))


def edge(a, b):
    def grad(x):
        g = x.mean(axis=2); gx = np.zeros_like(g); gy = np.zeros_like(g)
        gx[:, 1:-1] = g[:, 2:]-g[:, :-2]; gy[1:-1, :] = g[2:, :]-g[:-2, :]
        return np.hypot(gx, gy)
    ga, gb = grad(a), grad(b)
    m = gb > np.percentile(gb, 90)
    return float(ga[m].mean()/max(gb[m].mean(), 1e-9))


def sky_gradient(h, w):
    # ClearNoon 일반 하늘: 지평선 옅은 하늘색 -> 천정 진한 파랑
    top = np.array([0.30, 0.52, 0.82], np.float32)
    hor = np.array([0.78, 0.86, 0.94], np.float32)
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    g = top[None, None, :]*(1-t) + hor[None, None, :]*t
    return np.repeat(g, w, axis=1)


def add_sky(img):
    h, w = img.shape[:2]
    dist = np.linalg.norm(img - BG, axis=2)
    # 배경색에 가까울수록 하늘 가중치 1 (0.03 이하 완전, 0.18 이상 0)
    weight = np.clip((0.18 - dist) / 0.15, 0, 1)[..., None].astype(np.float32)
    # 지평선 아래쪽(하단 55%)은 하늘 교체 약화: 도로 미커버를 하늘로 칠하지 않음
    rows = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    weight = weight * np.clip((0.62 - rows) / 0.25, 0, 1)
    return img*(1-weight) + sky_gradient(h, w)*weight, float((weight[..., 0] > 0.5).mean())


def add_ego(img):
    h, w = img.shape[:2]
    zbuf = np.full((h, w), 1e9, np.float32)
    out, _ = draw_ego_v2((img*255).astype(np.float32), zbuf, supersample=2)
    return np.clip(out/255.0, 0, 1)


frames = sorted(d for d in os.listdir(CLIP) if d.startswith("frame"))
gts = [np.asarray(Image.open(os.path.join(CLIP, f, "gt.png")).convert("RGB"),
                  np.float32)/255.0 for f in frames]
results = {}
for arm in ["nurec-out3", "nurec-out5"]:
    per = {k: [] for k in ["base", "ego", "sky", "ego_sky"]}
    sky_frac = []
    for i in range(len(frames)):
        img = np.asarray(Image.open(os.path.join(
            RENDER, f"{arm}_frame{i:02d}.png")).convert("RGB"), np.float32)/255.0
        ego = add_ego(img)
        sky, frac = add_sky(img)
        both, _ = add_sky(ego)
        sky_frac.append(frac)
        for name, im in [("base", img), ("ego", ego), ("sky", sky), ("ego_sky", both)]:
            per[name].append({"frame": i, "ssim": ssim(im, gts[i]),
                              "edge": edge(im, gts[i])})
            Image.fromarray((np.clip(im, 0, 1)*255).astype(np.uint8)).save(
                os.path.join(OUT, f"{arm}_{name}_frame{i:02d}.png"))
        print(arm, i, {k: round(v[-1]["ssim"], 4) for k, v in per.items()},
              "skyfrac", round(frac, 3), flush=True)
    results[arm] = {k: {"ssim": float(np.mean([p["ssim"] for p in v])),
                        "edge": float(np.mean([p["edge"] for p in v])),
                        "per_frame": v} for k, v in per.items()}
    results[arm]["sky_frac_mean"] = float(np.mean(sky_frac))
    print(arm, "MEAN", {k: round(results[arm][k]["ssim"], 4) for k in per},
          flush=True)

json.dump(results, open(os.path.join(OUT, "metrics.json"), "w"), indent=1)
print("COMPOSITE_OK", json.dumps({a: {k: round(results[a][k]["ssim"], 4)
      for k in ["base", "ego", "sky", "ego_sky"]} for a in results}))
