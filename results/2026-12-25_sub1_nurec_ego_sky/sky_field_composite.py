#!/usr/bin/env python3
"""PLY sky 필드를 GT 시점에 CPU 투영해 하늘 마스크를 만들고 그라데이션 합성.
기존 ego 합성 결과(nurec-ego-sky/*_ego_*.png)와 base에 각각 적용해
sky / ego+sky 팔을 다시 평가한다. GPU 미사용(jk 경합 회피).
"""
import glob, json, math, os
import numpy as np
from PIL import Image

CLIP = os.path.expanduser("~/carla-work/nurec-data/town10_clear/clip00")
OUT = os.path.expanduser("~/carla-work/nurec-ego-sky")
W, H = 1280, 720
DT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"),
               ("ny", "<f4"), ("nz", "<f4"), ("r", "u1"), ("g", "u1"),
               ("b", "u1"), ("a", "u1"), ("rot0", "<f4"), ("rot1", "<f4"),
               ("rot2", "<f4"), ("rot3", "<f4"), ("s0", "<f4"), ("s1", "<f4"),
               ("s2", "<f4"), ("op", "<f4"), ("dc0", "<f4"), ("dc1", "<f4"),
               ("dc2", "<f4"), ("road", "u1"), ("sky", "<f4")])


def axes(pitch, yaw, roll):
    p, y = math.radians(pitch), math.radians(yaw)
    f = np.array([math.cos(p)*math.cos(y), math.cos(p)*math.sin(y), math.sin(p)])
    r = np.array([-math.sin(y), math.cos(y), 0.0])
    u = np.cross(f, r)
    if roll:
        a = math.radians(roll)
        r, u = math.cos(a)*r+math.sin(a)*u, -math.sin(a)*r+math.cos(a)*u
    return f, r, u


def flip(v):
    return np.array([v[0], -v[1], v[2]])


def view_matrix(meta):
    loc, rot = meta["ego_location"], meta["ego_rotation"]
    f, r, u = axes(rot["pitch"], rot["yaw"], rot["roll"])
    T = np.eye(4)
    T[:3, :3] = np.stack([flip(f), flip(-r), flip(u)], axis=1)
    T[:3, 3] = [loc["x"], -loc["y"], loc["z"]]
    # GT mount (-8,0,5,pitch-25) in ego frame
    gf, gr, gu = axes(-25.0, 0.0, 0.0)
    C = np.eye(4)
    C[:3, :3] = np.stack([flip(gr), flip(-gu), flip(gf)], axis=1)
    C[:3, 3] = [-8.0, 0.0, 5.0]
    return np.linalg.inv(T @ C)


def box(x, k=11):
    pad = k//2
    xp = np.pad(x, pad, mode="edge")
    c = np.pad(np.cumsum(xp, axis=0), ((1, 0), (0, 0)))
    x = (c[k:]-c[:-k])/k
    c = np.pad(np.cumsum(x, axis=1), ((0, 0), (1, 0)))
    return (c[:, k:]-c[:, :-k])/k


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


def sky_gradient():
    top = np.array([0.30, 0.52, 0.82], np.float32)
    hor = np.array([0.78, 0.86, 0.94], np.float32)
    t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    return np.repeat(top[None, None, :]*(1-t)+hor[None, None, :]*t, W, axis=1)


GRAD = sky_gradient()
frames = sorted(d for d in os.listdir(CLIP) if d.startswith("frame"))
metas = [json.load(open(os.path.join(CLIP, f, "meta.json"))) for f in frames]
gts = [np.asarray(Image.open(os.path.join(CLIP, f, "gt.png")).convert("RGB"),
                  np.float32)/255.0 for f in frames]
results = {}
for arm in ["nurec-out3", "nurec-out5"]:
    ply = sorted(glob.glob(os.path.expanduser(f"~/carla-work/{arm}/*/*/*/*.ply")))[0]
    with open(ply, "rb") as fh:
        hdr = b""
        while b"end_header" not in hdr:
            hdr += fh.read(1024)
        off = hdr.index(b"end_header")+len(b"end_header\n")
    d = np.memmap(ply, dtype=DT, mode="r", offset=off)
    means = np.stack([d["x"], d["y"], d["z"]], axis=1).astype(np.float64)
    sky = np.asarray(d["sky"], np.float64)
    op = 1.0/(1.0+np.exp(-np.asarray(d["op"], np.float64)))
    print(arm, "sky stats min/med/max", float(sky.min()),
          float(np.median(sky)), float(sky.max()),
          "frac>0.5", float((sky > 0.5).mean()), flush=True)
    per = {k: [] for k in ["sky2", "ego_sky2"]}
    fracs = []
    for i, meta in enumerate(metas):
        V = view_matrix(meta)
        cam = means @ V[:3, :3].T + V[:3, 3]
        z = cam[:, 2]
        keep = (z > 0.3) & (z < 250)
        u = 640.0*cam[keep, 0]/z[keep]+640.0
        v = 640.0*cam[keep, 1]/z[keep]+360.0
        m = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        ui, vi = u[m].astype(int), v[m].astype(int)
        wgt = op[keep][m]
        num = np.zeros(H*W); den = np.zeros(H*W)
        np.add.at(num, vi*W+ui, wgt*sky[keep][m])
        np.add.at(den, vi*W+ui, wgt)
        prob = np.where(den > 1e-6, num/np.maximum(den, 1e-6), 0).reshape(H, W)
        prob = box(prob.astype(np.float32), 15)
        weight = np.clip((prob-0.35)/0.3, 0, 1)[..., None].astype(np.float32)
        fracs.append(float((weight[..., 0] > 0.5).mean()))
        for name, src in [("sky2", f"{arm}_base_frame{i:02d}.png"),
                          ("ego_sky2", f"{arm}_ego_frame{i:02d}.png")]:
            img = np.asarray(Image.open(os.path.join(OUT, src)).convert("RGB"),
                             np.float32)/255.0
            out = img*(1-weight)+GRAD*weight
            per[name].append({"frame": i, "ssim": ssim(out, gts[i]),
                              "edge": edge(out, gts[i])})
            Image.fromarray((np.clip(out, 0, 1)*255).astype(np.uint8)).save(
                os.path.join(OUT, f"{arm}_{name}_frame{i:02d}.png"))
        print(arm, i, {k: round(v[-1]["ssim"], 4) for k, v in per.items()},
              "skyfrac", round(fracs[-1], 3), flush=True)
    results[arm] = {k: {"ssim": float(np.mean([p["ssim"] for p in v])),
                        "edge": float(np.mean([p["edge"] for p in v]))}
                    for k, v in per.items()}
    results[arm]["sky_frac_mean"] = float(np.mean(fracs))
    print(arm, "MEAN", results[arm], flush=True)
json.dump(results, open(os.path.join(OUT, "metrics_sky2.json"), "w"), indent=1)
print("SKY2_OK", json.dumps(results))
