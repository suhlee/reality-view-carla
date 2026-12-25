#!/usr/bin/env python3
"""서브1 NuRec 3대 상한 800만 전방 입력 시점 재평가 (2026-12-25 09:24 KST 지시).

후방 3대 상한800만 0.4548, 전방1대 상한800만 0.5458(784x448)과 같은 기준으로
외삽 손실을 분리한다. 3대 PLY(상한 200만/800만)를 전방 카메라 입력 시점
(pa-multiview 규격 504x280 FTheta, f=251.9, pp=(252.2,194.9))으로 렌더해
같은 규격으로 정류한 GT 전방 화면과 쌍 비교한다.
렌더러는 자체 PyTorch 스플랫(render_front.py 재사용). 타일 16 정렬을 위해
512x288 캔버스(pp +4,+4)에 렌더한 뒤 중앙 504x280으로 잘라 평가한다.
"""
import glob, importlib.util, json, os, subprocess, time
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HOME = os.path.expanduser("~")
WORK = os.path.join(HOME, "carla-work")
OUT = os.path.join(WORK, "nurec-3cam-front")
os.makedirs(OUT, exist_ok=True)
CLIP = os.path.join(WORK, "nurec-data/town10_clear/clip00")

spec = importlib.util.spec_from_file_location(
    "render_front",
    os.path.join(WORK, "reality-view-carla/results/"
                 "2026-12-25_sub1_nurec_ceiling/render_front.py"))
rf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rf)

# pa-multiview 전방 규격으로 교체 (512x288 캔버스, pp 오프셋 +4)
rf.W, rf.H = 512, 288
rf.F_T = 639.8 * 504 / 1280.0
rf.PP = (640.5 * 504 / 1280.0 + 4, 501.2 * 280 / 720.0 + 4)
CROP = (4, 4, 4 + 504, 4 + 280)

ARMS = {
    "3cam_2m": sorted(glob.glob(os.path.join(WORK, "nurec-out3/*/*/*/*.ply")))[0],
    "3cam_8m": sorted(glob.glob(os.path.join(
        WORK, "nurec-cap8m/out3-8m/*/*/*/*.ply")))[0],
}
front1 = sorted(glob.glob(os.path.join(
    WORK, "nurec-longclip/out-front18-8m/*/*/*/*.ply")))
if front1:
    ARMS["front1_8m_at504"] = front1[0]

frames = sorted(d for d in os.listdir(CLIP) if d.startswith("frame"))
metas = [json.load(open(os.path.join(CLIP, f, "meta.json"))) for f in frames]
gts = []
for f in frames:
    raw = np.asarray(Image.open(os.path.join(
        CLIP, f, "camera_front_wide_120fov.png")).convert("RGB"))
    gt = rf.rectify_gt(raw)[CROP[1]:CROP[3], CROP[0]:CROP[2]]
    gts.append(gt.astype(np.float32) / 255.0)
    Image.fromarray(gt).save(os.path.join(OUT, f"gt_front504_{f}.png"))

results = {"spec": {"W": 504, "H": 280, "f": rf.F_T,
                    "pp": [rf.PP[0] - 4, rf.PP[1] - 4]},
           "arms": {}}
for arm, ply in ARMS.items():
    means, quats, scales, opac, colors = rf.load_ply(ply)
    mt = torch.tensor(means, device="cuda")
    qt = torch.tensor(quats, device="cuda")
    qt = qt / qt.norm(dim=1, keepdim=True).clamp_min(1e-9)
    st = torch.tensor(scales, device="cuda")
    ot = torch.tensor(opac, device="cuda")
    ct = torch.tensor(colors, device="cuda")
    per, render_ms = [], []
    for i, meta in enumerate(metas):
        T = rf.t_rig_world(meta) @ rf.t_cam_rig(rf.FRONT_MOUNT)
        view = torch.tensor(np.linalg.inv(T), dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            render_t, alpha_t = rf.torch_splat(mt, qt, st, ot, ct, view)
        torch.cuda.synchronize()
        render_ms.append((time.perf_counter() - t0) * 1000.0)
        render = render_t.clamp(0, 1).cpu().numpy()[CROP[1]:CROP[3], CROP[0]:CROP[2]]
        alpha = alpha_t.cpu().numpy()[CROP[1]:CROP[3], CROP[0]:CROP[2]]
        gt = gts[i]
        per.append({"frame": i, "ssim": rf.ssim(render, gt),
                    "edge": rf.edge_retention(render, gt),
                    "coverage": float((alpha > 0.5).mean()),
                    "alpha_mean": float(alpha.mean()),
                    "render_ms": render_ms[-1]})
        Image.fromarray((render * 255).astype(np.uint8)).save(
            os.path.join(OUT, f"{arm}_frame{i:02d}.png"))
        print(arm, i, round(per[-1]["ssim"], 4), round(per[-1]["edge"], 4),
              round(per[-1]["coverage"], 4), "ms", round(render_ms[-1], 1),
              flush=True)
    agg = {k: float(np.mean([p[k] for p in per]))
           for k in ["ssim", "edge", "coverage", "alpha_mean"]}
    agg["render_ms_mean"] = float(np.mean(render_ms))
    agg["render_ms_steady_mean"] = float(np.mean(render_ms[1:]))
    agg["render_ms_median"] = float(np.median(render_ms))
    results["arms"][arm] = {"ply": ply, "n_gaussians": int(len(means)),
                            "mean": agg, "per_frame": per}
    print(arm, "MEAN", json.dumps({k: round(v, 4) for k, v in agg.items()}),
          "n", len(means), flush=True)
    del mt, qt, st, ot, ct
    torch.cuda.empty_cache()

json.dump(results, open(os.path.join(OUT, "metrics.json"), "w"), indent=1)

def font(s):
    for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, s)
    return ImageFont.load_default()

m2 = results["arms"]["3cam_2m"]["mean"]
m8 = results["arms"]["3cam_8m"]["mean"]
panels = [
    (os.path.join(OUT, "gt_front504_frame14.png"), "GT front input view"),
    (os.path.join(OUT, "3cam_2m_frame14.png"),
     f"NuRec 3cam cap2M SSIM {m2['ssim']:.4f}"),
    (os.path.join(OUT, "3cam_8m_frame14.png"),
     f"NuRec 3cam cap8M SSIM {m8['ssim']:.4f}"),
]
if "front1_8m_at504" in results["arms"]:
    mf = results["arms"]["front1_8m_at504"]["mean"]
    panels.append((os.path.join(OUT, "front1_8m_at504_frame14.png"),
                   f"NuRec front1 cap8M@504 SSIM {mf['ssim']:.4f}"))
w, h = 504, 280
canvas = Image.new("RGB", (w * len(panels), h + 40), (20, 20, 20))
d = ImageDraw.Draw(canvas)
for j, (path, t) in enumerate(panels):
    canvas.paste(Image.open(path).convert("RGB"), (j * w, 40))
    d.text((j * w + 12, 8), t, font=font(20), fill=(255, 255, 255))
canvas.save(os.path.join(OUT, "compare_3cam_front_frame14.jpg"), quality=88)

vdir = os.path.join(OUT, "vid_3cam_front")
os.makedirs(vdir, exist_ok=True)
for i, f in enumerate(frames):
    gt = Image.open(os.path.join(OUT, f"gt_front504_{f}.png")).convert("RGB")
    rs = Image.open(os.path.join(OUT, f"3cam_8m_frame{i:02d}.png")).convert("RGB")
    c = Image.new("RGB", (1008, 320), (20, 20, 20))
    d = ImageDraw.Draw(c)
    c.paste(gt, (0, 40)); c.paste(rs, (504, 40))
    d.text((12, 8), "GT front", font=font(22), fill=(255, 255, 255))
    d.text((516, 8), "NuRec 3cam cap8M front", font=font(22),
           fill=(255, 255, 255))
    c.save(os.path.join(vdir, f"{i:02d}.png"))
try:
    subprocess.run(["ffmpeg", "-y", "-framerate", "4", "-i",
                    os.path.join(vdir, "%02d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    os.path.join(OUT, "gt_vs_3cam_front8m.mp4")],
                   check=False, capture_output=True)
except FileNotFoundError:
    print("ffmpeg 없음: 프레임만 저장", vdir)

print("FRONT3_OK")
for arm, v in results["arms"].items():
    m = v["mean"]
    print(arm, v["n_gaussians"], round(m["ssim"], 4), round(m["edge"], 4),
          round(m["coverage"], 4), "| ms", round(m["render_ms_mean"], 1),
          round(m["render_ms_steady_mean"], 1))
