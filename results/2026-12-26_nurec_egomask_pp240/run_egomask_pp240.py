#!/usr/bin/env python3
"""서브2 NuRec 입력 맞추기 2x2 쌍비교 (2026-12-26 Lee 지시).

같은 클립(town10_clear/clip00, 18프레임)·zero-shot·상한 800만·같은 렌더러·
후방 GT(뒤8m 위5m). 변수 2개만:
  후방 pp_y 140(기존 추정) vs 240(학습 분포 맞춤, 재검증 +0.0107)
  자차 마스크 없음(전부 0) vs 채움(깊이센서+알려진 자차 박스 실루엣)
팔: base / pp240 (기존 PLY·수치 재사용) + egomask / pp240_egomask (신규)
코드 감사 근거: static ego mask -> RayFlags.INVALID|EGO_SEMANTIC.
추론 인코더가 flags를 읽는지는 이 쌍비교로 실측한다(동일하면 학습 전용).
GPU 규칙: 시작 전 util/VRAM 각 50% 이하 확인, 초과 시 대기(최대 30분).
"""
import glob, hashlib, importlib.util, json, os, subprocess, sys, time
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HOME = os.path.expanduser("~")
WORK = os.path.join(HOME, "carla-work")
BASE = "/mnt/hdd/suhlee/nurec-egomask-pp240-20261226"
CLIP = os.path.join(WORK, "nurec-data/town10_clear/clip00")
PY = os.path.join(WORK, "instant-nurec/.venv/bin/python")
CONV = os.path.join(WORK, "nurec-egomask/carla_to_ncore.py")
for d in ["ncore", "out", "render", "media", "logs"]:
    os.makedirs(os.path.join(BASE, d), exist_ok=True)

spec = importlib.util.spec_from_file_location(
    "render_gt", os.path.join(WORK, "nurec-prep/render_gt.py"))
rg = importlib.util.module_from_spec(spec); spec.loader.exec_module(rg)
sys.path.insert(0, os.path.join(WORK, "nurec-5cam-reval"))
from geo_ego import draw_ego_v2  # noqa
sys.path.insert(0, os.path.join(WORK, "nurec-egomask"))
import carla_to_ncore as conv  # noqa

CAMS5 = ["camera_front_wide_120fov", "camera_cross_left_120fov",
         "camera_cross_right_120fov", "camera_rear_left_70fov",
         "camera_rear_right_70fov"]
# arm: converter extra args (None = reuse existing reval PLY)
ARMS = {
    "base": None,
    "pp240": None,
    "egomask": ["--ego-mask", "box"],
    "pp240_egomask": ["--ego-mask", "box", "--rear-pp-y", "240"],
    "pp240_bandmask": ["--ego-mask", "band", "--rear-pp-y", "240"],
}
REVAL = "/mnt/hdd/suhlee/nurec-5cam-reval-20261225"
REUSE_PLY = {
    "base": sorted(glob.glob(REVAL + "/out/5cam_cap8/*/*/*/*.ply"))[0],
    "pp240": sorted(glob.glob(REVAL + "/out/5cam_rearPPy240/*/*/*/*.ply"))[0],
}

gpu_log = []
def gpu_check(tag, wait_s=5400):
    t0 = time.time()
    while True:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True).strip()
        util, used, total = [float(x) for x in out.split(",")]
        rec = {"tag": tag, "util_pct": util, "vram_pct": round(100 * used / total, 1),
               "ts": time.strftime("%H:%M:%S")}
        if util <= 50 and used <= total / 2:
            gpu_log.append(rec); print("GPU ok", rec, flush=True); return rec
        if time.time() - t0 > wait_s:
            raise RuntimeError(f"GPU_BUSY timeout {tag}: {rec}")
        print("GPU wait", rec, flush=True); time.sleep(30)

def run(cmd, logname, env=None, cwd=None):
    with open(os.path.join(BASE, "logs", logname), "w") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=cwd)
    tail = open(os.path.join(BASE, "logs", logname)).read()[-3000:]
    print(logname, "rc", r.returncode, flush=True)
    if r.returncode != 0:
        print(tail, flush=True); raise RuntimeError(f"{logname} rc={r.returncode}")
    return tail

# --- 0) 자차 마스크 통계 + 오버레이 (CPU) ---
frames = sorted(d for d in os.listdir(CLIP) if d.startswith("frame"))
mask_stats = {}
panels = []
for cam in CAMS5:
    for pp_y in ([140.0, 240.0] if "rear" in cam else [None]):
        f_t, pp_t, _ = conv.TARGETS[cam]
        if pp_y is not None:
            pp_t = (pp_t[0], pp_y)
        mask, frac = conv.ego_mask_depth(CLIP, frames, cam, f_t, pp_t)
        bmask, bfrac = conv.ego_mask_box(cam, f_t, pp_t)
        key = cam + (f"_ppy{int(pp_y)}" if pp_y else "")
        mask_stats[key] = {"depth_frac": frac, "box_frac": bfrac,
                           "px": int((mask > 0).sum())}
        print("MASK", key, round(frac, 4), flush=True)
        if pp_y in (None, 240.0):
            img = np.asarray(Image.open(os.path.join(
                CLIP, "frame14", cam + ".png")).convert("RGB"))
            rect = conv.rectify(img, f_t, pp_t).astype(np.float32)
            rect[mask > 0] = rect[mask > 0] * 0.35 + np.array([255, 40, 40]) * 0.65
            panels.append((Image.fromarray(rect.astype(np.uint8)),
                           f"{cam.replace('camera_','')} ego depth/box {frac*100:.1f}%/{bfrac*100:.1f}%"))
json.dump(mask_stats, open(os.path.join(BASE, "mask_stats.json"), "w"), indent=1)

def font(s):
    for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, s)
    return ImageFont.load_default()

W, H = 504, 280
canvas = Image.new("RGB", (W * 3, (H + 34) * 2), (20, 20, 20))
d = ImageDraw.Draw(canvas)
for j, (im, t) in enumerate(panels):
    x, y = (j % 3) * W, (j // 3) * (H + 34)
    canvas.paste(im, (x, y + 34)); d.text((x + 10, y + 7), t, font=font(19),
                                          fill=(255, 255, 255))
canvas.save(os.path.join(BASE, "media/mask_overlay_frame14.jpg"), quality=90)
print("mask overlay saved", flush=True)

# --- 1) 변환 + 추론 (신규 팔) ---
infer_info = {}
for arm, extra in ARMS.items():
    if extra is None:
        infer_info[arm] = {"ply": REUSE_PLY[arm], "reused": True}
        continue
    seq = f"clip00_{arm}"
    outdir = os.path.join(BASE, "ncore", arm)
    js = os.path.join(outdir, seq + ".json")
    if not os.path.exists(js):
        tail = run([PY, CONV, "--clip", CLIP, "--out", outdir,
                    "--sequence-id", seq, "--cameras", ",".join(CAMS5),
                    "--no-aux-depth"] + extra, f"ncore_{arm}.log")
        print([l for l in tail.splitlines() if "ego mask" in l], flush=True)
    out = os.path.join(BASE, "out", arm)
    plys = sorted(glob.glob(os.path.join(out, "*/*/*/*.ply")))
    if not plys:
        gpu_check(f"infer_{arm}")
        env = dict(os.environ, INSTANT_NUREC_FULL_PT=os.path.join(
            WORK, "nurec-prep/instant_nurec_pa_multiview_1.1.0.pth"))
        cmd = [PY, os.path.join(WORK, "instant-nurec/run_inference.py"),
               "--model", "pa-multiview", "--ncore-path", js,
               "--output-dir", out, "--merge", "--n-gaussians", "8000000"]
        for c in CAMS5:
            cmd += ["--camera-id", c]
        t0 = time.time()
        run(cmd, f"infer_{arm}.log", env=env,
            cwd=os.path.join(WORK, "instant-nurec"))
        plys = sorted(glob.glob(os.path.join(out, "*/*/*/*.ply")))
        assert plys, arm
        infer_info[arm] = {"ply": plys[0], "infer_s": round(time.time() - t0, 1)}
    else:
        infer_info[arm] = {"ply": plys[0], "reused": True}
    print(arm, infer_info[arm], flush=True)

# PLY 동일성 (마스크가 추론에 닿는지 직접 증거)
def ply_hash(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:16]

# --- 2) 렌더 평가 (전 팔 같은 렌더러로 재측정) ---
metas = [json.load(open(os.path.join(CLIP, f, "meta.json"))) for f in frames]
gts = [np.asarray(Image.open(os.path.join(CLIP, f, "gt.png")).convert("RGB"),
                  np.float32) / 255.0 for f in frames]

def add_ego(img):
    zbuf = np.full(img.shape[:2], 1e9, np.float32)
    out, _ = draw_ego_v2((img * 255).astype(np.float32), zbuf, supersample=2)
    return np.clip(out / 255.0, 0, 1)

def render_arm(arm, ply):
    means, quats, scales, opac, colors = rg.load_ply(ply)
    gpu_check(f"render_{arm}")
    mt = torch.tensor(means, device="cuda")
    qt = torch.tensor(quats, device="cuda")
    qt = qt / qt.norm(dim=1, keepdim=True).clamp_min(1e-9)
    st = torch.tensor(scales, device="cuda")
    ot = torch.tensor(opac, device="cuda")
    ct = torch.tensor(colors, device="cuda")
    per = []
    for i, meta in enumerate(metas):
        T = rg.t_rig_world(meta) @ rg.t_cam_rig()
        view = torch.tensor(np.linalg.inv(T), dtype=torch.float32, device="cuda")
        with torch.no_grad():
            render_t, alpha_t = rg.torch_splat(mt, qt, st, ot, ct, view)
        render = render_t.clamp(0, 1).cpu().numpy()
        alpha = alpha_t.cpu().numpy()
        gt = gts[i]
        ego = add_ego(render)
        per.append({"frame": i, "ssim": rg.ssim(render, gt),
                    "edge": rg.edge_retention(render, gt),
                    "coverage": float((alpha > 0.5).mean()),
                    "ego_ssim": rg.ssim(ego, gt),
                    "ego_edge": rg.edge_retention(ego, gt)})
        Image.fromarray((ego * 255).astype(np.uint8)).save(
            os.path.join(BASE, "render", f"{arm}_ego_frame{i:02d}.png"))
    agg = {k: float(np.mean([p[k] for p in per]))
           for k in ["ssim", "edge", "coverage", "ego_ssim", "ego_edge"]}
    print(arm, "MEAN", json.dumps({k: round(v, 4) for k, v in agg.items()}),
          "n", len(means), flush=True)
    del mt, qt, st, ot, ct
    torch.cuda.empty_cache()
    return {"n_gaussians": int(len(means)), "mean": agg, "per_frame": per,
            "ply": ply, "ply_sha256_16": ply_hash(ply),
            "ply_bytes": os.path.getsize(ply)}

results = {"arms": {}, "infer": infer_info, "gpu_log": gpu_log,
           "mask_stats": mask_stats}
for arm in ARMS:
    results["arms"][arm] = render_arm(arm, infer_info[arm]["ply"])
    json.dump(results, open(os.path.join(BASE, "metrics.json"), "w"), indent=1)

# --- 3) 미디어 ---
def lbl(arm):
    m = results["arms"][arm]["mean"]
    return f"{arm}+ego SSIM {m['ego_ssim']:.4f} edge {m['ego_edge']:.3f}"

gt14 = os.path.join(CLIP, "frame14/gt.png")
panels = [(gt14, "GT rear view")] + [
    (os.path.join(BASE, "render", f"{a}_ego_frame14.png"), lbl(a)) for a in ARMS]
w, h = 512, 288
canvas = Image.new("RGB", (w * 3, (h + 40) * 2), (20, 20, 20))
d = ImageDraw.Draw(canvas)
for j, (path, t) in enumerate(panels):
    x, y = (j % 3) * w, (j // 3) * (h + 40)
    canvas.paste(Image.open(path).convert("RGB").resize((w, h)), (x, y + 40))
    d.text((x + 10, y + 9), t, font=font(20), fill=(255, 255, 255))
canvas.save(os.path.join(BASE, "media/compare_egomask_pp240_frame14.jpg"), quality=88)

for arm in ["pp240", "pp240_egomask", "pp240_bandmask"]:
    vdir = os.path.join(BASE, "media", f"vid_{arm}")
    os.makedirs(vdir, exist_ok=True)
    for i, f in enumerate(frames):
        gt = Image.open(os.path.join(CLIP, f, "gt.png")).convert("RGB").resize((640, 360))
        rs = Image.open(os.path.join(
            BASE, "render", f"{arm}_ego_frame{i:02d}.png")).convert("RGB").resize((640, 360))
        c = Image.new("RGB", (1280, 400), (20, 20, 20))
        c.paste(gt, (0, 40)); c.paste(rs, (640, 40))
        dd = ImageDraw.Draw(c)
        dd.text((12, 9), "GT", font=font(22), fill=(255, 255, 255))
        dd.text((652, 9), lbl(arm), font=font(22), fill=(255, 255, 255))
        c.save(os.path.join(vdir, f"f{i:02d}.png"))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", "4",
                    "-i", os.path.join(vdir, "f%02d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", "-an",
                    os.path.join(BASE, "media", f"gt_vs_{arm}.mp4")], check=False)
print("ALL_DONE", flush=True)
for arm in ARMS:
    m = results["arms"][arm]["mean"]
    print(arm, round(m["ssim"], 4), round(m["ego_ssim"], 4),
          round(m["edge"], 4), round(m["coverage"], 4),
          results["arms"][arm]["n_gaussians"],
          results["arms"][arm]["ply_sha256_16"], flush=True)
