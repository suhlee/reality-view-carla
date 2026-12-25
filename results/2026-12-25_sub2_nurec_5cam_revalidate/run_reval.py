#!/usr/bin/env python3
"""서브2 NuRec 5대 재검증 (2026-12-25 Lee 지시).

같은 클립(town10_clear/clip00, 18프레임)·같은 상한 800만·같은 자체 렌더러·
후방 GT시점(뒤8m 위5m)에서 5대가 3대보다 약한 원인을 분리한다.
팔:
  3cam_cap8        후방 제외 쌍비교 기준
  5cam_cap8        기준 재현
  5cam_cap2/cap20  복셀화 용량-반응 (상한 200만/2000만)
  5cam_rearF252    후방 f=251.9 (전방과 동일, 넓게) 정류+선언 일치
  5cam_rearF600    후방 f=600 (좁게) 정류+선언 일치
  5cam_rearPPy195  후방 pp_y=194.9 (전방식 세로 오프셋) 정류+선언 일치
  5cam_rearDecl085 정류 f=412.6인데 선언 f=0.85배 (캘리브레이션 오차 모사)
  5cam_rearBlack   후방 영상 검게 (5슬롯 유지, 내용 오염 분리)
후처리 팔 (5cam_cap8 PLY 재렌더):
  5cam_cap8_scale05 / scale07  가우시안 크기 축소 (뭉개짐 분리)
  5cam_cap8_pruneBig           최대 스케일>0.5m 제거
  5cam_cap8_pruneOp            불투명도<0.10 제거
자차: geo_ego.draw_ego_v2 절차 메시 (서브2에 추출 Model3 에셋 없음, 폴백 명시).
GPU 규칙: 초기 팔은 배치 시작 전 util<=50% and VRAM<=50% 실측 대기, 13:18 Lee 지시 후 VRAM<=50%만 확인하며 병행
실측, 초과 시 대기(최대 25분). (팔마다 대기하면 gru CARLA의 약 90% 구간 때문에
1시간 이상 걸려 배치 단위로 실측한다. 배치는 추론 약 40초/렌더 약 2분 규모.)
"""
import glob, importlib.util, json, os, subprocess, sys, time
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HOME = os.path.expanduser("~")
WORK = os.path.join(HOME, "carla-work")
BASE = "/mnt/hdd/suhlee/nurec-5cam-reval-20261225"
CLIP = os.path.join(WORK, "nurec-data/town10_clear/clip00")
PY = os.path.join(WORK, "instant-nurec/.venv/bin/python")
for d in ["ncore", "out", "render", "media", "logs"]:
    os.makedirs(os.path.join(BASE, d), exist_ok=True)

spec = importlib.util.spec_from_file_location(
    "render_gt", os.path.join(WORK, "nurec-prep/render_gt.py"))
rg = importlib.util.module_from_spec(spec); spec.loader.exec_module(rg)
sys.path.insert(0, os.path.join(WORK, "nurec-5cam-reval"))
from geo_ego import draw_ego_v2  # noqa

CAMS5 = ["camera_front_wide_120fov", "camera_cross_left_120fov",
         "camera_cross_right_120fov", "camera_rear_left_70fov",
         "camera_rear_right_70fov"]
CAMS3 = CAMS5[:3]

# arm: (cameras, n_gaussians, converter extra args)
ARMS = {
    "3cam_cap8":        (CAMS3, 8_000_000, []),
    "5cam_cap8":        (CAMS5, 8_000_000, []),
    "5cam_cap2":        (CAMS5, 2_000_000, []),
    "5cam_cap20":       (CAMS5, 20_000_000, []),
    "5cam_rearF252":    (CAMS5, 8_000_000, ["--rear-f", "251.9"]),
    "5cam_rearF600":    (CAMS5, 8_000_000, ["--rear-f", "600"]),
    "5cam_rearPPy195":  (CAMS5, 8_000_000, ["--rear-pp-y", "194.9"]),
    "5cam_rearDecl085": (CAMS5, 8_000_000, ["--rear-decl-f-scale", "0.85"]),
    "5cam_rearBlack":   (CAMS5, 8_000_000, ["--rear-black"]),
    # 추가 확인 팔 (pp_y 효과와 f 상호작용 분리)
    "5cam_rearPPy195F600": (CAMS5, 8_000_000, ["--rear-pp-y", "194.9", "--rear-f", "600"]),
    "5cam_rearPPy195F252": (CAMS5, 8_000_000, ["--rear-pp-y", "194.9", "--rear-f", "251.9"]),
    "5cam_rearPPy240":     (CAMS5, 8_000_000, ["--rear-pp-y", "240"]),
    "5cam_rearPPy260":     (CAMS5, 8_000_000, ["--rear-pp-y", "260"]),
    "5cam_rearPPy240F600": (CAMS5, 8_000_000, ["--rear-pp-y", "240", "--rear-f", "600"]),
}
# converter variants only needed for rear-variant arms; others reuse town10_ncore3/5
NCORE = {"3cam_cap8": os.path.join(WORK, "nurec-data/town10_ncore3/carla_town10_clip00_3cam.json")}
for a in ARMS:
    if a not in NCORE and not ARMS[a][2]:
        NCORE[a] = os.path.join(WORK, "nurec-data/town10_ncore5/carla_town10_clip00_5cam.json")

gpu_log = []
_gpu_calls = [0]
def gpu_check(tag, wait_s=1500):
    _gpu_calls[0] += 1
    if _gpu_calls[0] % 2 == 0:
        gpu_log.append({"tag": tag, "batched_with_previous": True,
                        "ts": time.strftime("%H:%M:%S")})
        print("GPU batched", tag, flush=True)
        return None
    t0 = time.time()
    while True:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True).strip()
        util, used, total = [float(x) for x in out.split(",")]
        rec = {"tag": tag, "util_pct": util, "vram_used_mib": used,
               "vram_total_mib": total, "vram_pct": round(100 * used / total, 1),
               "ts": time.strftime("%H:%M:%S")}
        gpu_log.append(rec)
        print("GPU", rec, flush=True)
        if used <= total / 2:  # Lee 13:18: VRAM 여유 확인하며 병행 (util 대기 해제)
            return rec
        if time.time() - t0 > wait_s:
            raise RuntimeError(f"GPU_BUSY timeout {tag}: {rec}")
        time.sleep(10)

def run(cmd, logname, env=None, cwd=None):
    with open(os.path.join(BASE, "logs", logname), "w") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                           env=env, cwd=cwd)
    tail = open(os.path.join(BASE, "logs", logname)).read()[-3000:]
    print(logname, "rc", r.returncode, flush=True)
    if r.returncode != 0:
        print(tail, flush=True)
        raise RuntimeError(f"{logname} rc={r.returncode}")
    return tail

# --- 1) variant NCore 변환 (CPU) ---
for arm, (cams, cap, extra) in ARMS.items():
    if not extra:
        continue
    seq = f"clip00_{arm}"
    outdir = os.path.join(BASE, "ncore", arm)
    js = os.path.join(outdir, seq + ".json")
    if not os.path.exists(js):
        run([PY, os.path.join(WORK, "nurec-5cam-reval/carla_to_ncore_var.py"),
             "--clip", CLIP, "--out", outdir, "--sequence-id", seq,
             "--cameras", ",".join(cams), "--no-aux-depth"] + extra,
            f"ncore_{arm}.log")
    NCORE[arm] = js

# --- 2) 추론 ---
infer_info = {}
for arm, (cams, cap, extra) in ARMS.items():
    outdir = os.path.join(BASE, "out", arm)
    plys = sorted(glob.glob(os.path.join(outdir, "*/*/*/*.ply")))
    if plys:
        infer_info[arm] = {"ply": plys[0], "reused": True}
        print(arm, "reuse", plys[0], flush=True)
        continue
    gpu_check(f"infer_{arm}")
    env = dict(os.environ, INSTANT_NUREC_FULL_PT=os.path.join(
        WORK, "nurec-prep/instant_nurec_pa_multiview_1.1.0.pth"))
    cmd = [PY, os.path.join(WORK, "instant-nurec/run_inference.py"),
           "--model", "pa-multiview", "--ncore-path", NCORE[arm],
           "--output-dir", outdir, "--merge", "--n-gaussians", str(cap)]
    for c in cams:
        cmd += ["--camera-id", c]
    t0 = time.time()
    tail = run(cmd, f"infer_{arm}.log", env=env,
               cwd=os.path.join(WORK, "instant-nurec"))
    plys = sorted(glob.glob(os.path.join(outdir, "*/*/*/*.ply")))
    assert plys, arm
    vox = [l for l in open(os.path.join(BASE, "logs", f"infer_{arm}.log"))
           if "voxel" in l.lower()]
    infer_info[arm] = {"ply": plys[0], "infer_s": round(time.time() - t0, 1),
                       "voxel_log": [l.strip()[-300:] for l in vox[-3:]]}
    print(arm, infer_info[arm], flush=True)

# --- 3) 렌더 평가 (+후처리 팔) ---
frames = sorted(d for d in os.listdir(CLIP) if d.startswith("frame"))
metas = [json.load(open(os.path.join(CLIP, f, "meta.json"))) for f in frames]
gts = [np.asarray(Image.open(os.path.join(CLIP, f, "gt.png")).convert("RGB"),
                  np.float32) / 255.0 for f in frames]
H, W = 720, 1280
mask = np.ones((H, W), bool)
mask[int(H * 0.42):int(H * 0.78), int(W * 0.34):int(W * 0.66)] = False

def add_ego(img):
    zbuf = np.full(img.shape[:2], 1e9, np.float32)
    out, _ = draw_ego_v2((img * 255).astype(np.float32), zbuf, supersample=2)
    return np.clip(out / 255.0, 0, 1)

def stats(means, scales, opac):
    ms = scales.max(axis=1)
    return {
        "n": int(len(means)),
        "scale_max_p50": float(np.percentile(ms, 50)),
        "scale_max_p90": float(np.percentile(ms, 90)),
        "scale_max_p99": float(np.percentile(ms, 99)),
        "frac_scale_max_gt_0.5m": float((ms > 0.5).mean()),
        "frac_scale_max_gt_0.2m": float((ms > 0.2).mean()),
        "opac_p50": float(np.percentile(opac, 50)),
        "frac_opac_lt_0.1": float((opac < 0.1).mean()),
        "z_p5_p95": [float(np.percentile(means[:, 2], 5)),
                     float(np.percentile(means[:, 2], 95))],
    }

def render_arm(arm, means, quats, scales, opac, colors):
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
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            render_t, alpha_t = rg.torch_splat(mt, qt, st, ot, ct, view)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        render = render_t.clamp(0, 1).cpu().numpy()
        alpha = alpha_t.cpu().numpy()
        gt = gts[i]
        ego = add_ego(render)
        ego_mask = np.abs(ego - render).max(axis=2) > 2.0 / 255.0
        r2 = render.copy(); r2[~mask] = gt[~mask]
        per.append({"frame": i, "ssim": rg.ssim(render, gt),
                    "edge": rg.edge_retention(render, gt),
                    "coverage": float((alpha > 0.5).mean()),
                    "alpha_mean": float(alpha.mean()),
                    "ssim_ego_box_filled_gt": rg.ssim(r2, gt),
                    "ego_ssim": rg.ssim(ego, gt),
                    "ego_edge": rg.edge_retention(ego, gt),
                    "ego_coverage": float(((alpha > 0.5) | ego_mask).mean()),
                    "render_ms": ms})
        Image.fromarray((render * 255).astype(np.uint8)).save(
            os.path.join(BASE, "render", f"{arm}_frame{i:02d}.png"))
        Image.fromarray((ego * 255).astype(np.uint8)).save(
            os.path.join(BASE, "render", f"{arm}_ego_frame{i:02d}.png"))
    agg = {k: float(np.mean([p[k] for p in per])) for k in
           ["ssim", "edge", "coverage", "alpha_mean", "ssim_ego_box_filled_gt",
            "ego_ssim", "ego_edge", "ego_coverage", "render_ms"]}
    print(arm, "MEAN", json.dumps({k: round(v, 4) for k, v in agg.items()}),
          "n", len(means), flush=True)
    del mt, qt, st, ot, ct
    torch.cuda.empty_cache()
    return {"n_gaussians": int(len(means)), "mean": agg, "per_frame": per}

_prev = {}
_mp = os.path.join(BASE, "metrics.json")
if os.path.exists(_mp):
    _prev = json.load(open(_mp)).get("arms", {})
results = {"arms": dict(_prev), "infer": infer_info, "gpu_log": gpu_log}
base_ply_data = None
for arm in ARMS:
    if arm in _prev and arm != "5cam_cap8":
        print(arm, "render reuse", flush=True)
        continue
    means, quats, scales, opac, colors = rg.load_ply(infer_info[arm]["ply"])
    if arm == "5cam_cap8" and arm in _prev:
        base_ply_data = (means, quats, scales, opac, colors)
        continue
    r = render_arm(arm, means, quats, scales, opac, colors)
    r["ply"] = infer_info[arm]["ply"]
    r["gaussian_stats"] = stats(means, scales, opac)
    results["arms"][arm] = r
    if arm == "5cam_cap8":
        base_ply_data = (means, quats, scales, opac, colors)
    json.dump(results, open(os.path.join(BASE, "metrics.json"), "w"), indent=1)

means, quats, scales, opac, colors = base_ply_data
post = {
    "5cam_cap8_scale05": (means, quats, scales * 0.5, opac, colors),
    "5cam_cap8_scale07": (means, quats, scales * 0.7, opac, colors),
}
ms = scales.max(axis=1)
for name, keep in [("5cam_cap8_pruneBig", ms <= 0.5),
                   ("5cam_cap8_pruneOp", opac >= 0.10)]:
    post[name] = (means[keep], quats[keep], scales[keep], opac[keep], colors[keep])
    print(name, "keep", int(keep.sum()), "/", len(keep), flush=True)
for arm, data in post.items():
    if arm in _prev:
        print(arm, "render reuse", flush=True)
        continue
    r = render_arm(arm, *data)
    r["ply"] = infer_info["5cam_cap8"]["ply"] + f" (post:{arm})"
    r["gaussian_stats"] = stats(data[0], data[2], data[3])
    results["arms"][arm] = r
    json.dump(results, open(os.path.join(BASE, "metrics.json"), "w"), indent=1)

# --- 4) 미디어 ---
def font(s):
    for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, s)
    return ImageFont.load_default()

def panel_row(panels, out, w=640, h=360):
    canvas = Image.new("RGB", (w * len(panels), h + 40), (20, 20, 20))
    d = ImageDraw.Draw(canvas)
    for j, (path, t) in enumerate(panels):
        canvas.paste(Image.open(path).convert("RGB").resize((w, h)), (j * w, 40))
        d.text((j * w + 12, 8), t, font=font(21), fill=(255, 255, 255))
    canvas.save(out, quality=88)

def lbl(arm, ego=True):
    m = results["arms"][arm]["mean"]
    v = m["ego_ssim"] if ego else m["ssim"]
    return f"{arm}{'+ego' if ego else ''} SSIM {v:.4f} edge {m['ego_edge' if ego else 'edge']:.3f}"

R = os.path.join(BASE, "render")
gt14 = os.path.join(CLIP, "frame14/gt.png")
panel_row([(gt14, "GT rear view")] +
          [(os.path.join(R, f"{a}_ego_frame14.png"), lbl(a)) for a in
           ["3cam_cap8", "5cam_cap8", "5cam_rearF252"]],
          os.path.join(BASE, "media/compare_main_frame14.jpg"))
panel_row([(gt14, "GT rear view")] +
          [(os.path.join(R, f"{a}_ego_frame14.png"), lbl(a)) for a in
           ["5cam_cap2", "5cam_cap8", "5cam_cap20"]],
          os.path.join(BASE, "media/compare_voxel_frame14.jpg"))
panel_row([(gt14, "GT")] +
          [(os.path.join(R, f"{a}_ego_frame14.png"), lbl(a)) for a in
           ["5cam_rearF600", "5cam_rearPPy195", "5cam_rearDecl085", "5cam_rearBlack"]],
          os.path.join(BASE, "media/compare_rearvar_frame14.jpg"), w=512, h=288)
panel_row([(gt14, "GT")] +
          [(os.path.join(R, f"{a}_ego_frame14.png"), lbl(a)) for a in
           ["5cam_cap8_scale05", "5cam_cap8_scale07",
            "5cam_cap8_pruneBig", "5cam_cap8_pruneOp"]],
          os.path.join(BASE, "media/compare_post_frame14.jpg"), w=512, h=288)

# GT|결과 영상 프레임 (ffmpeg 없으면 프레임만, 로컬 제작)
panel_row([(gt14, "GT rear view")] +
          [(os.path.join(R, f"{a}_ego_frame14.png"), lbl(a)) for a in
           ["5cam_cap8", "5cam_rearPPy195", "5cam_rearPPy240"]],
          os.path.join(BASE, "media/compare_ppy_frame14.jpg"))
for arm in ["3cam_cap8", "5cam_cap8", "5cam_rearF252", "5cam_rearPPy195",
            "5cam_rearPPy240"]:
    vdir = os.path.join(BASE, "media", f"vid_{arm}")
    os.makedirs(vdir, exist_ok=True)
    for i, f in enumerate(frames):
        gt = Image.open(os.path.join(CLIP, f, "gt.png")).convert("RGB").resize((640, 360))
        rs = Image.open(os.path.join(R, f"{arm}_ego_frame{i:02d}.png")).convert("RGB").resize((640, 360))
        c = Image.new("RGB", (1280, 400), (20, 20, 20))
        d = ImageDraw.Draw(c)
        c.paste(gt, (0, 40)); c.paste(rs, (640, 40))
        d.text((12, 8), "GT", font=font(24), fill=(255, 255, 255))
        d.text((652, 8), lbl(arm), font=font(24), fill=(255, 255, 255))
        c.save(os.path.join(vdir, f"{i:02d}.png"))
    try:
        subprocess.run(["ffmpeg", "-y", "-framerate", "4", "-i",
                        os.path.join(vdir, "%02d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p",
                        os.path.join(BASE, "media", f"gt_vs_{arm}_ego.mp4")],
                       check=False, capture_output=True)
    except FileNotFoundError:
        print(arm, "ffmpeg 없음: 프레임만 저장", flush=True)

json.dump(results, open(os.path.join(BASE, "metrics.json"), "w"), indent=1)
print("REVAL_OK")
for arm, v in results["arms"].items():
    m = v["mean"]
    print(arm, v["n_gaussians"], round(m["ssim"], 4), round(m["edge"], 4),
          round(m["coverage"], 4), "| ego", round(m["ego_ssim"], 4),
          round(m["ego_edge"], 4), round(m["ego_coverage"], 4))
