#!/usr/bin/env python3
"""서브1 NuRec 상한 800만 후방 GT 시점 재평가 (2026-12-25 09:11 KST 지시).

팔: 3대/5대 x 병합 상한 200만(기존 PLY)/800만, 각 팔 자차 합성 포함.
- 3대 800만: 기존 NCore(town10_ncore3) 재추론 --merge --n-gaussians 8000000.
  (병합 상한은 추론 후 voxelization 단계라 기존 200만 PLY에서 복원 불가,
   재추론이 유일한 경로. 5대 800만은 긴 클립 실험 PLY 재사용.)
- 5대 800만: nurec-longclip/out-multi18-8m PLY 재렌더 + 렌더 시간 실측.
- 렌더: 기존 자체 PyTorch 스플랫 렌더러(nurec-prep/render_gt.py 함수 재사용),
  후방 GT 시점 뒤8m 위5m, town10_clear/clip00 18프레임.
- 자차: geo_ego.draw_ego_v2 절차적 메시(추출 Model3 자산 서브1에 없음, 폴백 명시).
- 렌더 시간: torch_splat 구간만 cuda synchronize로 프레임별 실측.
"""
import glob, importlib.util, json, os, subprocess, sys, time
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HOME = os.path.expanduser("~")
WORK = os.path.join(HOME, "carla-work")
OUT = os.path.join(WORK, "nurec-cap8m")
os.makedirs(OUT, exist_ok=True)
CLIP = os.path.join(WORK, "nurec-data/town10_clear/clip00")

spec = importlib.util.spec_from_file_location(
    "render_gt", os.path.join(WORK, "nurec-prep/render_gt.py"))
rg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rg)
sys.path.insert(0, os.path.join(WORK, "reality-view-carla"))
from geo_ego import draw_ego_v2  # noqa

# --- 1) 3대 800만 재추론 (없을 때만) ---
ply3_8m = sorted(glob.glob(os.path.join(OUT, "out3-8m/*/*/*/*.ply")))
infer_s = None
if not ply3_8m:
    env = dict(os.environ, INSTANT_NUREC_FULL_PT=os.path.join(
        WORK, "nurec-prep/instant_nurec_pa_multiview_1.1.0.pth"))
    t0 = time.time()
    subprocess.run(
        [os.path.join(WORK, "instant-nurec/.venv/bin/python"),
         os.path.join(WORK, "instant-nurec/run_inference.py"),
         "--model", "pa-multiview",
         "--ncore-path", os.path.join(
             WORK, "nurec-data/town10_ncore3/carla_town10_clip00_3cam.json"),
         "--output-dir", os.path.join(OUT, "out3-8m"),
         "--merge", "--n-gaussians", "8000000"],
        cwd=os.path.join(WORK, "instant-nurec"), env=env, check=True)
    infer_s = time.time() - t0
    ply3_8m = sorted(glob.glob(os.path.join(OUT, "out3-8m/*/*/*/*.ply")))
print("INFER3_8M seconds", infer_s, "ply", ply3_8m, flush=True)

ARMS = {
    "3cam_2m": sorted(glob.glob(os.path.join(WORK, "nurec-out3/*/*/*/*.ply")))[0],
    "3cam_8m": ply3_8m[0],
    "5cam_2m": sorted(glob.glob(os.path.join(WORK, "nurec-out5/*/*/*/*.ply")))[0],
    "5cam_8m": sorted(glob.glob(os.path.join(
        WORK, "nurec-longclip/out-multi18-8m/*/*/*/*.ply")))[0],
}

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


results = {"infer3_8m_seconds": infer_s, "arms": {}}
for arm, ply in ARMS.items():
    means, quats, scales, opac, colors = rg.load_ply(ply)
    mt = torch.tensor(means, device="cuda")
    qt = torch.tensor(quats, device="cuda")
    qt = qt / qt.norm(dim=1, keepdim=True).clamp_min(1e-9)
    st = torch.tensor(scales, device="cuda")
    ot = torch.tensor(opac, device="cuda")
    ct = torch.tensor(colors, device="cuda")
    per, render_ms = [], []
    for i, meta in enumerate(metas):
        T = rg.t_rig_world(meta) @ rg.t_cam_rig()
        view = torch.tensor(np.linalg.inv(T), dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            render_t, alpha_t = rg.torch_splat(mt, qt, st, ot, ct, view)
        torch.cuda.synchronize()
        render_ms.append((time.perf_counter() - t0) * 1000.0)
        render = render_t.clamp(0, 1).cpu().numpy()
        alpha = alpha_t.cpu().numpy()
        gt = gts[i]
        ego = add_ego(render)
        ego_mask = np.abs(ego - render).max(axis=2) > 2.0 / 255.0
        r2 = render.copy(); r2[~mask] = gt[~mask]
        per.append({
            "frame": i,
            "ssim": rg.ssim(render, gt),
            "edge": rg.edge_retention(render, gt),
            "coverage": float((alpha > 0.5).mean()),
            "alpha_mean": float(alpha.mean()),
            "ssim_ego_box_filled_gt": rg.ssim(r2, gt),
            "ego_ssim": rg.ssim(ego, gt),
            "ego_edge": rg.edge_retention(ego, gt),
            "ego_coverage": float(((alpha > 0.5) | ego_mask).mean()),
            "render_ms": render_ms[-1],
        })
        Image.fromarray((render * 255).astype(np.uint8)).save(
            os.path.join(OUT, f"{arm}_frame{i:02d}.png"))
        Image.fromarray((ego * 255).astype(np.uint8)).save(
            os.path.join(OUT, f"{arm}_ego_frame{i:02d}.png"))
        print(arm, i, round(per[-1]["ssim"], 4), round(per[-1]["ego_ssim"], 4),
              "ms", round(render_ms[-1], 1), flush=True)
    agg = {k: float(np.mean([p[k] for p in per])) for k in
           ["ssim", "edge", "coverage", "alpha_mean", "ssim_ego_box_filled_gt",
            "ego_ssim", "ego_edge", "ego_coverage"]}
    agg["render_ms_mean"] = float(np.mean(render_ms))
    agg["render_ms_median"] = float(np.median(render_ms))
    agg["render_ms_steady_mean"] = float(np.mean(render_ms[1:]))
    agg["render_ms_min"] = float(np.min(render_ms))
    agg["render_ms_max"] = float(np.max(render_ms))
    results["arms"][arm] = {"ply": ply, "n_gaussians": int(len(means)),
                            "mean": agg, "per_frame": per}
    print(arm, "MEAN", json.dumps({k: round(v, 4) for k, v in agg.items()}),
          "n", len(means), flush=True)
    del mt, qt, st, ot, ct
    torch.cuda.empty_cache()

json.dump(results, open(os.path.join(OUT, "metrics.json"), "w"), indent=1)

# --- 미디어: 비교 사진 GT|2M|8M|8M+자차 (frame14), 영상 GT|8M+자차 ---
def font(s):
    for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, s)
    return ImageFont.load_default()

for cam in ["3cam", "5cam"]:
    m2 = results["arms"][f"{cam}_2m"]["mean"]
    m8 = results["arms"][f"{cam}_8m"]["mean"]
    panels = [
        (os.path.join(CLIP, "frame14/gt.png"), "GT rear view"),
        (os.path.join(OUT, f"{cam}_2m_frame14.png"),
         f"NuRec {cam} cap2M SSIM {m2['ssim']:.4f}"),
        (os.path.join(OUT, f"{cam}_8m_frame14.png"),
         f"NuRec {cam} cap8M SSIM {m8['ssim']:.4f}"),
        (os.path.join(OUT, f"{cam}_8m_ego_frame14.png"),
         f"NuRec {cam} cap8M+ego SSIM {m8['ego_ssim']:.4f}"),
    ]
    w, h = 640, 360
    canvas = Image.new("RGB", (w * 4, h + 40), (20, 20, 20))
    d = ImageDraw.Draw(canvas)
    for j, (path, t) in enumerate(panels):
        canvas.paste(Image.open(path).convert("RGB").resize((w, h)), (j * w, 40))
        d.text((j * w + 12, 8), t, font=font(22), fill=(255, 255, 255))
    canvas.save(os.path.join(OUT, f"compare_{cam}_cap8m_frame14.jpg"), quality=88)

    vdir = os.path.join(OUT, f"vid_{cam}")
    os.makedirs(vdir, exist_ok=True)
    for i, f in enumerate(frames):
        gt = Image.open(os.path.join(CLIP, f, "gt.png")).convert("RGB").resize((640, 360))
        rs = Image.open(os.path.join(
            OUT, f"{cam}_8m_ego_frame{i:02d}.png")).convert("RGB").resize((640, 360))
        c = Image.new("RGB", (1280, 400), (20, 20, 20))
        d = ImageDraw.Draw(c)
        c.paste(gt, (0, 40)); c.paste(rs, (640, 40))
        d.text((12, 8), "GT", font=font(24), fill=(255, 255, 255))
        d.text((652, 8), f"NuRec {cam} cap8M+ego", font=font(24),
               fill=(255, 255, 255))
        c.save(os.path.join(vdir, f"{i:02d}.png"))
    try:  # 서브1에는 ffmpeg 없음: 프레임만 남기고 영상은 로컬에서 제작
        subprocess.run(["ffmpeg", "-y", "-framerate", "4", "-i",
                        os.path.join(vdir, "%02d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p",
                        os.path.join(OUT, f"gt_vs_{cam}8m_ego.mp4")],
                       check=False, capture_output=True)
    except FileNotFoundError:
        print(cam, "ffmpeg 없음: 프레임만 저장", vdir)
    print(cam, "media ok", flush=True)

print("CAP8M_OK")
for arm, v in results["arms"].items():
    m = v["mean"]
    print(arm, v["n_gaussians"], round(m["ssim"], 4), round(m["edge"], 4),
          round(m["coverage"], 4), "| ego", round(m["ego_ssim"], 4),
          round(m["ego_edge"], 4), round(m["ego_coverage"], 4),
          "| ms", round(m["render_ms_mean"], 1),
          round(m["render_ms_steady_mean"], 1))
