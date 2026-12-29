import os, subprocess, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(
    os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227"), "code"))
import geo_depth_g_depth1920 as D
from geo_depth_common import DISP, REP, label
D.setup_main()
OUT = D.OUT
rows = []
for pid in REP:
    run, idx = pid.rsplit("_frame_", 1)
    gt = D.load_frame(run, int(idx))["gt"]
    cells = [label(np.asarray(Image.fromarray(gt).resize(
        (512, 288), Image.LANCZOS)), f"{pid} GT")]
    for arm, tag in [
            ("depth1920_alpha0_s1_scale090",
             "depth1920 alpha0 s1 scale090 baseline"),
            ("depth1920_alpha0_dedge2_s1_scale090",
             "depth1920 alpha0 depth-edge2 s1 scale090")]:
        p = os.path.join(OUT, "img_eval_depth_edge_loss",
                         f"{pid}_{arm}.png")
        im = np.asarray(Image.open(p).convert("RGB").resize(
            (512, 288), Image.LANCZOS))
        cells.append(label(im, f"{pid} {tag}"))
    rows.append(np.hstack(cells))
sheet = os.path.join(OUT, "contact_gt_alpha0_depth_edge.jpg")
Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
print("sheet", sheet)
arm = "depth1920_alpha0_dedge2_s1_scale090"
fd = os.path.join(OUT, f"frames_{arm}")
os.makedirs(fd, exist_ok=True)
for nn, (run, idx) in enumerate(DISP):
    pid = f"{run}_frame_{idx:06d}"
    gt = D.load_frame(run, idx)["gt"]
    gt = np.asarray(Image.fromarray(gt).resize((512, 288), Image.LANCZOS))
    im = np.asarray(Image.open(os.path.join(
        OUT, "img_eval_depth_edge_loss", f"{pid}_{arm}.png"))
        .convert("RGB").resize((512, 288), Image.LANCZOS))
    Image.fromarray(np.hstack([label(gt, f"GT {pid}"),
                               label(im, f"{arm} {pid}")])).save(
        os.path.join(fd, f"{nn:03d}.png"))
video = os.path.join(OUT, f"gt_vs_{arm}.mp4")
subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                os.path.join(fd, "%03d.png"), "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-crf", "18",
                "-movflags", "+faststart", video],
               check=True, capture_output=True)
print("video", video)
