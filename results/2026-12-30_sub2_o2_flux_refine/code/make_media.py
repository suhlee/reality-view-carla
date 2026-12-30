#!/usr/bin/env python3
"""Contact sheet GT|input|best (6 scenes) + video GT|best (disp frames).
Usage: make_media.py <eval_pattern> <disp_pattern> <input_pattern> <out_prefix>
Patterns contain {pid}. GT loaded from o-sdxl-repair cache npz.
Video H.264 1024x288 yuv420p 10fps faststart."""
import hashlib, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw
CACHE = "/mnt/hdd/suhlee/o-sdxl-repair-20261228/cache"
ROOT = "/mnt/hdd/suhlee/o2-flux-refine-20261230"
SCENES = ["town15_clear_frame_000010", "town15_clear_frame_000124",
          "town10_rain_frame_000064", "town10_rain_frame_000121",
          "town12_clear_frame_000034", "town12_cloudy_frame_000199"]

def gt_of(pid):
    return Image.fromarray(np.load(os.path.join(CACHE, pid + ".npz"))["gt"])

def label(im, text):
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, len(text) * 7 + 10, 18], fill=(0, 0, 0))
    d.text((5, 4), text, fill=(255, 255, 0))
    return im

def main():
    eval_pat, disp_pat, input_pat, prefix, best_name = sys.argv[1:6]
    sheet = Image.new("RGB", (1152, 216 * len(SCENES)))
    for i, pid in enumerate(SCENES):
        panels = [label(gt_of(pid).resize((384, 216)), "GT"),
                  label(Image.open(input_pat.format(pid=pid)).convert("RGB").resize((384, 216)), "input O"),
                  label(Image.open(eval_pat.format(pid=pid)).convert("RGB").resize((384, 216)), best_name)]
        for j, p in enumerate(panels):
            sheet.paste(p, (384 * j, 216 * i))
    contact = os.path.join(ROOT, f"media_{prefix}_contact.jpg")
    sheet.save(contact, quality=88)
    frames = []
    for idx in range(30, 80):
        pid = f"town10_disp_frame_{idx:06d}"
        path = disp_pat.format(pid=pid)
        if not os.path.exists(path):
            continue
        pair = Image.new("RGB", (1024, 288))
        pair.paste(label(gt_of(pid).resize((512, 288)), "GT"), (0, 0))
        pair.paste(label(Image.open(path).convert("RGB").resize((512, 288)), best_name), (512, 0))
        fp = os.path.join(ROOT, f"pair_{prefix}_{idx:06d}.png")
        pair.save(fp); frames.append(fp)
    print("disp frames", len(frames))
    lst = f"/tmp/{prefix}_frames.txt"
    with open(lst, "w") as f:
        for fr in frames:
            f.write(f"file '{fr}'\nduration 0.1\n")
        f.write(f"file '{frames[-1]}'\n")
    video = os.path.join(ROOT, f"media_{prefix}_video.mp4")
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst,
                    "-r", "10", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", video],
                   check=True, capture_output=True)
    for p in (contact, video):
        data = open(p, "rb").read()
        print(os.path.basename(p), len(data), hashlib.sha256(data).hexdigest())
    print("MEDIA_DONE")

if __name__ == "__main__":
    main()
