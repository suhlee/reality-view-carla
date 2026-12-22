#!/usr/bin/env python3
"""서브 트랙: 광선 임베딩 화면 평가 (2026-12-23).

4번 최고 설정(동시 입력, 렌더 scale40, 누적 0.8초, ema0.5,
자차 분리)을 고정하고 smooth(기존) / ray(lr3e-4) /
ray3(lr3e-3)를 같은 town10_day 구간(표시 50·키 26)에서
비교한다. 신뢰도 유지율 0.60/0.65/0.70을 모두 본다(리그
실험과 같은 튜닝 횟수). 대조군·리그 수치는 같은 프로토콜의
이전 기록을 보고서에서 함께 인용한다.
"""
import argparse, json, os, statistics, subprocess, sys
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
from geo_flicker import label_frame                      # noqa: E402
from geo_vggt_native import Cache, INDICES, NEEDED, RUN, VggtNative, collect  # noqa
from geo_vggt_ray_embedding import attach_ray            # noqa: E402
from geo_vggt_token_ft2_eval import eval_pointcloud      # noqa: E402
from geo_nosem import warmup_splat_kernel                # noqa: E402
from geo_video import _load_gt, _load_meta               # noqa: E402

SMOOTH = os.path.join(
    ROOT, "sub-ft2-smooth/calibration_tokens_vggt_ft2_2000.pth")
RAY = os.path.join(ROOT, "sub-ray-embedding/ray_embedding_vggt.pth")
RAY3 = os.path.join(ROOT, "sub-ray-embedding-lr3/ray_embedding_vggt.pth")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", default="smooth,ray,ray3")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    gts = [_load_gt(ROOT, RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, RUN, i) for i in INDICES]
    print("warmup", warmup_splat_kernel(), flush=True)
    net = VggtNative(); net.token = None
    ray = attach_ray(net.model, net.torch)
    ray.enabled = False
    ray_weights = {
        "ray": net.torch.load(RAY, map_location="cuda",
                              weights_only=True),
        "ray3": net.torch.load(RAY3, map_location="cuda",
                               weights_only=True),
    }

    def set_token(self, token):
        if token == self.token:
            return
        torch = self.torch
        ckpt = torch.load(SMOOTH, map_location="cuda",
                          weights_only=True)
        self.model.calib_tokens.load_state_dict(
            {k.removeprefix("calib_tokens."): v
             for k, v in ckpt.items()}, strict=True)
        if token in ray_weights:
            ray.load_state_dict(ray_weights[token], strict=False)
            ray.enabled = True
        else:
            ray.enabled = False
        self.token = token
        print("token ->", token, "ray", ray.enabled, flush=True)

    VggtNative.set_token = set_token
    cache = Cache(net)
    results, images, timing = {}, {}, {}
    for tname in args.tokens.split(","):
        cache.prefetch("surround", tname)
        timing[tname] = {
            "infer_ms_median": round(statistics.median(
                [cache.data[("surround", tname, i)]["infer_ms"]
                 for i in NEEDED]), 1),
            "peak_vram_mib": int(net.peak_mib),
        }
        for conf in (0.60, 0.65, 0.70):
            name = f"{tname}_conf{conf}"
            kp, cms = collect(cache, "surround", tname, "depth_ray",
                              conf, "raw", "a08")
            m, imgs = eval_pointcloud(name, kp, cms, gts, metas)
            m.update({"token": tname, "conf_keep": conf})
            results[name] = m; images[name] = imgs
            json.dump({"results": results, "timing": timing},
                      open(os.path.join(args.out,
                                        "summary_partial.json"), "w"),
                      ensure_ascii=False, indent=2)
    json.dump({"results": results, "timing": timing},
              open(os.path.join(args.out, "summary.json"), "w"),
              ensure_ascii=False, indent=2)
    # 대표 화면은 conf0.65에서 더 나은 광선 변형(사전 규칙)
    cand = [n for n in ("ray_conf0.65", "ray3_conf0.65")
            if n in results]
    name = max(cand, key=lambda n: results[n]["ssim_mean"])
    imgs = images[name]; mid = len(INDICES) // 2
    Image.fromarray(label_frame(
        gts[mid], imgs[mid],
        f"sub ray embedding {name} SSIM {results[name]['ssim_mean']}",
        smoothing="slerp2_ema05")).save(
        os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    seg = os.path.join(args.out, "frames"); os.makedirs(seg, exist_ok=True)
    for n, (img, gt) in enumerate(zip(imgs, gts)):
        Image.fromarray(label_frame(
            gt, img, f"sub ray frame {INDICES[n]}",
            smoothing="slerp2_ema05")).save(
            os.path.join(seg, f"frame_{n:04d}.png"))
    ff = "ffmpeg"
    try:
        subprocess.run([ff, "-version"], capture_output=True, check=True)
    except Exception:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [ff, "-y", "-framerate", "10", "-i",
         os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "18",
         os.path.join(args.out, "gt_vs_ray.mp4")],
        check=True, capture_output=True)
    print("DONE", name, results[name]["ssim_mean"], flush=True)


if __name__ == "__main__":
    main()
