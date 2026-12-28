#!/usr/bin/env python3
"""서브2 O2안(방법 2) 약한 강도 재실험: strength 0.05/0.10/0.15 (2026-12-28, Lee 19:14 승인).

Lee 승인: O안 신경 텍스처 종료 뒤 방법 2, 이름은 O2안(2026-12-28 18:28). 새 알파벳 대안이 아니라 O안 하이브리드(메시 픽셀 텍스처 + 구멍 G 렌더 채움 + 경계 보정) 위에 SDXL 수리 단계를 얹은 O안 하위 갈래다. O안 메시 픽셀 텍스처
(trilinear) 최종본(하이브리드 G 채움 + 포아송 ±30, 자차 합성 전)을
SDXL 이미지 조건(img2img)으로 직접 주고, 생성 결과는 수리 마스크
안에서만 합성한다. 마스크 밖(관측 영역)은 픽셀 단위로 정확히 보존됨을
assert와 실측(변화 픽셀 비율 0)으로 검증한다. C안 단독이 아니라
O안 위 수리 단계로 분리 판단한다. F안 채움 실패 함정(생성이 관측
영역을 덮어써 나빠짐)을 구조적으로 차단한다.

조건: 깊이센서 모드, 어안4 RGB 1920x1080 + 깊이센서 960x540(깊이만,
의미 정답 없음), Model3 자차 합성(수리 뒤 동일 적용), 정답 뒤8m·위5m,
평가 768x432, 대표15/맑음9/비6/표시50/검증29 총 94장, 서브2 재수집.
기준: 픽셀 trilinear 대표15 0.6746, 표시50 0.6632, 검증29 0.7080,
윤곽 F1 0.5233. 채택 게이트 ΔSSIM>=+0.01, 엣지 유지>=80%, 덮임>=0.85.

팔 (사전 등록, 기존 SDXL 수리 전례 strength 0.25/0.35, steps20,
guidance5, seed0):
  base          : 픽셀 trilinear 재구축(기준선 재현 검증)
  repair_s025   : 수리 마스크=구멍 팽창 4px, strength 0.25
  repair_s035   : 수리 마스크=구멍 팽창 4px, strength 0.35
  repair_far025 : 수리 마스크=구멍 팽창 4px + 관측 중 LOD>=1.5(먼 곳
                  밉맵으로 뭉개진 흐린 영역), strength 0.25.
                  이 팔만 흐린 관측 영역을 건드리며, 마스크 밖 보존은
                  동일하게 검증한다.

단계: prep(CPU, 94장 입력 캐시+기준선 재구축) -> gen(GPU, SDXL
img2img, VRAM 여유 감시: 여유 12GiB 미만이면 중단) -> eval(CPU,
합성·자차·지표·사진·영상).
"""
import argparse, json, math, os, subprocess, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
from PIL import Image, ImageDraw
import cv2

ROOT = "/mnt/hdd/suhlee/o-sdxl-repair-20261228"
CACHE = os.path.join(ROOT, "cache")
OUT = os.path.join(ROOT, "out_weak")
IMG = os.path.join(OUT, "img")
MODEL = os.path.join(ROOT, "sdxl-base-1.0")
PREV = "/mnt/hdd/suhlee/o-mesh-fill-20261228"
BOUND = "/mnt/hdd/suhlee/o-mesh-boundary-20261228"
HOLE = "/mnt/hdd/suhlee/o-hole-reduce-20261228"
PIX = "/mnt/hdd/suhlee/o-pixel-texture-20261228"
NEU = "/mnt/hdd/suhlee/o-neural-texture-20261228"
sys.path.insert(0, os.path.join(PREV, "code"))
sys.path.insert(0, os.path.join(BOUND, "code"))
sys.path.insert(0, os.path.join(HOLE, "code"))
sys.path.insert(0, os.path.join(PIX, "code"))
sys.path.insert(0, os.path.join(NEU, "code"))
sys.path.insert(0, os.path.expanduser("~/carla-work"))

BASE = "base"
ARMS = [BASE, "repair_s005", "repair_s010", "repair_s015", "repair_s025"]
WEAK = ["repair_s005", "repair_s010", "repair_s015"]
CFG = {"repair_s005": dict(strength=0.05, far=False),
       "repair_s010": dict(strength=0.10, far=False),
       "repair_s015": dict(strength=0.15, far=False),
       "repair_s025": dict(strength=0.25, far=False)}
PROMPT = ("photorealistic driving scene from behind and above a car, "
          "asphalt road with lane markings, sidewalk, buildings, trees, "
          "parked cars, daylight, sharp details")
NEGATIVE = "cartoon, painting, blurry, distorted, extra cars, text, watermark"


def jobs_all():
    from geo_depth_o_boundary_color import EVAL15, DISP, VAL29
    seen, jobs = set(), []
    for run, idx in EVAL15 + DISP + VAL29:
        if (run, idx) not in seen:
            seen.add((run, idx)); jobs.append((run, idx))
    return jobs


def repair_mask(hole, lod, far):
    m = cv2.dilate(hole.astype(np.uint8),
                   np.ones((9, 9), np.uint8)) > 0
    if far:
        m = m | ((~hole) & (lod >= 1.5))
    return m


# ---------------- prep (CPU) ----------------
def prep_one(job):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    run, idx = job
    pid = f"{run}_frame_{idx:06d}"
    path = os.path.join(CACHE, f"{pid}.npz")
    if os.path.exists(path):
        return pid + " cached"
    from geo_depth_o_boundary_color import load
    from geo_depth_o_hole_reduce import hybrid_poisson
    from geo_depth_o_neural_texture import render_features
    raw0, hole0, gt, g = load(pid, run, idx)
    f = render_features(run, idx)
    hole = f["hole"]
    hole_diff = float((hole != hole0).mean())
    base_pre = hybrid_poisson(f["tri"], hole, g)
    np.savez_compressed(path, tri=f["tri"], hole=hole, lod=f["lod"],
                        gt=gt, g=g, base_pre=base_pre,
                        hole_diff=np.float32(hole_diff),
                        rain_spec=np.bool_(f["rain_spec"]))
    return f"{pid} hole={hole.mean():.3f} hole_diff={hole_diff:.4f}"


def stage_prep(args):
    os.makedirs(CACHE, exist_ok=True)
    jobs = jobs_all()
    if args.smoke:
        jobs = jobs[:2]
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        for msg in pool.imap_unordered(prep_one, jobs):
            print(msg, flush=True)
    print("PREP_DONE", len(jobs), flush=True)


# ---------------- gen (GPU) ----------------
def vram_free_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total",
         "--format=csv,noheader,nounits"], text=True).strip()
    used, total = [int(x) for x in out.split(",")]
    return total - used, used, total


def stage_gen(args):
    import torch
    from diffusers import StableDiffusionXLImg2ImgPipeline
    free, used, total = vram_free_mib()
    print(f"GPU before load: used={used} total={total} free={free}MiB",
          flush=True)
    if free < 12 * 1024:
        print("ABORT: VRAM free < 12GiB", flush=True)
        sys.exit(3)
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        MODEL, torch_dtype=torch.float16, variant="fp16",
        use_safetensors=True)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    jobs = jobs_all()
    if args.smoke:
        jobs = jobs[:2]
    arms = [a for a in WEAK if not args.arm or a == args.arm]
    times = {}
    for arm in arms:
        cfg = CFG[arm]
        ts = []
        for run, idx in jobs:
            pid = f"{run}_frame_{idx:06d}"
            outp = os.path.join(CACHE, f"{pid}_{arm}_gen.png")
            if os.path.exists(outp) and not args.force:
                continue
            free, used, total = vram_free_mib()
            if free < 6 * 1024:
                print(f"ABORT mid-run {arm} {pid}: free={free}MiB",
                      flush=True)
                sys.exit(4)
            d = np.load(os.path.join(CACHE, f"{pid}.npz"))
            base_pre = d["base_pre"]
            gen = torch.Generator("cpu").manual_seed(0)
            t0 = time.perf_counter()
            out = pipe(prompt=PROMPT, negative_prompt=NEGATIVE,
                       image=Image.fromarray(base_pre),
                       strength=cfg["strength"], num_inference_steps=20,
                       guidance_scale=5.0, generator=gen).images[0]
            ms = (time.perf_counter() - t0) * 1000
            ts.append(ms)
            cand = np.asarray(out.convert("RGB").resize(
                (768, 432), Image.BILINEAR))
            Image.fromarray(cand).save(outp)
            print(arm, pid, round(ms), "ms free", free, flush=True)
        times[arm] = {"n": len(ts),
                      "ms_median": round(float(np.median(ts)), 1)
                      if ts else None,
                      "ms_mean": round(float(np.mean(ts)), 1)
                      if ts else None}
    free, used, total = vram_free_mib()
    print(f"GPU after: used={used} total={total} free={free}MiB",
          flush=True)
    json.dump(times, open(os.path.join(OUT, "gen_times_weak.json"), "w"),
              indent=2)
    print("GEN_DONE", times, flush=True)


# ---------------- eval (CPU) ----------------
def eval_one(job):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    run, idx = job
    pid = f"{run}_frame_{idx:06d}"
    from geo_depth_o_boundary_color import (apply_ego, metrics,
                                            boundary_gap, BANDS, REP)
    from sdxl_lora_train import ssim_gray, edge_f1
    d = np.load(os.path.join(CACHE, f"{pid}.npz"))
    tri, hole, lod, gt = d["tri"], d["hole"], d["lod"], d["gt"]
    base_pre = d["base_pre"]
    res, bands, gaps, preserve, mask_frac = {}, {}, {}, {}, {}
    for arm in ARMS:
        if arm == BASE:
            pre = base_pre
            mask = np.zeros_like(hole)
        else:
            cand = np.asarray(Image.open(
                os.path.join(CACHE, f"{pid}_{arm}_gen.png"))
                .convert("RGB"))
            mask = repair_mask(hole, lod, CFG[arm]["far"])
            pre = base_pre.copy()
            pre[mask] = cand[mask]
        changed_outside = float((pre[~mask] != base_pre[~mask]).any(-1)
                                .mean()) if (~mask).any() else 0.0
        assert changed_outside == 0.0, f"{pid} {arm} 마스크 밖 변화"
        preserve[arm] = changed_outside
        mask_frac[arm] = round(float(mask.mean()), 4)
        final = apply_ego(pre)
        res[arm] = metrics(final, gt, hole)
        gaps[arm] = round(boundary_gap(final, tri, hole), 3) \
            if hole.any() else 0.0
        bands[arm] = {b: {"ssim": float(ssim_gray(
            final[y0:y1].mean(-1), gt[y0:y1].mean(-1))),
            "edge_f1": float(edge_f1(final[y0:y1], gt[y0:y1]))}
            for b, (y0, y1) in BANDS.items()}
        if pid in REP or run == "town10_disp":
            os.makedirs(IMG, exist_ok=True)
            Image.fromarray(final).save(os.path.join(IMG, f"{pid}_{arm}.png"))
            Image.fromarray(gt).save(os.path.join(IMG, f"{pid}_gt.png"))
            Image.fromarray(pre).save(
                os.path.join(IMG, f"{pid}_{arm}_pre.png"))
            if arm != BASE:
                Image.fromarray((mask * 255).astype(np.uint8)).save(
                    os.path.join(IMG, f"{pid}_{arm}_mask.png"))
    row = {"id": pid, "run": run, "index": idx, "arms": res,
           "bands": bands, "boundary_gap": gaps,
           "preserve_changed_outside_frac": preserve,
           "mask_frac": mask_frac,
           "hole_frac": round(float(hole.mean()), 4),
           "hole_diff_rebuild": round(float(d["hole_diff"]), 6),
           "rain_spec": bool(d["rain_spec"])}
    print(pid, {a: res[a]["ssim_gt"] for a in ARMS},
          "mask", mask_frac, flush=True)
    return row


def aggregate(rows):
    from geo_depth_o_boundary_color import EVAL15, VAL29
    subsets = {
        "eval15": lambda r: (r["run"], r["index"]) in set(EVAL15),
        "clear9": lambda r: (r["run"], r["index"]) in set(EVAL15)
                            and r["run"] != "town10_rain",
        "rain6": lambda r: r["run"] == "town10_rain"
                           and (r["run"], r["index"]) in set(EVAL15),
        "disp50": lambda r: r["run"] == "town10_disp",
        "val29": lambda r: (r["run"], r["index"]) in set(VAL29),
    }
    out = {}
    for key, pred in subsets.items():
        sub = [r for r in rows if pred(r)]
        a_out = {}
        for arm in ARMS:
            a = {}
            for k in ("ssim_gt", "psnr_gt", "edge_f1_gt", "hist_corr_gt",
                      "hole_psnr", "hole_mae"):
                a[k] = round(float(np.mean(
                    [r["arms"][arm][k] for r in sub])), 4)
            a["boundary_gap"] = round(float(np.mean(
                [r["boundary_gap"][arm] for r in sub])), 3)
            a["mask_frac"] = round(float(np.mean(
                [r["mask_frac"][arm] for r in sub])), 4)
            a["preserve_changed_outside_max"] = max(
                r["preserve_changed_outside_frac"][arm] for r in sub)
            a["bands"] = {b: {"ssim": round(float(np.mean(
                [r["bands"][arm][b]["ssim"] for r in sub])), 4),
                "edge_f1": round(float(np.mean(
                    [r["bands"][arm][b]["edge_f1"] for r in sub])), 4)}
                for b in sub[0]["bands"][arm]}
            a_out[arm] = a
        base = a_out[BASE]["ssim_gt"]
        for arm in ARMS:
            a_out[arm]["delta_vs_base"] = round(
                a_out[arm]["ssim_gt"] - base, 4)
            a_out[arm]["wins_vs_base"] = int(sum(
                r["arms"][arm]["ssim_gt"] > r["arms"][BASE]["ssim_gt"]
                for r in sub))
            a_out[arm]["edge_retention"] = round(
                a_out[arm]["edge_f1_gt"] / a_out[BASE]["edge_f1_gt"], 4)
        out[key] = {"n": len(sub), "arms": a_out}
    return out


def label(im, text):
    pil = Image.fromarray(im.copy())
    d = ImageDraw.Draw(pil)
    d.rectangle([0, 0, 8 + 7 * len(text), 18], fill=(0, 0, 0))
    d.text((4, 3), text, fill=(255, 255, 0))
    return np.asarray(pil)


def make_media(best):
    from geo_depth_o_boundary_color import REP, DISP
    rows = []
    for pid in REP:
        gt = np.asarray(Image.open(os.path.join(IMG, f"{pid}_gt.png")))
        base = np.asarray(Image.open(os.path.join(IMG, f"{pid}_base.png")))
        cand = np.asarray(Image.open(
            os.path.join(IMG, f"{pid}_{best}.png")))
        rows.append(np.hstack([label(gt, "GT"), label(base, "pixtex base"),
                               label(cand, best)]))
    sheet = os.path.join(OUT, f"o2_contact_gt_base_{best}.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    # zoom: 가까운 지면 하단 절반 확대
    rows = []
    for pid in REP:
        gt = np.asarray(Image.open(os.path.join(IMG, f"{pid}_gt.png")))
        base = np.asarray(Image.open(os.path.join(IMG, f"{pid}_base.png")))
        cand = np.asarray(Image.open(
            os.path.join(IMG, f"{pid}_{best}.png")))
        crop = lambda im: np.asarray(Image.fromarray(im[216:])
                                     .resize((768, 432), Image.NEAREST))
        rows.append(np.hstack([label(crop(gt), "GT zoom"),
                               label(crop(base), "base zoom"),
                               label(crop(cand), best + " zoom")]))
    zsheet = os.path.join(OUT, f"o2_contact_zoom_base_{best}.jpg")
    Image.fromarray(np.vstack(rows)).save(zsheet, quality=90)
    fdir = os.path.join(OUT, f"o2_frames_{best}")
    os.makedirs(fdir, exist_ok=True)
    for n, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = np.asarray(Image.open(os.path.join(IMG, f"{pid}_gt.png")))
        im = np.asarray(Image.open(os.path.join(IMG, f"{pid}_{best}.png")))
        pair = np.hstack([label(gt, "GT"), label(im, best)])
        pair = np.asarray(Image.fromarray(pair).resize(
            (1024, 288), Image.LANCZOS))
        Image.fromarray(pair).save(os.path.join(fdir, f"{n:03d}.png"))
    video = os.path.join(OUT, f"o2_gt_vs_{best}.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "10", "-i",
         os.path.join(fdir, "%03d.png"), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", video],
        check=True, capture_output=True)
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,width,height,pix_fmt,"
         "avg_frame_rate,nb_frames", "-of", "json", video], text=True)
    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", video,
                          "-f", "null", "-"], capture_output=True,
                         text=True)
    return {"contact": sheet, "zoom": zsheet, "video": video,
            "ffprobe": json.loads(probe),
            "decode_ok": dec.returncode == 0,
            "decode_stderr": dec.stderr[:500]}


def stage_eval(args):
    os.makedirs(OUT, exist_ok=True)
    jobs = jobs_all()
    if args.smoke:
        jobs = jobs[:2]
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        rows = list(pool.imap(eval_one, jobs))
    agg = aggregate(rows) if not args.smoke else {}
    best = None
    if agg:
        best = max(WEAK, key=lambda a: agg["eval15"]["arms"][a]
                   ["ssim_gt"])
    media = make_media(best) if best else {}
    summary = {
        "condition": ("depth-sensor mode, fisheye4 RGB1920x1080 + depth "
                      "960x540 depth-only no semantic GT, Model3 ego, "
                      "GT rear8m up5m, eval 768x432, sub2 recollected, "
                      "eval15/clear9/rain6/disp50/val29 = 94 frames"),
        "experiment": ("O2 (method2, sub-branch of O hybrid): SDXL img2img repair on O pixel-texture "
                       "trilinear final (pre-ego), hard composite inside "
                       "repair mask only, observed outside mask preserved "
                       "exactly (assert + measured 0)"),
        "arms_cfg": CFG, "prompt": PROMPT, "negative": NEGATIVE,
        "steps": 20, "guidance": 5.0, "seed": 0,
        "baseline_reference": {"eval15": 0.6746, "disp50": 0.6632,
                               "val29": 0.7080, "edge15": 0.5233},
        "best_arm_by_eval15": best, "agg": agg, "media": media,
        "rows": rows}
    name = "summary_weak_smoke.json" if args.smoke else "summary_weak.json"
    json.dump(summary, open(os.path.join(OUT, name), "w"),
              ensure_ascii=False, indent=1)
    print("EVAL_DONE best", best, flush=True)
    if agg:
        for k, v in agg.items():
            print(k, {a: (v["arms"][a]["ssim_gt"],
                          v["arms"][a]["delta_vs_base"],
                          v["arms"][a]["edge_f1_gt"]) for a in ARMS},
                  flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "gen", "eval"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--arm", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"prep": stage_prep, "gen": stage_gen, "eval": stage_eval}[a.stage](a)
