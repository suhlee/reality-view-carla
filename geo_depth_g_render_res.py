#!/usr/bin/env python3
"""서브1 G안 렌더 해상도 검증 (2026-12-28, Lee 지시).

깊이센서 조건(어안4 1920x1080+깊이센서, 시맨틱 GT 없음), ego Model3,
GT 뒤8m 위5m, 과거4 누적, 최신 조합 loss_alpha0+scale090 고정.

현황 분리(핵심): 헤드 학습 렌더는 512x288(TW,TH), 평가 렌더는
768x432가 기본이었다. 따라서 두 변수를 분리한다.
  추론만: 기존 alpha0 씨앗0/1/2 헤드로 렌더 512/768/1024
  재학습: 학습 렌더 768 / 1024로 alpha0 레시피 그대로 재학습(씨앗0,
          가능하면 씨앗1) 후 렌더 512/768/1024 교차 평가
학습 풀 맑음 1,301장, 800스텝, edge_w8, alpha_w0, augment,
lr 1e-3->1e-4 (기존 alpha0와 동일). 학습 목표 GT는 원본 gt.png
(1280x720)에서 해당 해상도로 직접 축소한다(768 캐시 업스케일 금지).
평가 GT도 원본에서 네이티브 해상도로 직접 축소.
지표: 네이티브 SSIM/엣지 + 공통 512(및 768) 다운스케일 SSIM/엣지
(해상도 착시 분리, 게이트는 공통512 기준), 원경 상단 1/3 띠,
커버리지, 속도, VRAM. 프레임 대표15/맑음9/비6/표시50/검증29.
게이트: ΔSSIM +0.01, 엣지 유지 >=80%, 커버리지 >=0.85.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
from PIL import Image

G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)
import geo_depth_g_reverify as R
import geo_depth_g_fisheye1080 as F
import geo_depth_g_clear_sweep as S
from geo_depth_common import DISP, REP, label
from geo_3dgs_render import render_gsplat
from geo_ego_separated import composite_ego_opaque, ego_pixel_mask
from geo_inpaint import fill_holes
from sdxl_lora_train import ssim_gray, edge_f1

OUT = os.path.join(G_ROOT, "out_g_render_res")
IMG = os.path.join(OUT, "img")
os.makedirs(IMG, exist_ok=True)
RES = [(512, 288), (768, 432), (1024, 576)]
SCALE = 0.9

_gt_cache = {}


def gt_at(run, idx, w, h):
    key = (run, idx, w, h)
    if key not in _gt_cache:
        p = os.path.join(F.DATA1080, run, f"frame_{idx:06d}", "gt.png")
        _gt_cache[key] = np.asarray(
            Image.open(p).convert("RGB").resize((w, h), Image.LANCZOS))
        if len(_gt_cache) > 60:
            _gt_cache.pop(next(iter(_gt_cache)))
    return _gt_cache[key]


def metrics_at(final, gt):
    return {"ssim": round(float(ssim_gray(final.mean(-1), gt.mean(-1))), 4),
            "edge_f1": round(float(edge_f1(final, gt)), 4)}


def down(img, w, h):
    return np.asarray(Image.fromarray(img).resize((w, h), Image.LANCZOS))


def render_final(g, run, idx, w, h):
    """렌더+구멍채움+자차합성+지표(네이티브/공통512/공통768/원경)."""
    t0 = time.perf_counter()
    raw, _hh, _z, alpha = render_gsplat(g, width=w, height=h,
                                        alpha_threshold=0.05,
                                        normalize=True)
    import torch
    torch.cuda.synchronize()
    render_ms = (time.perf_counter() - t0) * 1000
    hole = alpha < 0.05
    t1 = time.perf_counter()
    img = fill_holes(raw, hole, "harmonic_fast") if hole.any() else raw
    final = composite_ego_opaque(img)
    finish_ms = (time.perf_counter() - t1) * 1000
    gt = gt_at(run, idx, w, h)
    ego_frac = float(ego_pixel_mask(w, h).mean())
    cov = float((~hole).mean()) * (1 - ego_frac) + ego_frac
    far = slice(0, h // 3)
    out = {"native": metrics_at(final, gt),
           "common512": metrics_at(down(final, 512, 288),
                                   gt_at(run, idx, 512, 288)),
           "common768": metrics_at(down(final, 768, 432),
                                   gt_at(run, idx, 768, 432)),
           "far_native": metrics_at(final[far], gt[far]),
           "far_common512": metrics_at(down(final, 512, 288)[:96],
                                       gt_at(run, idx, 512, 288)[:96]),
           "coverage": round(cov, 4),
           "hole_frac": round(float(hole.mean()), 4),
           "render_ms": round(render_ms, 1),
           "finish_ms": round(finish_ms, 1)}
    return final, out


def load_heads(torch, names):
    heads = {}
    for name in names:
        if name.startswith("alpha0_s"):
            heads[name] = R.load_head(torch, "loss_" + name)
        else:
            p = os.path.join(OUT, name + ".pt")
            if not os.path.exists(p):
                print("missing head", name, flush=True)
                continue
            heads[name] = F.load36(torch, p)
    return heads


def phase_eval(head_names):
    data = R.setup1080()
    torch = R.init_dino(data)
    heads = load_heads(torch, head_names)
    frames = R.all_frames()[:int(os.environ.get("LIMIT_FRAMES","999"))]
    rep_ids = set(REP)
    rows = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for run, idx in frames:
        cur = F.load_frame_lru(run, idx)
        item = S.merge_var(cur, S.past_list(run, idx, 4))
        pid = f"{run}_frame_{idx:06d}"
        row = {"id": pid, "run": run, "index": idx,
               "pts": len(item["g"]["means"]), "arms": {}}
        for hname, head in heads.items():
            th = time.perf_counter()
            g = R.head_gaussians(item, head, torch)
            g["scales"] = g["scales"] * SCALE
            head_ms = (time.perf_counter() - th) * 1000
            for w, h in RES:
                arm = f"{hname}_r{w}"
                final, m = render_final(g, run, idx, w, h)
                m["head_ms"] = round(head_ms, 1)
                row["arms"][arm] = m
                if hname.endswith("_s0") and (pid in rep_ids
                                              or run == "town10_disp"):
                    Image.fromarray(final).save(
                        os.path.join(IMG, f"{pid}_{arm}.png"))
            del g
        rows.append(row)
        print(pid, {a: row["arms"][a]["common512"]["ssim"]
                    for a in list(row["arms"])[:6]},
              "arms", len(row["arms"]), flush=True)
        with open(os.path.join(OUT, os.environ.get("ROWS_OUT","rows_eval.json")), "w") as f:
            json.dump(rows, f, ensure_ascii=False)
    summary = {"eval_sec": round(time.time() - t0, 1),
               "eval_peak_vram_gb": round(
                   torch.cuda.max_memory_allocated() / 1e9, 2),
               "heads": list(heads), "frames": len(frames)}
    with open(os.path.join(OUT, os.environ.get("META_OUT","eval_meta.json")), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print("EVAL_DONE", summary, flush=True)


def phase_train(res, seed):
    w, h = res, res * 9 // 16
    name = f"alpha0_r{res}_s{seed}"
    if os.path.exists(os.path.join(OUT, name + ".pt")):
        print("skip trained", name, flush=True)
        return
    data = R.setup1080()
    torch = R.init_dino(data)
    pool = R.pool1301()
    # 학습 렌더 해상도 교체 + 목표 GT 원본에서 직접 축소
    S.TW, S.TH = w, h
    S.OUT = OUT
    orig_load = S.load_frame

    def load_gt_native(run, idx):
        item = dict(orig_load(run, idx))
        item["gt"] = gt_at(run, idx, w, h)
        return item
    S.load_frame = load_gt_native
    head = S.make_head(torch, weights=R.BODY_W, in_dim=36)
    try:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        info = F.train_with_seed(
            name, head, pool, torch, seed, steps=800, edge_w=8.0,
            alpha_w=0.0, augment=True, lr0=1e-3, lr1=1e-4)
    finally:
        S.load_frame = orig_load
    info.update({"seed": seed, "train_res": [w, h],
                 "train_sec_wall": round(time.time() - t0, 1),
                 "peak_vram_gb": round(
                     torch.cuda.max_memory_allocated() / 1e9, 2)})
    with open(os.path.join(OUT, f"train_info_{name}.json"), "w") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    print("TRAIN_DONE", name, info, flush=True)


def phase_timing():
    data = R.setup1080()
    torch = R.init_dino(data)
    heads = load_heads(torch, ["alpha0_s0"])
    head = heads["alpha0_s0"]
    res = {}
    for w, h in RES:
        renders, finishes, heads_ms = [], [], []
        for run, idx in DISP[:20]:
            cur = F.load_frame_lru(run, idx)
            item = S.merge_var(cur, S.past_list(run, idx, 4))
            th = time.perf_counter()
            g = R.head_gaussians(item, head, torch)
            g["scales"] = g["scales"] * SCALE
            heads_ms.append((time.perf_counter() - th) * 1000)
            _final, m = render_final(g, run, idx, w, h)
            renders.append(m["render_ms"])
            finishes.append(m["finish_ms"])
            del g, item
        res[f"r{w}"] = {
            "head_ms_median": round(float(np.median(heads_ms[2:])), 1),
            "render_ms_median": round(float(np.median(renders[2:])), 1),
            "finish_ms_median": round(float(np.median(finishes[2:])), 1),
            "n": len(renders) - 2}
        print("timing", w, res[f"r{w}"], flush=True)
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
         "--format=csv,noheader"], capture_output=True, text=True).stdout
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
         "--format=csv,noheader"], capture_output=True, text=True).stdout
    out = {"timing": res, "gpu_snapshot": gpu.strip(),
           "gpu_apps": apps.strip(),
           "note": "head+render+finish, merge/collect/DINO excluded"}
    with open(os.path.join(OUT, "timing.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("TIMING_DONE", out, flush=True)


def sheet(cells_spec, fname):
    rows = []
    for pid in REP:
        run, idx = pid.rsplit("_frame_", 1)
        cells = []
        for tag, arm in cells_spec:
            if arm is None:
                im = gt_at(run, int(idx), 512, 288)
            else:
                im = down(np.asarray(Image.open(os.path.join(
                    IMG, f"{pid}_{arm}.png")).convert("RGB")), 512, 288)
            cells.append(label(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    p = os.path.join(OUT, fname)
    Image.fromarray(np.vstack(rows)).save(p, quality=88)
    print("sheet", p, flush=True)
    return p


def phase_media(video_arm):
    sheet([("GT", None), ("infer r512", "alpha0_s0_r512"),
           ("infer r768", "alpha0_s0_r768"),
           ("infer r1024", "alpha0_s0_r1024")],
          "contact_render_res_infer.jpg")
    sheet([("GT", None), ("train512@r768", "alpha0_s0_r768"),
           ("train768@r768", "alpha0_r768_s0_r768"),
           ("train1024@r1024", "alpha0_r1024_s0_r1024")],
          "contact_render_res_retrain.jpg")
    frames_dir = os.path.join(OUT, "frames_video")
    os.makedirs(frames_dir, exist_ok=True)
    for nn, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = gt_at(run, idx, 512, 288)
        im = down(np.asarray(Image.open(os.path.join(
            IMG, f"{pid}_{video_arm}.png")).convert("RGB")), 512, 288)
        Image.fromarray(np.hstack([label(gt, f"GT {pid}"),
                                   label(im, f"{video_arm} {pid}")])
                        ).save(os.path.join(frames_dir, f"{nn:03d}.png"))
    video = os.path.join(OUT, f"gt_vs_render_res_{video_arm}.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(frames_dir, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", video],
                   check=True, capture_output=True)
    print("MEDIA_DONE", video, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    choices=("eval", "train", "timing", "media"))
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--heads", default="alpha0_s0,alpha0_s1,alpha0_s2,"
                                       "alpha0_r768_s0,alpha0_r1024_s0")
    ap.add_argument("--video-arm", default="alpha0_s0_r1024")
    args = ap.parse_args()
    if args.phase == "eval":
        phase_eval(args.heads.split(","))
    elif args.phase == "train":
        phase_train(args.res, args.seed)
    elif args.phase == "timing":
        phase_timing()
    elif args.phase == "media":
        phase_media(args.video_arm)
    print("DONE render_res", args.phase, flush=True)


if __name__ == "__main__":
    main()
