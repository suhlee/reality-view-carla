#!/usr/bin/env python3
"""T안 2단계: FLUX.1 schnell 아틀라스 인페인팅 제로샷 (2026-12-30 Lee 지시).

T-O 월드 정렬 지면 아틀라스 768(+-15m, 셀 3.91cm)의 미관측 셀만
FLUX 인페인팅으로 채우고, O안 메시 렌더 구멍 중 지면 광선 픽셀만
아틀라스 색으로 교체한다. 관측 셀은 합성에서 원본 고정(신뢰도 팔 제외).
생성은 3D(아틀라스)에서, 렌더는 결정론적이라 시점 이동이 묶이지 않는다.

팔 (생성 아틀라스):
  flux_accum_s07       과거8장 누적 관측, 강도 0.7, 마스크=미관측
  flux_accum_s03       누적, 강도 0.3
  flux_cur_s07         현재 프레임 관측만, 강도 0.7
  flux_accum_conf_s07  누적+신뢰도: 저신뢰 관측(점수<3 또는 비 관측)도
                       생성 허용, 고신뢰 관측만 고정 (1단계 관측 오염 대응)
합성 변형: fixed(마스크만 생성본) / blend50(마스크 안 생성50%+조화50%)
            / raw(전 셀 생성본, 진단)
자차 풋프린트(|x|<2.6,|y|<1.1)는 마스크에 강제 포함(그림자 묻음 방지).
아틀라스는 전방이 위로 오도록 회전해 생성하고 되돌린다.

조건: 어안4 RGB+깊이센서만, 시맨틱 GT 금지. FLUX.1 schnell Apache-2.0
(unsloth 미러, 서브2에서 해시 검증). 게이트 대표15 +0.01(기준
base_harmonic 같은 데이터 / O 0.6746 참고), 엣지 유지 80%, 표시50 하락 없음.
VRAM 가드: 시작 사용<=48,943MiB 확인은 실행 스크립트, 실행 중 여유
<6,144MiB면 자기 프로세스만 중단. 삭제 없음, 체크포인트 재개 가능.
"""
import argparse, json, math, os, subprocess, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw
import cv2
import t_stage1 as S

RES = 768
ARMS = ["flux_accum_s07", "flux_accum_s03", "flux_cur_s07",
        "flux_accum_conf_s07", "flux_accum_s015", "flux_accum_ens_s07"]
# ens: 시드 0~3 평균 아틀라스 (O2 Q10 시드 앙상블 이득의 아틀라스판)
CFG = {}


def prep_frame(job):
    run, idx = job
    pid = f"{run}_frame_{idx:06d}"
    path = os.path.join(CFG["out"], "prep", pid + ".npz")
    if os.path.isfile(path):
        return pid
    t0 = time.perf_counter()
    rain = S.rain_detect(run, idx)
    spec = S.SPECS[1 if rain else 0]
    verts, tris, uvs, tri_cam, textures = S.build_mesh_uv(run, idx, spec)
    frag = S.FragRenderer().fragments(verts, tris, uvs)
    raw, hole = S.pixtex_raw(frag, uvs, tri_cam, textures)
    base = S.harmonic_fill(raw, hole)
    gx, gy, gvalid = S.ground_hole_map(hole)
    cur = S.ground_points(run, idx, min_depth=spec["min_depth"])
    R_cur, t_cur = S.pose(run, idx)
    past = []
    for pi in S.past_indices(run, idx, 8):
        R_p, t_p = S.pose(run, pi)
        rel = (R_cur.T @ R_p, R_cur.T @ (t_p - t_cur))
        past.append(S.ground_points(run, pi, rel=rel,
                                    min_depth=spec["min_depth"]))
    col_c, obs_c, _, cnt_c = S.build_atlas([cur], RES)
    col_a, obs_a, _, cnt_a = S.build_atlas([cur] + past, RES)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path, base=base, hole=hole, gvalid=gvalid,
        gx=gx.astype(np.float32), gy=gy.astype(np.float32),
        col_c=col_c, obs_c=obs_c, cnt_c=cnt_c,
        col_a=col_a, obs_a=obs_a, cnt_a=cnt_a,
        rain=np.bool_(rain), sec=np.float32(time.perf_counter() - t0))
    print("prep", pid, "rain" if rain else "clear",
          "obs_cur", round(float(obs_c.mean()), 3),
          "obs_accum", round(float(obs_a.mean()), 3),
          round(time.perf_counter() - t0, 1), "s", flush=True)
    return pid


def ego_mask():
    cell = 2 * S.ATLAS_HALF / RES
    xs = -S.ATLAS_HALF + (np.arange(RES) + 0.5) * cell
    X, Y = np.meshgrid(xs, xs)
    return (np.abs(X) < 2.6) & (np.abs(Y) < 1.1)


EGO_M = ego_mask()


def fast_atlas_harmonic(color, obs):
    """192 축소 조화 채움 후 확대 (768 CG가 프레임당 수십 초라서).
    생성 입력은 이미 기존 조화 채움으로 만들었고, 이건 합성 블렌드
    기준선용 근사다. 관측 셀은 원본 고정."""
    w = obs.astype(np.float32)
    num = cv2.resize(color * w[..., None], (192, 192),
                     interpolation=cv2.INTER_AREA)
    den = cv2.resize(w, (192, 192), interpolation=cv2.INTER_AREA)
    small_c = num / np.maximum(den[..., None], 1e-6)
    small_o = den > 0.05
    filled = S.atlas_harmonic(small_c, small_o)
    up = cv2.resize(filled, (RES, RES), interpolation=cv2.INTER_LINEAR)
    out = up.copy()
    out[obs] = color[obs]
    return np.clip(out, 0, 255)


def arm_input(prep, arm):
    """(입력 아틀라스 조화채움, 생성 마스크, 고정 관측 마스크, 관측 색)"""
    if arm == "flux_cur_s07":
        col, obs, cnt = prep["col_c"], prep["obs_c"], prep["cnt_c"]
        key = "cur"
    else:
        col, obs, cnt = prep["col_a"], prep["obs_a"], prep["cnt_a"]
        key = "accum"
    cache = prep.setdefault("_harm_cache", {})
    if key not in cache:
        cache[key] = fast_atlas_harmonic(col, obs)
    harm = cache[key]
    if arm == "flux_accum_conf_s07":
        fixed = obs & (cnt >= 3) & (~bool(prep["rain"]))
    else:
        fixed = obs.copy()
    fixed &= ~EGO_M
    mask = ~fixed
    return harm, mask, fixed, col


def prompt_for(run, rain):
    if rain:
        w = "wet asphalt after rain, dark reflective road surface"
    elif "cloudy" in run:
        w = "overcast daylight asphalt"
    else:
        w = "sunny daylight asphalt"
    return ("top-down aerial view of city road surface texture, asphalt with "
            "white and yellow lane markings, crosswalk stripes, curbs and "
            f"sidewalks at the edges, photorealistic, {w}, seamless ground "
            "texture, no cars, no buildings, no sky")


def generate(pipe, torch, jobs, preps):
    gen_dir = os.path.join(CFG["out"], "gen")
    os.makedirs(gen_dir, exist_ok=True)
    timing = {}
    for arm in ARMS:
        strength = (0.15 if arm.endswith("_s015") else
                    0.3 if arm.endswith("_s03") else 0.7)
        seeds = [0, 1, 2, 3] if "_ens_" in arm else [0]
        secs = []
        for run, idx in jobs:
            pid = f"{run}_frame_{idx:06d}"
            outp = os.path.join(gen_dir, f"{pid}_{arm}.png")
            if os.path.isfile(outp):
                continue
            free, total = torch.cuda.mem_get_info()
            if free < 6144 * 1024 * 1024:
                raise RuntimeError(f"VRAM guard: free {free/2**20:.0f}MiB")
            harm, mask, fixed, col = arm_input(preps[pid], arm)
            img = Image.fromarray(np.rot90(
                np.clip(harm, 0, 255).astype(np.uint8)))
            mimg = Image.fromarray(np.rot90((mask * 255).astype(np.uint8)))
            t0 = time.perf_counter()
            acc = None
            for seed in seeds:
                gen = pipe(prompt=prompt_for(run, bool(preps[pid]["rain"])),
                           image=img, mask_image=mimg, height=RES, width=RES,
                           num_inference_steps=4, guidance_scale=0.0,
                           max_sequence_length=256, strength=strength,
                           generator=torch.Generator("cuda").manual_seed(seed)
                           ).images[0]
                arr = np.rot90(np.asarray(gen.resize((RES, RES))),
                               -1).astype(np.float32)
                acc = arr if acc is None else acc + arr
            secs.append(time.perf_counter() - t0)
            back = np.clip(acc / len(seeds), 0, 255).astype(np.uint8)
            Image.fromarray(back).save(outp)
            print("gen", arm, pid, round(secs[-1], 2), "s", flush=True)
        timing[arm] = round(float(np.mean(secs)), 3) if secs else None
    return timing


def composite_atlas(prep, arm, gen):
    harm, mask, fixed, col = arm_input(prep, arm)
    gen = gen.astype(np.float32)
    out = {}
    f = fixed[..., None].astype(np.float32)
    out["fixed"] = f * col + (1 - f) * gen
    m = mask[..., None].astype(np.float32)
    for a, tag in ((0.25, "blend25"), (0.5, "blend50")):
        blend = harm + a * m * (gen - harm)
        out[tag] = f * col + (1 - f) * blend
    out["raw"] = gen
    return out


_EGO_OVERLAY = None


def ego_overlay():
    """자차 합성은 시점 고정이라 흑/백 배경 2회 렌더로 알파+색을 풀어
    재사용한다 (apply_ego 5.75s/회 -> numpy 합성). 파일 캐시."""
    global _EGO_OVERLAY
    if _EGO_OVERLAY is None:
        path = os.path.join(CFG["out"], "ego_overlay.npz")
        if os.path.isfile(path):
            d = np.load(path)
            _EGO_OVERLAY = (d["alpha"], d["color"])
        else:
            black = S.apply_ego(np.zeros((432, 768, 3), np.uint8))
            white = S.apply_ego(np.full((432, 768, 3), 255, np.uint8))
            alpha = 1.0 - (white.astype(np.float32)
                           - black.astype(np.float32)).mean(-1) / 255.0
            alpha = np.clip(alpha, 0, 1)
            color = np.where(alpha[..., None] > 1e-3,
                             black.astype(np.float32)
                             / np.maximum(alpha[..., None], 1e-3), 0)
            color = np.clip(color, 0, 255).astype(np.float32)
            np.savez_compressed(path, alpha=alpha.astype(np.float32),
                                color=color)
            _EGO_OVERLAY = (alpha, color)
    return _EGO_OVERLAY


def apply_ego_fast(img):
    alpha, color = ego_overlay()
    out = alpha[..., None] * color + (1 - alpha[..., None]) * img
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def evaluate_frame(job):
    run, idx = job
    img_dir = os.path.join(CFG["out"], "img")
    os.makedirs(img_dir, exist_ok=True)
    if True:
        pid = f"{run}_frame_{idx:06d}"
        prep = dict(np.load(os.path.join(CFG["out"], "prep", pid + ".npz")))
        gt = S.load_gt(run, idx)
        arms = {}
        base_final = apply_ego_fast(prep["base"].copy())
        arms["base_harmonic"] = S.metrics(base_final, gt, prep["hole"])
        harm_a = arm_input(prep, "flux_accum_s07")[0]
        harm_img = S.apply_atlas(prep["base"], harm_a, prep["gx"],
                                 prep["gy"], prep["gvalid"])
        arms["atlas_accum_harmonic"] = S.metrics(
            apply_ego_fast(harm_img), gt, prep["hole"])
        finals = {"base_harmonic": base_final}
        for arm in ARMS:
            gen = np.asarray(Image.open(os.path.join(
                CFG["out"], "gen", f"{pid}_{arm}.png")).convert("RGB"))
            for variant, atlas in composite_atlas(prep, arm, gen).items():
                name = f"{arm}_{variant}"
                img = S.apply_atlas(prep["base"], atlas, prep["gx"],
                                    prep["gy"], prep["gvalid"])
                final = apply_ego_fast(img)
                arms[name] = S.metrics(final, gt, prep["hole"])
                finals[name] = final
                if variant == "fixed":
                    near = prep["gvalid"] & (np.hypot(prep["gx"], prep["gy"])
                                             <= 10.0)
                    img_n = S.apply_atlas(prep["base"], atlas, prep["gx"],
                                          prep["gy"], near)
                    final_n = apply_ego_fast(img_n)
                    arms[name + "_near10"] = S.metrics(final_n, gt,
                                                       prep["hole"])
                    finals[name + "_near10"] = final_n
        if pid in S.REP or run == "town10_disp":
            Image.fromarray(gt).save(os.path.join(img_dir, pid + "_gt.png"))
            for name, final in finals.items():
                Image.fromarray(final).save(
                    os.path.join(img_dir, f"{pid}_{name}.png"))
        row = {"id": pid, "run": run, "index": idx,
               "rain": bool(prep["rain"]), "arms": arms}
        print("eval", pid, {k: v["ssim_gt"] for k, v in arms.items()
                            if k.endswith("_fixed") or
                            k == "base_harmonic"}, flush=True)
        return row


def evaluate(jobs, workers=4):
    if workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.Pool(workers, initializer=_init,
                     initargs=(CFG,)) as pool:
            return pool.map(evaluate_frame, jobs)
    return [evaluate_frame(j) for j in jobs]


def aggregate(rows):
    subsets = {
        "eval15": lambda r: (r["run"], r["index"]) in set(S.EVAL15),
        "clear9": lambda r: (r["run"], r["index"]) in set(S.EVAL15)
                            and r["run"] != "town10_rain",
        "rain6": lambda r: r["run"] == "town10_rain"
                           and (r["run"], r["index"]) in set(S.EVAL15),
        "disp50": lambda r: r["run"] == "town10_disp",
    }
    out = {}
    for key, pred in subsets.items():
        sub = [r for r in rows if pred(r)]
        if not sub:
            continue
        arms = {}
        base_ssim = float(np.mean([r["arms"]["base_harmonic"]["ssim_gt"]
                                   for r in sub]))
        base_edge = float(np.mean([r["arms"]["base_harmonic"]["edge_f1_gt"]
                                   for r in sub]))
        for a in sub[0]["arms"]:
            m = {k: round(float(np.mean([r["arms"][a][k] for r in sub])), 4)
                 for k in ("ssim_gt", "psnr_gt", "edge_f1_gt", "hole_psnr")}
            m["delta_vs_base_harmonic"] = round(m["ssim_gt"] - base_ssim, 4)
            m["edge_ret"] = round(m["edge_f1_gt"] / max(base_edge, 1e-9), 4)
            arms[a] = m
        out[key] = {"n": len(sub), "arms": arms}
    return out


def ground_render(atlas, eye, pitch_deg):
    """아틀라스 지면 평면을 임의 시점으로 렌더 (시점 자유 검증)."""
    p = math.radians(pitch_deg)
    f = np.array([math.cos(p), 0.0, math.sin(p)])
    rvec = np.array([0.0, 1.0, 0.0])
    u = np.cross(f, rvec)
    px, py = np.meshgrid(np.arange(768), np.arange(432))
    a = (px + 0.5 - 384.0) / 384.0
    b = (216.0 - (py + 0.5)) / 384.0
    dirs = f[None, None, :] + a[..., None] * rvec + b[..., None] * u
    dz = dirs[..., 2]
    t = np.where(dz < -1e-6, -eye[2] / np.where(dz < -1e-6, dz, -1), np.inf)
    gx = eye[0] + t * dirs[..., 0]
    gy = eye[1] + t * dirs[..., 1]
    valid = np.isfinite(t) & (np.abs(gx) <= S.ATLAS_HALF) \
        & (np.abs(gy) <= S.ATLAS_HALF)
    cell = 2 * S.ATLAS_HALF / RES
    mx = ((gx + S.ATLAS_HALF) / cell - 0.5).astype(np.float32)
    my = ((gy + S.ATLAS_HALF) / cell - 0.5).astype(np.float32)
    sampled = cv2.remap(np.clip(atlas, 0, 255).astype(np.uint8), mx, my,
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img = np.full((432, 768, 3), 135, np.uint8)
    img[valid] = sampled[valid]
    return img


def make_media(best, preps):
    img_dir = os.path.join(CFG["out"], "img")
    rows = []
    for pid in S.REP:
        cells = []
        for suffix, tag in (("gt", "GT"), ("base_harmonic", "base"),
                            (best, best)):
            im = np.asarray(Image.open(os.path.join(
                img_dir, f"{pid}_{suffix}.png")).convert("RGB")
                .resize((512, 288), Image.LANCZOS))
            cells.append(S.label(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(CFG["out"], f"contact_{best}.jpg"), quality=88)
    # 아틀라스 자체 + 시점 이동 3시점 (대표 프레임 1장)
    pid = S.REP[0]
    prep = preps[pid]
    arm = max([a for a in ARMS if best.startswith(a + "_")], key=len)
    variant = best[len(arm) + 1:].replace("_near10", "")
    gen = np.asarray(Image.open(os.path.join(
        CFG["out"], "gen", f"{pid}_{arm}.png")).convert("RGB"))
    atlas = composite_atlas(prep, arm, gen)[variant]
    views = [("atlas top-down (fwd right)", np.rot90(
                np.clip(atlas, 0, 255).astype(np.uint8))
                .transpose(1, 0, 2) if False else
                np.clip(atlas, 0, 255).astype(np.uint8)),
             ("rear8m up5m", ground_render(atlas, (-8, 0, 5), -25)),
             ("side right", ground_render(atlas, (0, -10, 4), -22)),
             ("high rear", ground_render(atlas, (-6, 0, 12), -55))]
    cells = []
    for tag, im in views:
        im = np.asarray(Image.fromarray(im).resize((512, 288),
                                                   Image.LANCZOS)) \
            if im.shape[:2] != (288, 512) else im
        cells.append(S.label(im, tag))
    Image.fromarray(np.vstack([np.hstack(cells[:2]),
                               np.hstack(cells[2:])])).save(
        os.path.join(CFG["out"], "viewpoint_check.jpg"), quality=88)
    # 표시50 영상 GT|best + 배경 움직임 비율
    fdir = os.path.join(CFG["out"], "frames_best")
    os.makedirs(fdir, exist_ok=True)
    gt_seq, im_seq = [], []
    for n, (run, idx) in enumerate(S.DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = np.asarray(Image.open(os.path.join(
            img_dir, pid + "_gt.png")).convert("RGB"))
        im = np.asarray(Image.open(os.path.join(
            img_dir, f"{pid}_{best}.png")).convert("RGB"))
        gt_seq.append(gt.astype(np.float32)); im_seq.append(im.astype(np.float32))
        pair = np.hstack([S.label(np.asarray(Image.fromarray(gt)
                                             .resize((512, 288))), "GT"),
                          S.label(np.asarray(Image.fromarray(im)
                                             .resize((512, 288))), best)])
        Image.fromarray(pair).save(os.path.join(fdir, f"{n:03d}.png"))
    ffmpeg = CFG.get("ffmpeg") or "ffmpeg"
    subprocess.run([ffmpeg, "-y", "-framerate", "10", "-i",
                    os.path.join(fdir, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart",
                    os.path.join(CFG["out"], f"gt_vs_{best}.mp4")],
                   check=False, capture_output=True)
    def motion(seq):
        return float(np.mean([np.abs(seq[i + 1] - seq[i]).mean()
                              for i in range(len(seq) - 1)]))
    return {"bg_motion_ratio": round(motion(im_seq) / max(motion(gt_seq),
                                                          1e-9), 4)}


def _init(cfg):
    CFG.update(cfg)
    S.CFG.update(cfg)
    cv2.setNumThreads(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ffmpeg", default="")
    ap.add_argument("--frames", default="all",
                    choices=("smoke", "eval15", "disp50", "all"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cfg = {"data": os.path.abspath(args.data),
           "code": os.path.abspath(args.code),
           "out": os.path.abspath(args.out), "ffmpeg": args.ffmpeg,
           "g_img": ""}
    _init(cfg)
    os.makedirs(cfg["out"], exist_ok=True)
    jobs = {"smoke": S.EVAL15[:2], "eval15": S.EVAL15, "disp50": S.DISP,
            "all": S.EVAL15 + S.DISP}[args.frames]
    t0 = time.time()
    if args.workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.Pool(args.workers, initializer=_init,
                     initargs=(cfg,)) as pool:
            pool.map(prep_frame, jobs)
    else:
        [prep_frame(j) for j in jobs]
    preps = {}
    for run, idx in jobs:
        pid = f"{run}_frame_{idx:06d}"
        preps[pid] = dict(np.load(os.path.join(cfg["out"], "prep",
                                               pid + ".npz")))
    print("prep done", round(time.time() - t0, 1), "s", flush=True)
    gen_dir = os.path.join(cfg["out"], "gen")
    missing = [(r, i, a) for r, i in jobs for a in ARMS
               if not os.path.isfile(os.path.join(
                   gen_dir, f"{r}_frame_{i:06d}_{a}.png"))]
    if missing:
        import torch
        from diffusers import FluxInpaintPipeline
        free, total = torch.cuda.mem_get_info()
        print("VRAM free MiB", free // 2**20, "total", total // 2**20,
              flush=True)
        pipe = FluxInpaintPipeline.from_pretrained(
            "unsloth/FLUX.1-schnell", torch_dtype=torch.bfloat16).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        print("pipe loaded", round(time.time() - t0, 1), "s", flush=True)
        timing = generate(pipe, torch, jobs, preps)
        del pipe
        torch.cuda.empty_cache()
    else:
        print("gen cache complete, skip pipe load", flush=True)
        timing = {a: None for a in ARMS}
    ego_overlay()  # 워커들이 파일 캐시를 읽도록 먼저 생성
    rows = evaluate(jobs, workers=args.workers)
    agg = aggregate(rows)
    best = None
    if "eval15" in agg:
        cand = {a: m for a, m in agg["eval15"]["arms"].items()
                if a.startswith("flux_")}
        best = max(cand, key=lambda a: cand[a]["ssim_gt"])
    media = make_media(best, preps) if best and args.frames == "all" else {}
    summary = {"experiment": "T stage2 FLUX atlas inpainting zero-shot",
               "condition": "fisheye4 RGB+depth only, no semantic GT, "
                            "atlas768 +-15m, ego Model3 rear8m up5m, "
                            "eval 768x432",
               "model": "unsloth/FLUX.1-schnell mirror (Apache-2.0, "
                        "hash-verified on sub2)",
               "data": cfg["data"], "frames": args.frames,
               "gen_sec_per_frame": timing, "best_eval15": best,
               "media": media, "agg": agg, "rows": rows,
               "total_sec": round(time.time() - t0, 1)}
    path = os.path.join(cfg["out"], f"summary_stage2_{args.frames}.json")
    with open(path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    for k, v in agg.items():
        print(k, "n", v["n"], flush=True)
        for a, m in v["arms"].items():
            print(" ", a, m["ssim_gt"], "d", m["delta_vs_base_harmonic"],
                  "edge", m["edge_f1_gt"], "ret", m["edge_ret"],
                  "psnr", m["psnr_gt"], flush=True)
    print("BEST", best, "DONE", path, flush=True)


if __name__ == "__main__":
    main()
