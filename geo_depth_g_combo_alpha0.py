#!/usr/bin/env python3
"""서브1 G안 조합 검증: loss_alpha0 학습 헤드 + scale090 (2026-12-28).

깊이센서 조건(어안4 1920x1080+깊이센서, 시맨틱 GT 없음), ego Model3,
GT 뒤8m 위5m. 기존 재검증(geo_depth_g_reverify)의 체크포인트 재사용:
후보 fisheye1080_s{0,1,2}, loss_alpha0_s{0,1,2} (맑음 1,301장, 800스텝).
재학습 없음. 공정 비교: 같은 평가 프레임(대표15/맑음9/비6/표시50/검증29),
후보·alpha0 각각 무scale/scale08/scale090 대조, 본체 포함.
게이트: 후보 씨앗평균 대비 ΔSSIM +0.01, 엣지 유지 >=80%, 커버리지 >=0.85.
"""
import json, os, subprocess, sys, time
import numpy as np
from PIL import Image

G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)
import geo_depth_g_reverify as R
from geo_depth_common import DISP, REP, label

OUT = os.path.join(G_ROOT, "out_g_combo_alpha0_scale090")
IMG = os.path.join(OUT, "img")
os.makedirs(IMG, exist_ok=True)
# 체크포인트 로딩은 R.OUT(out_g_reverify) 기준 유지, 이미지만 새 폴더로
R.IMG = IMG


def seed_stats(agg):
    """씨앗0/1/2 평균·표준편차와 조합 증가분 분해."""
    keys = ("eval15", "clear9", "rain6", "disp50", "val29")
    out = {}
    for k in keys:
        arms = agg[k]["arms"]
        def vals(prefix, suffix=""):
            return [arms[f"{prefix}_s{s}{suffix}"]["ssim_gt"] for s in (0, 1, 2)]
        groups = {
            "cand": vals("cand"), "cand_scale08": vals("cand", "_scale08"),
            "cand_scale090": vals("cand", "_scale090"),
            "alpha0": vals("alpha0"), "alpha0_scale08": vals("alpha0", "_scale08"),
            "alpha0_scale090": vals("alpha0", "_scale090"),
        }
        out[k] = {g: {"per_seed": [round(v, 4) for v in vs],
                      "mean": round(float(np.mean(vs)), 4),
                      "std": round(float(np.std(vs)), 4)}
                  for g, vs in groups.items()}
        # 씨앗별 짝지은 증가분 (같은 씨앗끼리 비교)
        paired = {
            "combo_vs_cand": [a - c for a, c in zip(groups["alpha0_scale090"], groups["cand"])],
            "combo_vs_cand_scale090": [a - c for a, c in zip(groups["alpha0_scale090"], groups["cand_scale090"])],
            "combo_vs_alpha0": [a - c for a, c in zip(groups["alpha0_scale090"], groups["alpha0"])],
            "combo_vs_alpha0_scale08": [a - c for a, c in zip(groups["alpha0_scale090"], groups["alpha0_scale08"])],
            "combo_vs_cand_scale08": [a - c for a, c in zip(groups["alpha0_scale090"], groups["cand_scale08"])],
            "alpha0_vs_cand": [a - c for a, c in zip(groups["alpha0"], groups["cand"])],
            "scale090_on_cand": [a - c for a, c in zip(groups["cand_scale090"], groups["cand"])],
            "scale090_on_alpha0": [a - c for a, c in zip(groups["alpha0_scale090"], groups["alpha0"])],
        }
        out[k]["paired_delta"] = {
            g: {"per_seed": [round(v, 4) for v in vs],
                "mean": round(float(np.mean(vs)), 4),
                "std": round(float(np.std(vs)), 4)}
            for g, vs in paired.items()}
    return out


def main():
    data = R.setup1080()
    torch = R.init_dino(data)
    heads = {"body": R.load_head(torch, "body")}
    specs = {"body": {"head": "body", "n": 0}}
    for s in (0, 1, 2):
        heads[f"cand_s{s}"] = R.load_head(torch, f"fisheye1080_s{s}")
        heads[f"alpha0_s{s}"] = R.load_head(torch, f"loss_alpha0_s{s}")
        for prefix in ("cand", "alpha0"):
            hk = f"{prefix}_s{s}"
            specs[hk] = {"head": hk, "n": 4}
            specs[hk + "_scale08"] = {"head": hk, "n": 4, "scale": 0.8}
            specs[hk + "_scale090"] = {"head": hk, "n": 4, "scale": 0.9}
    frames = R.all_frames()
    print("frames", len(frames), "arms", len(specs), flush=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    rows = R.evaluate(frames, specs, heads, torch,
                      save_arms=("cand_s0", "alpha0_s0_scale090",
                                 "alpha0_s0", "cand_s0_scale090"))
    eval_sec = round(time.time() - t0, 1)
    agg = R.aggregate_all(rows, baseline="cand_s0")
    # 캐시 기준 전체 시간: 표시50에서 병합+헤드+렌더+마무리 (특징 캐시 사용,
    # 수집/DINO 특징 계산 제외) 를 조합 팔로 별도 측정
    timing = {}
    for arm in ("cand_s0", "alpha0_s0_scale090"):
        totals = []
        for run, idx in DISP[:20]:
            tt = time.perf_counter()
            R.render_arm(run, idx, specs[arm], heads, torch, {})
            totals.append((time.perf_counter() - tt) * 1000)
        timing[arm] = {"cached_total_ms_median": round(float(np.median(totals[2:])), 1),
                       "cached_total_ms_mean": round(float(np.mean(totals[2:])), 1),
                       "n": len(totals) - 2,
                       "note": "load cache+merge past4+head+render+finish; collect/DINO excluded"}
    summary = {
        "condition": "fisheye4 1920x1080+depth sensor, no semantic GT, ego Model3, GT rear 8m up 5m, sub1",
        "experiment": "G combo loss_alpha0 + scale090, checkpoints reused, no retrain",
        "checkpoints": {"cand": "fisheye1080_s{0,1,2}",
                        "alpha0": "loss_alpha0_s{0,1,2} (clear1301, 800 steps, edge_w8 alpha_w0)"},
        "eval_sec": eval_sec,
        "eval_peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "timing": timing,
        "agg": agg,
        "seed_stats": seed_stats(agg),
        "rows": rows,
    }
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    # 미디어: 사진 GT|후보|조합 (대표 프레임), 영상 GT|조합 (표시50)
    sheet_rows = []
    for pid in REP:
        run, idx = pid.rsplit("_frame_", 1)
        z = np.load(os.path.join(R.F.OUT, "cache1080", f"{run}_{int(idx):06d}.npz"))
        cells = []
        for im, t in ((z["gt"], "GT"), (None, "cand_s0"),
                      (None, "alpha0_s0_scale090")):
            if im is None:
                im = np.asarray(Image.open(os.path.join(
                    IMG, f"{pid}_{t}.png")).convert("RGB"))
            cells.append(label(np.asarray(Image.fromarray(im).resize(
                (512, 288), Image.LANCZOS)), f"{pid} {t}"))
        sheet_rows.append(np.hstack(cells))
    sheet = os.path.join(OUT, "contact_combo_alpha0_scale090.jpg")
    Image.fromarray(np.vstack(sheet_rows)).save(sheet, quality=88)
    frames_dir = os.path.join(OUT, "frames_combo")
    os.makedirs(frames_dir, exist_ok=True)
    for nn, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        z = np.load(os.path.join(R.F.OUT, "cache1080", f"{run}_{idx:06d}.npz"))
        gt = np.asarray(Image.fromarray(z["gt"]).resize((512, 288), Image.LANCZOS))
        im = np.asarray(Image.open(os.path.join(
            IMG, f"{pid}_alpha0_s0_scale090.png")).convert("RGB").resize(
            (512, 288), Image.LANCZOS))
        Image.fromarray(np.hstack([label(gt, f"GT {pid}"),
                                   label(im, f"alpha0+scale090 {pid}")])
                        ).save(os.path.join(frames_dir, f"{nn:03d}.png"))
    video = os.path.join(OUT, "gt_vs_combo_alpha0_scale090.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(frames_dir, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", video],
                   check=True, capture_output=True)
    print("media", sheet, video, flush=True)
    print(json.dumps(summary["seed_stats"], ensure_ascii=False), flush=True)
    print("DONE combo", flush=True)


if __name__ == "__main__":
    main()
