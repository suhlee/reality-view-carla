#!/usr/bin/env python3
"""서브2 노출 정규화 부품 측정 (2026-12-28, Lee 승인: O2안 끝나면 노출
정규화부터). TSDF는 미승인이라 실행하지 않는다(로그 #107 기록 유지).

부품 단독 측정: O안 기준선(픽셀 trilinear 대표15 0.6746, 표시50
0.6632, 검증29 0.7080, 윤곽 0.5233) 대비 노출 정규화만 바꾼 단일 변수.
O2안(SDXL 수리) 결과와 섞지 않는다.

근거: 신경 텍스처 감사에서 hardrain·sunset 런은 어안 사진이 어둡고
정답 화면이 밝은 노출 차이 런이었다(MAE 42~70). 평가 94장 실측:
관측 영역 평균 밝기 tri 전체 89.2 / 석양 73.2 / 표시50 80.1 /
맑음 112.9 / 비 109.4, 정답 관측 평균은 전 구간 약 97~105로 일정.

팔 (관측 tri 색에만 적용, 구멍 채움·포아송·자차 합성 동일):
  base            : 픽셀 trilinear 기준선 재구축
  oracle_affine   : 채널별 게인+오프셋을 정답 관측 픽셀로 최소제곱
                    맞춤. 오라클(정답을 보고 맞추는 상한 진단, 채택
                    근거 아님)
  oracle_gain     : 채널별 게인=정답 관측 평균/입력 관측 평균. 오라클
  fixed_gain100   : 입력만으로 추정. 단일 게인=100/입력 관측 평균,
                    0.8~1.6 제한. 목표 100은 정답 평균이 구간 무관
                    약 100이라는 실측에서 온 고정값(실차에서는 캘리
                    브레이션 값에 해당)
  grayworld100    : 입력만으로 추정. 채널 평균을 서로 같게 맞추는
                    화이트밸런스 + 전체 평균 100, 게인 0.8~1.6 제한
  gmatch_affine   : 입력만으로 추정. 관측 색 평균/표준편차를 G 렌더
                    전체 평균/표준편차에 채널별 맞춤(채움과의 경계
                    일치 목적)

조건: 깊이센서 모드, 어안4 RGB 1920x1080 + 깊이센서 960x540(깊이만,
의미 정답 없음), Model3 자차, 정답 뒤8m·위5m, 평가 768x432,
대표15/맑음9/비6/석양9(검증29 부분집합)/표시50/검증29 총 94장.
입력 캐시는 O2안 prep 재사용(tri/hole/lod/gt/g). CPU만 사용.
게이트: 대표15 ΔSSIM>=+0.01, 엣지 유지>=80%, 덮임>=0.85. 오라클 팔은
게이트 판정에서 제외하고 상한으로만 읽는다.
"""
import json, os, subprocess, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
from PIL import Image, ImageDraw

ROOT = "/mnt/hdd/suhlee/o-exposure-norm-20261228"
SRC = "/mnt/hdd/suhlee/o-sdxl-repair-20261228/cache"
OUT = os.path.join(ROOT, "out")
IMG = os.path.join(OUT, "img")
for p in ("/mnt/hdd/suhlee/o-mesh-fill-20261228/code",
          "/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",
          "/mnt/hdd/suhlee/o-hole-reduce-20261228/code",
          os.path.expanduser("~/carla-work")):
    sys.path.insert(0, p)

BASE = "base"
ARMS = [BASE, "oracle_affine", "oracle_gain", "fixed_gain100",
        "grayworld100", "gmatch_affine"]
INPUT_ONLY = ["fixed_gain100", "grayworld100", "gmatch_affine"]


def jobs_all():
    from geo_depth_o_boundary_color import EVAL15, DISP, VAL29
    seen, jobs = set(), []
    for run, idx in EVAL15 + DISP + VAL29:
        if (run, idx) not in seen:
            seen.add((run, idx)); jobs.append((run, idx))
    return jobs


def apply_gain_offset(tri, hole, gain, offset):
    out = tri.astype(np.float32) * np.asarray(gain, np.float32) \
        + np.asarray(offset, np.float32)
    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    out[hole] = tri[hole]
    return out


def normalize(arm, tri, hole, gt, g):
    obs = ~hole
    x = tri[obs].astype(np.float64)
    if arm == BASE:
        return tri, {}
    if arm == "oracle_affine":
        y = gt[obs].astype(np.float64)
        gain, offset = [], []
        for c in range(3):
            A = np.vstack([x[:, c], np.ones(len(x))]).T
            sol, *_ = np.linalg.lstsq(A, y[:, c], rcond=None)
            gain.append(float(np.clip(sol[0], 0.5, 2.0)))
            offset.append(float(np.clip(sol[1], -60, 60)))
        return apply_gain_offset(tri, hole, gain, offset), \
            {"gain": gain, "offset": offset}
    if arm == "oracle_gain":
        gain = (gt[obs].astype(np.float64).mean(0)
                / np.maximum(x.mean(0), 1e-6)).tolist()
        gain = [float(np.clip(v, 0.5, 2.0)) for v in gain]
        return apply_gain_offset(tri, hole, gain, [0, 0, 0]), \
            {"gain": gain}
    if arm == "fixed_gain100":
        gain = float(np.clip(100.0 / max(x.mean(), 1e-6), 0.8, 1.6))
        return apply_gain_offset(tri, hole, [gain] * 3, [0, 0, 0]), \
            {"gain": [gain] * 3}
    if arm == "grayworld100":
        m = x.mean(0)
        gain = (100.0 / np.maximum(m, 1e-6))
        gain = [float(np.clip(v, 0.8, 1.6)) for v in gain]
        return apply_gain_offset(tri, hole, gain, [0, 0, 0]), \
            {"gain": gain}
    if arm == "gmatch_affine":
        gm = g.reshape(-1, 3).astype(np.float64).mean(0)
        gs = g.reshape(-1, 3).astype(np.float64).std(0)
        xm, xs = x.mean(0), np.maximum(x.std(0), 1e-6)
        gain = [float(np.clip(v, 0.7, 1.5)) for v in gs / xs]
        offset = [float(gm[c] - gain[c] * xm[c]) for c in range(3)]
        return apply_gain_offset(tri, hole, gain, offset), \
            {"gain": gain, "offset": offset}
    raise ValueError(arm)


def eval_one(job):
    run, idx = job
    pid = f"{run}_frame_{idx:06d}"
    from geo_depth_o_boundary_color import (apply_ego, metrics,
                                            boundary_gap, BANDS, REP)
    from geo_depth_o_hole_reduce import hybrid_poisson
    from sdxl_lora_train import ssim_gray, edge_f1
    d = np.load(os.path.join(SRC, f"{pid}.npz"))
    tri, hole, gt, g = d["tri"], d["hole"], d["gt"], d["g"]
    res, bands, gaps, params, obs_mae = {}, {}, {}, {}, {}
    for arm in ARMS:
        raw, prm = normalize(arm, tri, hole, gt, g)
        params[arm] = prm
        obs_mae[arm] = round(float(np.abs(
            raw[~hole].astype(np.float64)
            - gt[~hole].astype(np.float64)).mean()), 3)
        final = apply_ego(hybrid_poisson(raw, hole, g))
        res[arm] = metrics(final, gt, hole)
        gaps[arm] = round(boundary_gap(final, raw, hole), 3) \
            if hole.any() else 0.0
        bands[arm] = {b: {"ssim": float(ssim_gray(
            final[y0:y1].mean(-1), gt[y0:y1].mean(-1))),
            "edge_f1": float(edge_f1(final[y0:y1], gt[y0:y1]))}
            for b, (y0, y1) in BANDS.items()}
        if pid in REP or run == "town10_disp":
            os.makedirs(IMG, exist_ok=True)
            Image.fromarray(final).save(
                os.path.join(IMG, f"{pid}_{arm}.png"))
            Image.fromarray(gt).save(os.path.join(IMG, f"{pid}_gt.png"))
    row = {"id": pid, "run": run, "index": idx, "arms": res,
           "bands": bands, "boundary_gap": gaps, "params": params,
           "obs_mae": obs_mae,
           "hole_frac": round(float(hole.mean()), 4),
           "tri_obs_mean": round(float(tri[~hole].mean()), 2),
           "gt_obs_mean": round(float(gt[~hole].mean()), 2)}
    print(pid, {a: res[a]["ssim_gt"] for a in ARMS}, flush=True)
    return row


def aggregate(rows):
    from geo_depth_o_boundary_color import EVAL15, VAL29
    subsets = {
        "eval15": lambda r: (r["run"], r["index"]) in set(EVAL15),
        "clear9": lambda r: (r["run"], r["index"]) in set(EVAL15)
                            and r["run"] != "town10_rain",
        "rain6": lambda r: r["run"] == "town10_rain"
                           and (r["run"], r["index"]) in set(EVAL15),
        "sunset9": lambda r: "sunset" in r["run"],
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
            a["obs_mae"] = round(float(np.mean(
                [r["obs_mae"][arm] for r in sub])), 3)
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
        rows.append(np.hstack([label(gt, "GT"), label(base, "base"),
                               label(cand, best)]))
    sheet = os.path.join(OUT, f"exposure_contact_gt_base_{best}.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    fdir = os.path.join(OUT, f"exposure_frames_{best}")
    os.makedirs(fdir, exist_ok=True)
    for n, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = np.asarray(Image.open(os.path.join(IMG, f"{pid}_gt.png")))
        im = np.asarray(Image.open(os.path.join(IMG, f"{pid}_{best}.png")))
        pair = np.hstack([label(gt, "GT"), label(im, best)])
        pair = np.asarray(Image.fromarray(pair).resize(
            (1024, 288), Image.LANCZOS))
        Image.fromarray(pair).save(os.path.join(fdir, f"{n:03d}.png"))
    video = os.path.join(OUT, f"exposure_gt_vs_{best}.mp4")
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
    return {"contact": sheet, "video": video,
            "ffprobe": json.loads(probe),
            "decode_ok": dec.returncode == 0}


def main():
    os.makedirs(OUT, exist_ok=True)
    from multiprocessing import Pool
    with Pool(12) as pool:
        rows = list(pool.imap(eval_one, jobs_all()))
    agg = aggregate(rows)
    best_input = max(INPUT_ONLY,
                     key=lambda a: agg["eval15"]["arms"][a]["ssim_gt"])
    media = make_media(best_input)
    summary = {
        "condition": ("depth-sensor mode, fisheye4 RGB1920x1080 + depth "
                      "960x540 depth-only no semantic GT, Model3 ego, "
                      "GT rear8m up5m, eval 768x432, sub2 recollected, "
                      "eval15/clear9/rain6/sunset9/disp50/val29, 94 frames"),
        "experiment": ("exposure normalization component on O pixel-"
                       "trilinear observed color only; oracle arms are "
                       "upper-bound diagnostics, not adoption evidence"),
        "best_input_only_by_eval15": best_input,
        "agg": agg, "media": media, "rows": rows}
    json.dump(summary, open(os.path.join(OUT, "summary_full.json"), "w"),
              ensure_ascii=False, indent=1)
    print("DONE best_input", best_input, flush=True)
    for k, v in agg.items():
        print(k, {a: (v["arms"][a]["ssim_gt"],
                      v["arms"][a]["delta_vs_base"],
                      v["arms"][a]["edge_f1_gt"],
                      v["arms"][a]["boundary_gap"]) for a in ARMS},
              flush=True)


if __name__ == "__main__":
    main()
