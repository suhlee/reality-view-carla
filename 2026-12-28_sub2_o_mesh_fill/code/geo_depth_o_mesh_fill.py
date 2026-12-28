#!/usr/bin/env python3
"""서브2 O안 메시 구멍 메우기 비교 (2026-12-28, Lee 지시).

조건: 깊이센서 모드. 어안 4대 RGB 1920x1080 + 깊이센서 960x540(깊이만,
의미 정답 없음), 자차 CARLA Model3 자산 합성(로컬 개인연구용),
정답 시점 뒤 8m·위 5m, 평가 768x432.
데이터: 서브2 hires 재수집본(f-fill-hires/b-depth-data-hires).
서브1 O안과 같은 프레임 번호·규격이나 파일 해시가 다른 재수집본이라
수치는 같은 절차의 재현으로 읽어야 한다(동일 데이터 아님).

메시 본체는 서브1 geo_depth_o_mesh.py 비 조건부(mesh_cond)를 그대로 쓴다:
비 감지기(채도 중앙값<=0.0440 & 밝기 중앙값>=0.3631)로 맑음이면
mind2+급변5% 제거, 비면 급변1%+mind5 로 전환.

구멍 메우기 팔(전부 관측 영역 바이트 동일 보존, 자차 합성은 마지막):
  harmonic    : 조화 채움(harmonic_fast) 기준선 = 서브1 O안 후처리 동일
  hybrid_g    : 구멍에만 G 본체 렌더(g_ctrl_s0, 없으면 head_hires) 합성
  col_extend  : 같은 열에서 가장 가까운 관측 색으로 수직 연장(결정론)
  ground_sky  : 구멍 픽셀 광선이 지면(z=0)과 만나면 추정 지면색,
                아니면 하늘 세로 그라데이션(결정론, 구멍 종류별)
  learned     : (별도 스크립트) 구멍 전용 소형 학습 채움, 캐시 재사용

게이트: 조화 기준선 대비 ΔSSIM>=+0.01, 윤곽 유지>=80%(기준선 대비),
최종 덮임>=0.85 + 사진 확인. 관측 덮임(메시 자체)도 함께 보고한다.
"""
import argparse, json, math, os, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.environ.get("O_ROOT", "/mnt/hdd/suhlee/o-mesh-fill-20261228")
os.environ["G_ROOT"] = ROOT
sys.path.insert(0, os.path.join(ROOT, "code"))
os.chdir(ROOT)
import geo_depth_o_mesh as O
from geo_depth_common import DISP, EVAL15, REP, finish_eval, label
from geo_ego_separated import composite_ego_opaque, ego_pixel_mask, \
    coverage_with_ego
from sdxl_lora_train import ssim_gray, edge_f1, image_metrics
from geo_inpaint import fill_holes
import cv2
EGO_DIL = cv2.dilate(ego_pixel_mask().astype(np.uint8),
                     np.ones((31, 31), np.uint8)).astype(bool)

OUT = os.path.join(ROOT, "out")
IMG = os.path.join(OUT, "img")
CACHE = os.path.join(OUT, "cache")
G_IMG = "/mnt/hdd/suhlee/l-plan-20261228/out_l_bound_hires/img"
HEAD_IMG = "/mnt/hdd/suhlee/f-fill-hires/out"
VAL29 = [("town10_sunset", 10), ("town10_sunset", 88), ("town10_sunset", 148),
         ("town10_sunset", 208), ("town10_sunset", 268), ("town12_clear", 55),
         ("town12_clear", 115), ("town12_clear", 175), ("town12_clear", 235),
         ("town12_clear", 295), ("town12_cloudy", 64), ("town12_cloudy", 124),
         ("town12_cloudy", 184), ("town10_clear", 70), ("town10_clear", 130),
         ("town12_sunset", 31), ("town12_sunset", 91), ("town12_sunset", 151),
         ("town12_sunset", 298), ("town10_rain_tr", 67), ("town10_rain_tr", 127),
         ("town10_cloudy", 19), ("town10_cloudy", 79), ("town10_cloudy", 139),
         ("town10_cloudy", 199), ("town12_rain_tr", 25), ("town12_rain_tr", 85),
         ("town12_rain_tr", 145), ("town12_rain_tr", 205)]
BANDS = O.BANDS
SUB1 = {"eval15": 0.6760, "clear9": 0.7012, "rain6": 0.6384,
        "disp50": 0.6363, "val29": 0.6920, "edge15": 0.4563, "cov15": 0.436}
G_REF = O.G_REF
EGO = ego_pixel_mask()


def load_g(pid):
    """G 본체 렌더. g_ctrl_s0 우선, 없으면 head_hires. 출처 반환."""
    p = os.path.join(G_IMG, f"{pid}_g_ctrl_s0.png")
    if os.path.exists(p):
        return np.asarray(Image.open(p).convert("RGB")), "g_ctrl_s0"
    p = os.path.join(HEAD_IMG, f"{pid}_head_hires.png")
    if os.path.exists(p):
        return np.asarray(Image.open(p).convert("RGB")), "head_hires"
    return None, None


def fill_col_extend(raw, hole):
    """열마다 가장 가까운 관측 픽셀 색으로 구멍을 수직 연장."""
    H, W = hole.shape
    out = raw.copy()
    rows = np.arange(H)[:, None]
    obs = ~hole
    # 위쪽 최근접 관측 행, 아래쪽 최근접 관측 행
    up = np.maximum.accumulate(np.where(obs, rows, -1), axis=0)
    dn = np.minimum.accumulate(np.where(obs, rows[::-1], H), axis=0)[::-1]
    use_up = (rows - up) <= (dn - rows)
    src = np.where(use_up, up, dn)
    valid = (src >= 0) & (src < H)
    cols = np.broadcast_to(np.arange(W)[None, :], (H, W))
    filled = raw[np.clip(src, 0, H - 1), cols]
    out[hole & valid] = filled[hole & valid]
    if (hole & ~valid).any():  # 열 전체가 구멍이면 전체 관측 중앙값
        out[hole & ~valid] = np.median(raw[obs], axis=0).astype(np.uint8)
    return out


def fill_ground_sky(raw, hole):
    """광선-지면 교차로 구멍 종류를 나눠 결정론 채움."""
    H, W = hole.shape
    p = math.radians(-25.0)
    fwd = np.array([math.cos(p), 0.0, math.sin(p)])
    rvec = np.array([0.0, 1.0, 0.0])
    uax = np.cross(fwd, rvec)
    xs = (np.arange(W) - 384.0) / 384.0
    ys = (216.0 - np.arange(H)) / 384.0
    dirs = (fwd[None, None, :] + xs[None, :, None] * rvec[None, None, :]
            + ys[:, None, None] * uax[None, None, :])
    dz = dirs[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dz < -1e-6, -5.0 / dz, np.inf)
    gx = -8.0 + t * dirs[..., 0]
    gy = t * dirs[..., 1]
    ground = hole & np.isfinite(t) & (t < 90.0) & (gx > -16.0) \
        & (gx < 75.0) & (np.abs(gy) < 38.0)
    sky = hole & ~ground
    out = raw.copy()
    obs = ~hole
    near = obs.copy(); near[:330] = False
    gcol = (np.median(raw[near], axis=0) if near.sum() > 100
            else np.median(raw[obs], axis=0))
    # 먼 지면일수록 하늘색 쪽으로 옅게(대기 원근 흉내, 결정론)
    top = obs.copy(); top[60:] = False
    mid = obs.copy(); mid[:110] = False; mid[170:] = False
    sky_top = (np.median(raw[top], axis=0) if top.sum() > 100
               else np.median(raw[obs], axis=0))
    sky_hor = (np.median(raw[mid], axis=0) if mid.sum() > 100 else sky_top)
    if ground.any():
        fade = np.clip((t[ground] - 15.0) / 60.0, 0, 0.55)[:, None]
        out[ground] = (gcol[None, :] * (1 - fade)
                       + sky_hor[None, :] * fade).astype(np.uint8)
    if sky.any():
        yy = np.arange(H)[:, None]
        a = np.clip(yy / 170.0, 0, 1)[..., None]
        grad = (sky_top[None, None, :] * (1 - a)
                + sky_hor[None, None, :] * a).astype(np.uint8)
        out[sky] = np.broadcast_to(grad, (H, W, 3))[sky]
    return out, float(ground.sum() / max(hole.sum(), 1))


def metrics(final, gt, hole):
    m = image_metrics(final, gt, gt)
    m.pop("ssim_bev", None)
    if hole.any():
        d = final[hole].astype(np.float64) - gt[hole].astype(np.float64)
        mse = float((d ** 2).mean())
        m["hole_psnr"] = round(10 * math.log10(255.0 ** 2 / max(mse, 1e-9)), 3)
    else:
        m["hole_psnr"] = None
    return m


def evaluate(frames, arms, renderer, save_cache=True):
    rows = []
    rep_ids = set(REP)
    for run, idx in frames:
        pid = f"{run}_frame_{idx:06d}"
        gt = O.load_gt(run, idx)
        rain = O.rain_detect(run, idx)
        spec = O.ARMS[O.ARMS["mesh_cond"]["cond"][1 if rain else 0]]
        t0 = time.perf_counter()
        verts, tris, cols = O.build_mesh(
            run, idx, spec["stride"], spec["cut"], spec["accum"],
            spec.get("min_depth", 0.3), spec.get("max_edge"))
        raw, hole = renderer.render(verts, tris, cols)
        mesh_ms = round((time.perf_counter() - t0) * 1000, 1)
        if save_cache:
            os.makedirs(CACHE, exist_ok=True)
            Image.fromarray(raw).save(os.path.join(CACHE, f"{pid}_raw.png"))
            Image.fromarray((hole * 255).astype(np.uint8)).save(
                os.path.join(CACHE, f"{pid}_hole.png"))
        gimg, gsrc = load_g(pid)
        res, ms, bands, extra = {}, {}, {}, {}
        for arm in arms:
            t0 = time.perf_counter()
            if arm == "harmonic":
                img = fill_holes(raw, hole, "harmonic_fast") if hole.any() else raw
                assert (img[~hole] == raw[~hole]).all(), "harmonic changed observed"
                final = composite_ego_opaque(img)
                m = metrics(final, gt, hole)
            elif arm == "hybrid_g":
                assert gimg is not None, f"no G render for {pid}"
                img = raw.copy(); img[hole] = gimg[hole]
                assert (img[~hole] == raw[~hole]).all()
                final = composite_ego_opaque(img)
                m = metrics(final, gt, hole)
                extra["g_source"] = gsrc
            elif arm == "col_extend":
                img = fill_col_extend(raw, hole)
                assert (img[~hole] == raw[~hole]).all()
                final = composite_ego_opaque(img)
                m = metrics(final, gt, hole)
            elif arm == "ground_sky":
                img, gfrac = fill_ground_sky(raw, hole)
                assert (img[~hole] == raw[~hole]).all()
                final = composite_ego_opaque(img)
                m = metrics(final, gt, hole)
                extra["ground_frac_of_hole"] = round(gfrac, 4)
            else:
                raise ValueError(arm)
            # 관측 영역 보존 검증(자차 영역 제외)
            keep = ~hole & ~EGO_DIL
            assert (final[keep] == raw[keep]).all(), f"{arm} {pid} observed changed"
            ms[arm] = round((time.perf_counter() - t0) * 1000, 1)
            res[arm] = m
            bands[arm] = {b: {"ssim": float(ssim_gray(
                final[y0:y1].mean(-1), gt[y0:y1].mean(-1))),
                "edge_f1": float(edge_f1(final[y0:y1], gt[y0:y1]))}
                for b, (y0, y1) in BANDS.items()}
            if pid in rep_ids or run == "town10_disp":
                os.makedirs(IMG, exist_ok=True)
                Image.fromarray(final).save(os.path.join(IMG, f"{pid}_{arm}.png"))
                Image.fromarray(gt).save(os.path.join(IMG, f"{pid}_gt.png"))
        rows.append({"id": pid, "run": run, "index": idx, "rain": rain,
                     "arms": res, "ms_fill": ms, "mesh_ms": mesh_ms,
                     "tris": int(len(tris)),
                     "cov_obs": round(coverage_with_ego(float((~hole).mean())), 4),
                     "hole_frac": round(float(hole.mean()), 4),
                     "bands": bands, "extra": extra})
        print(pid, "rain" if rain else "clear",
              {a: round(res[a]["ssim_gt"], 4) for a in arms},
              "cov_obs", rows[-1]["cov_obs"], flush=True)
    return rows


def aggregate_all(rows):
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
        if not sub:
            continue
        arms = {}
        for a in sub[0]["arms"]:
            arms[a] = {k: round(float(np.mean([r["arms"][a][k] for r in sub])), 4)
                       for k in ("ssim_gt", "psnr_gt", "edge_f1_gt",
                                 "hist_corr_gt", "hole_psnr")}
            arms[a]["cov_obs"] = round(float(np.mean([r["cov_obs"] for r in sub])), 4)
            arms[a]["cov_final"] = round(coverage_with_ego(1.0), 4)
            arms[a]["hole_frac"] = round(float(np.mean([r["hole_frac"] for r in sub])), 4)
            arms[a]["ms_fill_median"] = round(float(np.median(
                [r["ms_fill"][a] for r in sub])), 1)
            arms[a]["bands"] = {b: {
                "ssim": round(float(np.mean([r["bands"][a][b]["ssim"] for r in sub])), 4),
                "edge_f1": round(float(np.mean([r["bands"][a][b]["edge_f1"] for r in sub])), 4)}
                for b in BANDS}
        base = arms.get("harmonic")
        if base:
            for a in arms:
                arms[a]["delta_vs_harmonic"] = round(arms[a]["ssim_gt"] - base["ssim_gt"], 4)
                arms[a]["edge_ret_vs_harmonic"] = round(
                    arms[a]["edge_f1_gt"] / max(base["edge_f1_gt"], 1e-9), 4)
                arms[a]["gate_vs_harmonic"] = bool(
                    arms[a]["delta_vs_harmonic"] >= 0.01
                    and arms[a]["edge_ret_vs_harmonic"] >= 0.80
                    and arms[a]["cov_final"] >= 0.85)
            if key in SUB1:
                base["delta_vs_sub1_mesh_cond"] = round(base["ssim_gt"] - SUB1[key], 4)
        out[key] = {"n": len(sub), "arms": arms}
    return out


def make_contact(arm_best):
    rows = []
    for pid in REP:
        cells = []
        for suffix, tag in (("gt", "GT"), ("harmonic", "harmonic"),
                            (arm_best, arm_best)):
            im = np.asarray(Image.open(os.path.join(IMG, f"{pid}_{suffix}.png"))
                            .convert("RGB").resize((512, 288), Image.LANCZOS))
            cells.append(label(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    sheet = os.path.join(OUT, f"contact_gt_harmonic_{arm_best}.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    return sheet


def make_video(arm):
    fdir = os.path.join(OUT, f"frames_{arm}")
    os.makedirs(fdir, exist_ok=True)
    for n, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = np.asarray(Image.open(os.path.join(IMG, f"{pid}_gt.png"))
                        .convert("RGB").resize((512, 288), Image.LANCZOS))
        im = np.asarray(Image.open(os.path.join(IMG, f"{pid}_{arm}.png"))
                        .convert("RGB").resize((512, 288), Image.LANCZOS))
        Image.fromarray(np.hstack([label(gt, f"GT {pid}"),
                                   label(im, f"{arm} {pid}")])
                        ).save(os.path.join(fdir, f"{n:03d}.png"))
    video = os.path.join(OUT, f"gt_vs_{arm}.mp4")
    subprocess.run([os.environ.get("FFMPEG", "/usr/bin/ffmpeg"), "-y",
                    "-framerate", "10", "-i", os.path.join(fdir, "%03d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", video],
                   check=True, capture_output=True)
    return video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("smoke", "full"), required=True)
    ap.add_argument("--arms", default="harmonic,hybrid_g,col_extend,ground_sky")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    arms = args.arms.split(",")
    frames = EVAL15[:2] if args.stage == "smoke" else EVAL15 + DISP + VAL29
    renderer = O.Renderer()
    t0 = time.time()
    rows = evaluate(frames, arms, renderer)
    agg = aggregate_all(rows)
    summary = {
        "condition": "fisheye4 RGB1920x1080+depth960x540 sensor, no semantic GT, "
                     "ego Model3, GT rear8m up5m, sub2 hires recollected data "
                     "(same frame ids/spec as sub1 O, different file hashes)",
        "experiment": "O mesh (mesh_cond) hole-fill comparison on sub2",
        "stage": args.stage, "arms": arms,
        "sub1_mesh_cond_ref": SUB1, "g_ref_sub1": G_REF,
        "eval_sec": round(time.time() - t0, 1), "agg": agg, "rows": rows}
    path = os.path.join(OUT, f"summary_{args.stage}.json")
    with open(path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: {a: (v["arms"][a]["ssim_gt"],
                              v["arms"][a].get("delta_vs_harmonic"),
                              v["arms"][a]["edge_f1_gt"],
                              v["arms"][a]["cov_obs"],
                              v["arms"][a]["bands"]["far_top"]["ssim"])
                          for a in arms} for k, v in agg.items()},
                     ensure_ascii=False), flush=True)
    if args.stage == "full":
        best = max((a for a in arms if a != "harmonic"),
                   key=lambda a: agg["eval15"]["arms"][a]["ssim_gt"])
        print("best_fill", best, flush=True)
        print("media", make_contact(best), make_video(best),
              make_video("harmonic"), flush=True)
    print("DONE", args.stage, path, flush=True)


if __name__ == "__main__":
    main()
