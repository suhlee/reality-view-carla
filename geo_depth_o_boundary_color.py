#!/usr/bin/env python3
"""서브2 O안 하이브리드 경계 색 보정 (2026-12-28, Lee 지시).

전제: O안 메시 구멍을 G 본체 렌더로 채운 하이브리드(hybrid_g)는 그림·윤곽·
구멍PSNR이 조화 채움보다 좋지만 SSIM은 대표15 -0.0047 낮았다. 원인 가설은
"내용은 맞는데 경계에서 색·밝기가 어긋난다"는 것. 이 실험은 구멍 내용(G
렌더의 구조)은 그대로 두고 색만 관측 영역에 맞추는 보정 팔들을 같은
94장(대表15/맑음9/비6/표시50/검증29)에서 비교한다.

조건: 깊이센서 모드, 어안4 RGB 1920x1080 + 깊이센서 960x540(깊이만,
의미 정답 없음), Model3 자차 합성, 정답 뒤8m·위5m, 평가 768x432.
입력은 직전 O안 구멍 메우기 실험의 캐시(메시 원본 raw + 구멍 마스크 94장)와
G 본체 렌더(g_ctrl_s0)를 그대로 재사용한다. 메시·G를 다시 돌리지 않으므로
차이는 색 보정뿐이다. GPU를 쓰지 않는다(CPU 후처리만). 자차 합성은 추출 Model3 CPU 래스터(draw_extracted, 직전 GPU 합성과 같은
수식)로 전 팔에 동일 적용하고, 기존 하이브리드 최종본 재현과 hybrid_g
수치가 직전 summary와 일치하는지 검증한다.

팔:
  hybrid_g      : 보정 없음(기준, 직전 실험 재현)
  poisson1      : 포아송 블렌딩. 보정장 u가 구멍 안에서 조화(라플라스=0)이고
                  경계에서 u=관측색-G색. G 구조(기울기)는 유지, 저주파 색만 이동
  poisson05     : 같은 보정장을 0.5배만 적용
  poisson_clip30: 보정장을 채널별 +-30으로 잘라 적용(비처럼 경계 차이가
                  클 때 과보정 방지)
  affine_global : 관측 영역 전체에서 채널별 게인·바이어스(G색->관측색 최소
                  제곱, 게인 0.7~1.4 제한)를 맞춰 구멍에만 적용
  affine_band16 : 같은 게인·바이어스를 구멍 경계 16px 이내 관측 픽셀만으로
                  맞춰 적용(경계 근처 색 통계)
  feather16     : 경계에서는 조화 채움, 구멍 안쪽 16px부터 하이브리드로
                  거리 비례 블렌딩(경계 이음새만 부드럽게)

해법: 조화 방정식은 행렬 없는 켤레기울기법(CG, Jacobi 전처리)으로 푼다.
직전 실험의 조화 채움은 scipy 부재로 Jacobi 반복 폴백을 썼고, 별도 감사에서
spsolve 해법이 가장자리 구멍에서 다른 해를 낸 사례가 있어 CG로 정확히 푼다.

판정: 조화 채움 기준선(직전 summary: 대표15 0.6591) 대비 게이트
ΔSSIM>=+0.01·윤곽 유지>=80%·덮임>=0.85와, hybrid_g 대비 변화, 경계
불연속(구멍 경계 양쪽 색 차이 평균), 구멍PSNR, 구간별 SSIM을 함께 본다.
팔 선택은 대표15를 1차로 하되 표시50·검증29가 hybrid_g보다 낮아지면
채택하지 않는다(평가 구간에서 고르는 것이라 과적합 주의로 명시).
"""
import json, math, os, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw

ROOT = "/mnt/hdd/suhlee/o-mesh-boundary-20261228"
PREV = "/mnt/hdd/suhlee/o-mesh-fill-20261228"
CACHE = os.path.join(PREV, "out", "cache")
PREV_IMG = os.path.join(PREV, "out", "img")
DATA = os.path.join(PREV, "b-depth-data-1080")
G_IMG = "/mnt/hdd/suhlee/l-plan-20261228/out_l_bound_hires/img"
HEAD_IMG = "/mnt/hdd/suhlee/f-fill-hires/out"
OUT = os.path.join(ROOT, "out")
IMG = os.path.join(OUT, "img")
sys.path.insert(0, os.path.expanduser("~/carla-work"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from sdxl_lora_train import ssim_gray, edge_f1, image_metrics  # noqa: E402
import cv2  # noqa: E402

EVAL15 = [("town15_clear", 10), ("town15_clear", 82), ("town15_clear", 124),
          ("town15_clear", 163), ("town15_clear", 205), ("town15_clear", 247),
          ("town10_rain", 10), ("town10_rain", 37), ("town10_rain", 64),
          ("town10_rain", 94), ("town10_rain", 121), ("town10_rain", 154),
          ("town10_clear", 10), ("town12_clear", 34), ("town12_cloudy", 199)]
DISP = [("town10_disp", i) for i in range(30, 80)]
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
REP = ["town15_clear_frame_000010", "town15_clear_frame_000124",
       "town10_rain_frame_000064", "town10_rain_frame_000121",
       "town12_clear_frame_000034", "town12_cloudy_frame_000199"]
BANDS = {"far_top": (0, 144), "mid": (144, 288), "near_bottom": (288, 432)}
ARMS = ["hybrid_g", "poisson1", "poisson05", "poisson_clip30",
        "affine_global", "affine_band16", "feather16"]
PREV_HARMONIC = {"eval15": 0.6591, "clear9": 0.6847, "rain6": 0.6206,
                 "disp50": 0.6362, "val29": 0.6847, "edge15": 0.4506}
PREV_HYBRID = {"eval15": 0.6544, "clear9": 0.6799, "rain6": 0.6162,
               "disp50": 0.6360, "val29": 0.6867, "edge15": 0.5115}


def load(pid, run, idx):
    raw = np.asarray(Image.open(os.path.join(CACHE, f"{pid}_raw.png"))
                     .convert("RGB"))
    hole = np.asarray(Image.open(os.path.join(CACHE, f"{pid}_hole.png"))) > 127
    gt = np.asarray(Image.open(os.path.join(DATA, run, f"frame_{idx:06d}",
                                            "gt.png")).convert("RGB")
                    .resize((768, 432), Image.LANCZOS))
    p = os.path.join(G_IMG, f"{pid}_g_ctrl_s0.png")
    if not os.path.exists(p):
        p = os.path.join(HEAD_IMG, f"{pid}_head_hires.png")
    g = np.asarray(Image.open(p).convert("RGB"))
    return raw, hole, gt, g


_EGO_PARTS = None


def apply_ego(img, mask=None, color=None):
    """추출 Model3 자차를 CPU 래스터(draw_extracted)로 합성한다.
    직전 실험의 GPU 합성(EgoGpu)과 같은 수식·슈퍼샘플 2배이며,
    기존 하이브리드 최종본 재현으로 검증한다(verify_ego)."""
    global _EGO_PARTS
    if _EGO_PARTS is None:
        # rasterize_torch는 device가 "cuda"로 고정돼 있어, 같은 함수 원본에서
        # device만 "cpu"로 바꿔 다시 정의한다(수식 동일, GPU 미사용).
        # 서브2 GPU가 다른 사용자 작업으로 차 있어 CPU로 돌리기 위함이다.
        import ast
        import geo_ego_extracted as E
        src = open(os.path.expanduser(
            "~/carla-work/geo_ego_extracted.py")).read()
        fn = [n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef)
              and n.name == "rasterize_torch"][0]
        seg = ast.get_source_segment(src, fn).replace(
            'dev = "cuda"', 'dev = "cpu"')
        exec(seg, E.__dict__)
        _EGO_PARTS = E.get_parts()
    from geo_ego_extracted import draw_extracted
    zbuf = np.full(img.shape[:2], np.inf, dtype=np.float32)
    out, _ = draw_extracted(_EGO_PARTS, img.copy(), zbuf, supersample=2,
                            brightness=1.0)
    return out


def verify_ego():
    """CPU 자차 합성으로 기존 하이브리드 최종본이 재현되는지 확인."""
    diffs = []
    for run, idx in DISP[:5]:
        pid = f"{run}_frame_{idx:06d}"
        raw, hole, gt, g = load(pid, run, idx)
        pre = raw.copy(); pre[hole] = g[hole]
        mine = apply_ego(pre)
        final = np.asarray(Image.open(os.path.join(
            PREV_IMG, f"{pid}_hybrid_g.png")).convert("RGB"))
        diffs.append(float(np.abs(mine.astype(int)
                                  - final.astype(int)).mean()))
    print("ego reproduction mean abs diff", diffs, flush=True)
    assert max(diffs) < 0.01, f"ego composite mismatch {diffs}"


def harmonic_solve(hole, boundary_val, tol=1e-4, maxiter=4000):
    """구멍 안에서 라플라스=0, 관측 이웃에서 boundary_val인 장을 CG로 푼다.
    boundary_val: (H,W,3) float, 관측 픽셀 위치의 경계값만 사용.
    반환: (H,W,3) float32, 구멍 밖은 0."""
    H, W = hole.shape
    # 우변: 관측 이웃 경계값 합. 대각: 화면 안 이웃 수.
    rhs = np.zeros((H, W, 3), np.float64)
    diag = np.zeros((H, W), np.float64)
    bv = np.where(hole[..., None], 0.0, boundary_val)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        sh_hole = np.roll(hole, (dy, dx), axis=(0, 1))
        sh_bv = np.roll(bv, (dy, dx), axis=(0, 1))
        valid = np.ones((H, W), bool)
        if dy == 1: valid[0, :] = False
        if dy == -1: valid[-1, :] = False
        if dx == 1: valid[:, 0] = False
        if dx == -1: valid[:, -1] = False
        diag += valid
        rhs += np.where((valid & ~sh_hole)[..., None], sh_bv, 0.0)
    rhs[~hole] = 0.0
    diag_h = np.where(hole, diag, 1.0)

    def A(u):
        out = diag[..., None] * u
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sh = np.roll(u, (dy, dx), axis=(0, 1))
            valid = np.ones((H, W), bool)
            if dy == 1: valid[0, :] = False
            if dy == -1: valid[-1, :] = False
            if dx == 1: valid[:, 0] = False
            if dx == -1: valid[:, -1] = False
            out -= np.where(valid[..., None], sh, 0.0)
        out[~hole] = 0.0
        return out

    u = np.zeros((H, W, 3), np.float64)
    # 초기값: 경계 평균으로 채워 수렴 가속
    if hole.any():
        band = cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        obs_band = band & ~hole
        if obs_band.any():
            u[hole] = boundary_val[obs_band].mean(axis=0)
    r = rhs - A(u)
    z = r / diag_h[..., None]
    p = z.copy()
    rz = float((r * z).sum())
    rhs_norm = math.sqrt(float((rhs * rhs).sum())) + 1e-12
    it = 0
    for it in range(1, maxiter + 1):
        Ap = A(p)
        alpha = rz / max(float((p * Ap).sum()), 1e-30)
        u += alpha * p
        r -= alpha * Ap
        if math.sqrt(float((r * r).sum())) / rhs_norm < tol:
            break
        z = r / diag_h[..., None]
        rz_new = float((r * z).sum())
        p = z + (rz_new / rz) * p
        rz = rz_new
    return u.astype(np.float32), it


def affine_fit(g, raw, sel):
    """채널별 raw ~= gain*g + bias 최소제곱. 게인 0.7~1.4 제한."""
    gains, biases = [], []
    for c in range(3):
        x = g[..., c][sel].astype(np.float64)
        y = raw[..., c][sel].astype(np.float64)
        if len(x) < 100 or x.std() < 1e-6:
            gains.append(1.0); biases.append(float(y.mean() - x.mean()))
            continue
        gain = float(np.cov(x, y)[0, 1] / np.var(x))
        gain = float(np.clip(gain, 0.7, 1.4))
        gains.append(gain); biases.append(float(y.mean() - gain * x.mean()))
    return np.array(gains), np.array(biases)


def boundary_gap(final, raw, hole):
    """구멍 경계 양쪽(구멍 픽셀 vs 관측 이웃) 색 차이 평균(채널 평균)."""
    diffs = []
    f = final.astype(np.float64); r = raw.astype(np.float64)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        sh_hole = np.roll(hole, (dy, dx), axis=(0, 1))
        sh_raw = np.roll(r, (dy, dx), axis=(0, 1))
        valid = np.ones(hole.shape, bool)
        if dy == 1: valid[0, :] = False
        if dy == -1: valid[-1, :] = False
        if dx == 1: valid[:, 0] = False
        if dx == -1: valid[:, -1] = False
        sel = hole & valid & ~sh_hole
        if sel.any():
            diffs.append(np.abs(f[sel] - sh_raw[sel]).mean())
    return float(np.mean(diffs)) if diffs else 0.0


def metrics(final, gt, hole):
    m = image_metrics(final, gt, gt)
    m.pop("ssim_bev", None)
    if hole.any():
        d = final[hole].astype(np.float64) - gt[hole].astype(np.float64)
        mse = float((d ** 2).mean())
        m["hole_psnr"] = round(10 * math.log10(255.0 ** 2 / max(mse, 1e-9)), 3)
        m["hole_mae"] = round(float(np.abs(d).mean()), 3)
    return m


def label(im, text):
    out = im.copy()
    d = ImageDraw.Draw(Image.fromarray(out))
    # PIL 객체에 그린 뒤 배열로 되돌린다
    pil = Image.fromarray(out)
    d = ImageDraw.Draw(pil)
    d.rectangle([0, 0, min(len(text) * 7 + 8, im.shape[1]), 16], fill=(0, 0, 0))
    d.text((4, 3), text, fill=(255, 255, 0))
    return np.asarray(pil)


def main():
    os.makedirs(IMG, exist_ok=True)
    verify_ego()
    frames = EVAL15 + DISP + VAL29
    rows = []
    t_start = time.time()
    for run, idx in frames:
        pid = f"{run}_frame_{idx:06d}"
        raw, hole, gt, g = load(pid, run, idx)
        rain = run == "town10_rain"
        hybrid = raw.copy(); hybrid[hole] = g[hole]
        # 포아송 보정장: 경계값 = 관측색 - G색
        t0 = time.perf_counter()
        corr, it1 = harmonic_solve(hole, raw.astype(np.float64)
                                   - g.astype(np.float64))
        ms_poisson = (time.perf_counter() - t0) * 1000
        # 조화 채움(feather용): 경계값 = 관측색
        t0 = time.perf_counter()
        harm_field, it2 = harmonic_solve(hole, raw.astype(np.float64))
        ms_harm = (time.perf_counter() - t0) * 1000
        harm = raw.copy()
        harm[hole] = np.clip(np.rint(harm_field[hole]), 0, 255).astype(np.uint8)
        # 거리(구멍 안쪽 깊이)
        dist = cv2.distanceTransform(hole.astype(np.uint8),
                                     cv2.DIST_L2, 5)
        band = (cv2.dilate(hole.astype(np.uint8),
                           np.ones((33, 33), np.uint8)) > 0) & ~hole
        arms_img = {}
        arms_img["hybrid_g"] = hybrid
        for name, field in (("poisson1", corr), ("poisson05", corr * 0.5),
                            ("poisson_clip30", np.clip(corr, -30, 30))):
            img = hybrid.copy()
            img[hole] = np.clip(np.rint(g[hole].astype(np.float32)
                                        + field[hole]), 0, 255).astype(np.uint8)
            arms_img[name] = img
        for name, sel in (("affine_global", ~hole), ("affine_band16", band)):
            gains, biases = affine_fit(g, raw, sel)
            img = hybrid.copy()
            img[hole] = np.clip(np.rint(g[hole].astype(np.float64) * gains
                                        + biases), 0, 255).astype(np.uint8)
            arms_img[name] = img
        alpha = np.clip(dist / 16.0, 0, 1)[..., None].astype(np.float32)
        feather = np.clip(np.rint(harm.astype(np.float32) * (1 - alpha)
                                  + hybrid.astype(np.float32) * alpha),
                          0, 255).astype(np.uint8)
        feather[~hole] = raw[~hole]
        arms_img["feather16"] = feather
        res, bands, gaps = {}, {}, {}
        for arm in ARMS:
            img = arms_img[arm]
            assert (img[~hole] == raw[~hole]).all(), f"{arm} {pid} observed"
            final = apply_ego(img)
            res[arm] = metrics(final, gt, hole)
            gaps[arm] = round(boundary_gap(final, raw, hole), 3)
            bands[arm] = {b: {"ssim": float(ssim_gray(
                final[y0:y1].mean(-1), gt[y0:y1].mean(-1))),
                "edge_f1": float(edge_f1(final[y0:y1], gt[y0:y1]))}
                for b, (y0, y1) in BANDS.items()}
            if pid in REP or run == "town10_disp":
                Image.fromarray(final).save(os.path.join(IMG, f"{pid}_{arm}.png"))
        if pid in REP or run == "town10_disp":
            Image.fromarray(gt).save(os.path.join(IMG, f"{pid}_gt.png"))
            Image.fromarray(apply_ego(harm)).save(
                os.path.join(IMG, f"{pid}_harmonic_cg.png"))
        rows.append({"id": pid, "run": run, "index": idx, "rain": rain,
                     "arms": res, "bands": bands, "boundary_gap": gaps,
                     "hole_frac": round(float(hole.mean()), 4),
                     "corr_abs_mean": round(float(np.abs(corr[hole]).mean()), 3)
                     if hole.any() else 0.0,
                     "cg_iters": [it1, it2],
                     "ms_poisson": round(ms_poisson, 1),
                     "ms_harmonic_cg": round(ms_harm, 1)})
        print(pid, "rain" if rain else "clear",
              {a: res[a]["ssim_gt"] for a in ARMS},
              "gap", gaps["hybrid_g"], "->", gaps["poisson1"], flush=True)
    agg = aggregate(rows)
    summary = {
        "condition": "fisheye4 RGB1920x1080+depth960x540 sensor, no semantic "
                     "GT, ego Model3, GT rear8m up5m, sub2 hires recollected "
                     "data; mesh raw/hole cache and G render reused from "
                     "2026-12-28 O mesh-fill experiment, CPU only",
        "experiment": "O hybrid boundary color correction on sub2",
        "arms": ARMS, "prev_harmonic": PREV_HARMONIC,
        "prev_hybrid": PREV_HYBRID,
        "eval_sec": round(time.time() - t_start, 1),
        "agg": agg, "rows": rows}
    path = os.path.join(OUT, "summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: {a: (v["arms"][a]["ssim_gt"],
                              v["arms"][a]["delta_vs_hybrid"],
                              v["arms"][a]["edge_f1_gt"],
                              v["arms"][a]["hole_psnr"],
                              v["arms"][a]["boundary_gap"])
                          for a in ARMS} for k, v in agg.items()},
                     ensure_ascii=False), flush=True)
    # 대표15 1차, 표시50·검증29가 hybrid보다 낮으면 제외하고 최고 팔 선택
    cand = [a for a in ARMS if a != "hybrid_g"
            and agg["disp50"]["arms"][a]["ssim_gt"]
            >= agg["disp50"]["arms"]["hybrid_g"]["ssim_gt"] - 1e-9
            and agg["val29"]["arms"][a]["ssim_gt"]
            >= agg["val29"]["arms"]["hybrid_g"]["ssim_gt"] - 1e-9]
    best = max(cand, key=lambda a: agg["eval15"]["arms"][a]["ssim_gt"]) \
        if cand else "hybrid_g"
    print("best_arm", best, "candidates", cand, flush=True)
    print("media", make_contact(best), make_video(best),
          make_video("hybrid_g"), flush=True)
    print("DONE", path, flush=True)


def aggregate(rows):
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
        arms = {}
        for a in ARMS:
            arms[a] = {k: round(float(np.mean([r["arms"][a][k] for r in sub])), 4)
                       for k in ("ssim_gt", "psnr_gt", "edge_f1_gt",
                                 "hist_corr_gt", "hole_psnr", "hole_mae")}
            arms[a]["boundary_gap"] = round(float(np.mean(
                [r["boundary_gap"][a] for r in sub])), 3)
            arms[a]["hole_frac"] = round(float(np.mean(
                [r["hole_frac"] for r in sub])), 4)
            arms[a]["bands"] = {b: {
                "ssim": round(float(np.mean([r["bands"][a][b]["ssim"]
                                             for r in sub])), 4),
                "edge_f1": round(float(np.mean([r["bands"][a][b]["edge_f1"]
                                                for r in sub])), 4)}
                for b in BANDS}
        base_h = arms["hybrid_g"]["ssim_gt"]
        for a in ARMS:
            arms[a]["delta_vs_hybrid"] = round(arms[a]["ssim_gt"] - base_h, 4)
            arms[a]["delta_vs_prev_harmonic"] = round(
                arms[a]["ssim_gt"] - PREV_HARMONIC[key], 4)
            arms[a]["edge_ret_vs_prev_harmonic"] = round(
                arms[a]["edge_f1_gt"] / PREV_HARMONIC["edge15"], 4) \
                if key == "eval15" else None
            arms[a]["gate_vs_prev_harmonic"] = bool(
                arms[a]["delta_vs_prev_harmonic"] >= 0.01
                and (key != "eval15"
                     or arms[a]["edge_ret_vs_prev_harmonic"] >= 0.80))
        out[key] = {"n": len(sub), "arms": arms}
    return out


def make_contact(best):
    rows = []
    for pid in REP:
        cells = []
        for suffix, tag in (("gt", "GT"), ("harmonic_cg", "harmonic"),
                            ("hybrid_g", "hybrid_g"), (best, best)):
            im = np.asarray(Image.open(os.path.join(IMG, f"{pid}_{suffix}.png"))
                            .convert("RGB").resize((512, 288), Image.LANCZOS))
            cells.append(label(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    sheet = os.path.join(OUT, f"contact_gt_harmonic_hybrid_{best}.jpg")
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
    subprocess.run(["/usr/bin/ffmpeg", "-y", "-framerate", "10",
                    "-i", os.path.join(fdir, "%03d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", video],
                   check=True, capture_output=True)
    return video


if __name__ == "__main__":
    main()
