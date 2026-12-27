#!/usr/bin/env python3
"""(깊이센서) 서브1 G안 어안 해상도 1280x720 -> 1920x1080 비교 (2026-12-27).

Lee 승인. 목적: 원경 무너짐이 어안 해상도 때문인지 검증.
조건: 어안4+깊이센서(깊이만, 시맨틱 GT 없음), ego Model3,
GT 뒤8m 위5m, 서브1.

공정 비교 설계:
- 같은 런(맵/날씨/스폰/교통 시드)을 1920x1080 RGB + 960x540 깊이로
  재수집한다(1280은 RGB 1280x720 + 깊이 640x360). face_size도 비례
  확대(512->768, 깊이 256->384). GT 카메라는 1280x720 고정이라
  평가 화면·지표는 동일하다. 재수집 궤적 일치는 meta ego pose로 검증.
- 학습 풀은 맑음 1,301장 최고 후보와 동일 구성, 같은 조합 레시피
  (edge8+입력특징36+증강+학습률 1e-3->1e-4), 800스텝, 씨앗 0/1/2,
  scale08 동시 평가. DINO PCA 기저는 1280 때와 같은 기저로 고정.
- 1280 대조를 같은 코드로 재평가(--res 720)해 해상도 효과만 분리.
  1080에서는 본체 헤드 무재학습(body)도 평가해 해상도 단독 효과를 본다.
- 원경 구간: 최종 화면(768x432) 가로 띠 상단 y0-144(원경)/
  중단 144-288/하단 288-432(근경) SSIM·엣지 F1을 따로 낸다.
- 게이트: 본체(1280 body) 대비 ΔSSIM>=+0.01, 엣지 유지>=80%,
  커버리지>=0.85.
"""
import argparse, collections, json, os, subprocess, sys, time
import numpy as np
from PIL import Image

G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
os.chdir(G_ROOT)
import geo_depth_g_clear_sweep as S
import geo_depth_common as C
import geo_depth_ground_accum as GA
import geo_depth_head as H
import geo_depth_head_div as DIV
import geo_depth_g_mix_retrain as M
from geo_depth_common import DISP, EVAL15, REP, label
from sdxl_lora_train import ssim_gray, edge_f1

OUT = os.path.join(G_ROOT, "out_g_fisheye1080")
DATA720 = os.path.join(G_ROOT, "b-depth-data")
DATA1080 = os.path.join(G_ROOT, "b-depth-data-1080")
BIG_CLEAR = ["big_town10_clear_s20", "big_town12_clear_s150",
             "big_town10_cloudy_s40", "big_town12_cloudy_s200"]
MORE_CLEAR = ["more_town10_clear_s80", "more_town12_clear_s350",
              "more_town10_cloudy_s100", "more_town12_clear_s10",
              "more_town10_clear_s140", "more_town12_cloudy_s80",
              "more_town10_cloudy_s20", "more_town12_clear_s220"]
BANDS = {"far_top": (0, 144), "mid": (144, 288), "near_bottom": (288, 432)}


def setup_res(res):
    data = DATA1080 if res == 1080 else DATA720
    for mod in (C, H, GA, DIV):
        mod.DATA = data
    S.OUT = OUT
    S.IMG = os.path.join(OUT, f"img{res}")
    S.CACHE_DIR = (os.path.join(OUT, "cache1080") if res == 1080
                   else os.path.join(M.OUT, "cache"))
    os.makedirs(S.IMG, exist_ok=True)
    os.makedirs(S.CACHE_DIR, exist_ok=True)
    GA._pose_cache.clear()
    return data


# 메모리 상한 캐시: 원본 S.load_frame은 무제한 누적이라 1080에서
# RAM OOM(exit137)이 난다. 결과는 동일, 보관 장수만 제한한다.
_lru = collections.OrderedDict()
LRU_MAX = 20


def load_frame_lru(run, idx):
    key = (run, idx)
    if key in _lru:
        _lru.move_to_end(key)
        return _lru[key]
    path = os.path.join(S.CACHE_DIR, f"{run}_{idx:06d}.npz")
    if not os.path.exists(path) and S.DINO is not None:
        t = M.trim(H.collect([(run, idx)], S.DINO, "c")[0])
        np.savez(path, means=t["means"], colors_u8=t["colors_u8"],
                 scale=t["scale"], feat_tail=t["feat_tail"], gt=t["gt"])
        print("built cache", run, idx, len(t["means"]), flush=True)
    z = np.load(path)
    item = {"run": run, "index": idx, "means": z["means"],
            "colors_u8": z["colors_u8"], "scale": z["scale"],
            "feat_tail": z["feat_tail"], "gt": z["gt"]}
    _lru[key] = item
    while len(_lru) > LRU_MAX:
        _lru.popitem(last=False)
    return item


S.load_frame = load_frame_lru


def run_frames(data, run):
    d = os.path.join(data, run)
    if not os.path.isdir(d):
        print("missing run", run, flush=True)
        return []
    return [(run, int(x.split("_")[1])) for x in sorted(os.listdir(d))
            if x.startswith("frame_")
            and int(x.split("_")[1]) >= 10
            and int(x.split("_")[1]) % 3 == 1]


def load36(torch, path):
    h = S.make_head(torch, in_dim=36)
    h.net.load_state_dict(torch.load(path))
    h.net.eval()
    return h


def train_with_seed(name, head, pool, torch, seed, **kw):
    orig = np.random.default_rng
    np.random.default_rng = lambda s=None: orig(1000 + seed)
    try:
        return S.train_arm(name, head, pool, torch, **kw)
    finally:
        np.random.default_rng = orig


def band_metrics(res, arms, frames):
    """저장된 최종 이미지로 가로 띠 구간 SSIM·엣지 평균."""
    out = {}
    for arm in arms:
        per_band = {b: {"ssim": [], "edge": []} for b in BANDS}
        for run, idx in frames:
            pid = f"{run}_frame_{idx:06d}"
            p = os.path.join(S.IMG, f"{pid}_{arm}.png")
            if not os.path.exists(p):
                continue
            img = np.asarray(Image.open(p).convert("RGB"))
            gt = load_frame_lru(run, idx)["gt"]
            for b, (y0, y1) in BANDS.items():
                per_band[b]["ssim"].append(float(ssim_gray(
                    img[y0:y1].mean(-1), gt[y0:y1].mean(-1))))
                per_band[b]["edge"].append(float(edge_f1(
                    img[y0:y1], gt[y0:y1])))
        out[arm] = {b: {"ssim": round(float(np.mean(v["ssim"])), 4),
                        "edge_f1": round(float(np.mean(v["edge"])), 4),
                        "n": len(v["ssim"])}
                    for b, v in per_band.items()}
    return out


def timing(torch, head36, frames):
    """단계별 ms/프레임: 점구성(캐시 없음)/병합/헤드/렌더/후처리."""
    from geo_3dgs_render import build_gaussians, render_gsplat
    from geo_depth_common import frame_points, finish_eval
    from geo_gaussian_head import features as base_features
    from geo_gaussian_head2 import geom_features
    stages = collections.defaultdict(list)
    pts_cur, pts_merged, dist_bins = [], [], []
    for run, idx in frames:
        t0 = time.perf_counter()
        pts, cols = frame_points(run, idx)
        t1 = time.perf_counter()
        g = build_gaussians(pts, cols, scale_mode="iso_dist",
                            opacity=0.15, dist_coef=0.009,
                            max_gaussians=1500000)
        t2 = time.perf_counter()
        base = base_features(g["means"], g["colors"] * 255, g["scales"])
        geom = geom_features(g["means"])
        t3 = time.perf_counter()
        draw = S.DINO.transform(S.DINO.point_features_raw(
            run, idx, g["means"]))
        t4 = time.perf_counter()
        cur = load_frame_lru(run, idx)
        item = S.merge_var(cur, S.past_list(run, idx, 4))
        t5 = time.perf_counter()
        gg = S.head_gaussians(item, head36, torch)
        torch.cuda.synchronize()
        t6 = time.perf_counter()
        raw, _h, _z, alpha = render_gsplat(
            gg, alpha_threshold=0.05, normalize=True)
        torch.cuda.synchronize()
        t7 = time.perf_counter()
        finish_eval(raw, alpha < 0.05, cur["gt"])
        t8 = time.perf_counter()
        for name, a, b in (("frame_points", t0, t1),
                           ("build_gaussians", t1, t2),
                           ("base_geom_feat", t2, t3),
                           ("dino_feat", t3, t4),
                           ("merge_past4", t4, t5),
                           ("head", t5, t6),
                           ("render", t6, t7),
                           ("finish_eval", t7, t8),
                           ("total", t0, t8)):
            stages[name].append((b - a) * 1000)
        pts_cur.append(len(cur["means"]))
        pts_merged.append(len(item["g"]["means"]))
        r = np.linalg.norm(cur["means"][:, :2], axis=1)
        dist_bins.append([int(((r >= lo) & (r < hi)).sum())
                          for lo, hi in ((0, 10), (10, 20), (20, 30),
                                         (30, 50), (50, 80))])
    return {
        "frames": [f"{r}_{i}" for r, i in frames],
        "ms_median": {k: round(float(np.median(v)), 1)
                      for k, v in stages.items()},
        "ms_mean": {k: round(float(np.mean(v)), 1)
                    for k, v in stages.items()},
        "pts_current_mean": int(np.mean(pts_cur)),
        "pts_merged_past4_mean": int(np.mean(pts_merged)),
        "pts_dist_bins_mean": [int(np.mean([d[i] for d in dist_bins]))
                               for i in range(5)],
        "dist_bins_m": [[0, 10], [10, 20], [20, 30], [30, 50], [50, 80]],
    }


def val_from720():
    """검증29를 720 원본 프레임 목록 기준으로 고정한다(재수집에서
    저장 프레임 수가 달라져도 같은 (런, 인덱스) 집합을 평가)."""
    excluded = {}
    for run, idx in EVAL15 + DISP:
        excluded.setdefault(run, set()).add(idx)
    frames = []
    for run in DIV.TRAIN_RUNS:
        run_dir = os.path.join(DATA720, run)
        if not os.path.isdir(run_dir):
            continue
        for d in sorted(os.listdir(run_dir)):
            if not d.startswith("frame_"):
                continue
            idx = int(d.split("_")[1])
            if any(abs(idx - e) <= 6 for e in excluded.get(run, ())):
                continue
            frames.append((run, idx))
    return frames[::20]


def pose_check():
    """1080 재수집 궤적이 720 원본과 같은지 meta ego pose로 대조."""
    out = {}
    for run in sorted(os.listdir(DATA1080)):
        d720 = os.path.join(DATA720, run)
        d1080 = os.path.join(DATA1080, run)
        if not os.path.isdir(d720):
            continue
        diffs, common = [], 0
        for x in sorted(os.listdir(d1080)):
            if not x.startswith("frame_"):
                continue
            p720 = os.path.join(d720, x, "meta.json")
            p1080 = os.path.join(d1080, x, "meta.json")
            if not os.path.exists(p720):
                continue
            m720 = json.load(open(p720))
            m1080 = json.load(open(p1080))
            a = m720["ego_location"]; b = m1080["ego_location"]
            diffs.append(float(np.sqrt(sum((a[k] - b[k]) ** 2
                                           for k in "xyz"))))
            common += 1
        if common:
            out[run] = {"common_frames": common,
                        "pose_diff_m_mean": round(float(np.mean(diffs)), 4),
                        "pose_diff_m_max": round(float(np.max(diffs)), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, choices=(720, 1080), required=True)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--media", action="store_true")
    ap.add_argument("--seed", type=int, default=None,
                    help="1080 학습 씨앗 하나만 (병렬 실행용)")
    ap.add_argument("--train-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.media:
        make_media()
        return
    data = setup_res(args.res)
    import torch
    print("res", args.res, "gpu", torch.cuda.get_device_name(0),
          flush=True)
    from geo_gaussian_head2 import DinoFeaturizer
    S.DINO = DinoFeaturizer(os.path.join(
        G_ROOT, "dinov2-weights", "dinov2_vits14_pretrain.pth"))
    # DINO 입력은 현재 해상도 데이터에서, PCA 기저는 1280 때와 동일 고정
    from dinov2_lss import dino_features
    from da3_depth import CAMERAS

    pca_fit = {"on": False}

    def patch_maps(run, index):
        # H.collect는 "b-depth-data/{run}"으로 부른다. PCA 기저 맞춤
        # 때만 720 원본을 읽고, 그 외에는 현재 해상도 데이터를 읽는다.
        if pca_fit["on"]:
            base = os.path.join(G_ROOT, run)
        else:
            base = os.path.join(data, os.path.basename(run))
        imgs = [np.asarray(Image.open(os.path.join(
            base, f"frame_{index:06d}", f"{cam}.png")).convert("RGB"))
            for cam in CAMERAS]
        return dino_features(S.DINO.model, imgs)

    S.DINO.patch_maps = patch_maps
    _all, _v, _p = DIV.train_frames()
    if S.DINO.ok:
        pca_fit["on"] = True
        S.DINO.fit_pca_from_runs(
            "b-depth-data/town10_sunset",
            [i for r, i in _all[:20] if r == "town10_sunset"])
        pca_fit["on"] = False

    body_w = os.path.join(G_ROOT, "weights", "color025_edge4.pt")
    heads = {"body": S.make_head(torch, body_w)}
    heads["body"].net.eval()
    prefix = "fisheye1080" if args.res == 1080 else "clear_more800"
    summary = {"res": args.res,
               "condition": "fisheye4+depth sensor, no semantic GT, "
                            "ego Model3, GT rear 8m up 5m, sub1",
               "rgb": "1920x1080" if args.res == 1080 else "1280x720",
               "depth": "960x540" if args.res == 1080 else "640x360",
               "train": {}}

    def save(partial):
        with open(os.path.join(OUT, f"summary{args.res}.json"), "w") as f:
            json.dump({**summary, "partial": partial}, f,
                      ensure_ascii=False, indent=1)

    if args.res == 1080:
        summary["pose_check"] = pose_check()
        print("pose_check", json.dumps(summary["pose_check"]), flush=True)
        save("pose")
        # 학습 풀: clear_more와 동일 구성
        train_list, _val, _per = DIV.train_frames()
        val_list = val_from720()
        excl = {}
        for r, i in EVAL15 + DISP:
            excl.setdefault(r, set()).add(i)

        def leak(f):
            r, i = f
            return any(abs(p - e) <= 6 for p in GA.past_indices(r, i, 8)
                       for e in excl.get(r, ()))

        # 재수집에서 저장 프레임이 늘어난 런이 있어, 학습 풀은 720
        # 원본에 있던 (런, 인덱스)만으로 제한해 1,301장 구성을 맞춘다
        def in720(f):
            return os.path.isdir(os.path.join(
                DATA720, f[0], f"frame_{f[1]:06d}"))

        pool_all = [f for f in train_list if not leak(f) and in720(f)]
        pool_clear = [f for f in pool_all
                      if "rain" not in f[0] and "sunset" not in f[0]]
        disp_unused = [f for f in run_frames(data, "town10_disp")
                       if not leak(f)]
        big_new = [f for run in BIG_CLEAR for f in run_frames(data, run)]
        more_new = [f for run in MORE_CLEAR for f in run_frames(data, run)]
        pool = pool_clear + disp_unused + big_new + more_new
        print("pool_clear", len(pool_clear), "disp_unused",
              len(disp_unused), "big", len(big_new), "more",
              len(more_new), "pool", len(pool), flush=True)
        summary["pools"] = {"clear": len(pool_clear),
                            "disp_unused": len(disp_unused),
                            "big": len(big_new), "more": len(more_new),
                            "pool": len(pool)}
        recipe = dict(edge_w=8.0, augment=True, lr0=1e-3, lr1=1e-4)
        for seed in ((args.seed,) if args.seed is not None
                     else (0, 1, 2)):
            name = f"{prefix}_s{seed}"
            if args.eval_only:
                heads[name] = load36(torch, os.path.join(OUT, name + ".pt"))
                summary["train"][name] = {"steps": 800, "loaded": True,
                                          "seed": seed}
                continue
            # S.train_arm은 S.OUT에 저장한다
            t0 = time.time()
            torch.cuda.reset_peak_memory_stats()
            head = S.make_head(torch, weights=body_w, in_dim=36)
            info = train_with_seed(name, head, pool, torch, seed,
                                   steps=800, **recipe)
            info["seed"] = seed
            info["peak_vram_gb"] = round(
                torch.cuda.max_memory_allocated() / 1e9, 2)
            summary["train"][name] = info
            heads[name] = head
            print(name, "done", round(time.time() - t0), "s", flush=True)
            save(f"train_{name}")
    else:
        _t, _val, _p = DIV.train_frames()
        val_list = val_from720()
        for seed in (0, 1, 2):
            name = f"{prefix}_s{seed}"
            heads[name] = load36(torch, os.path.join(
                G_ROOT, "out_g_clear_more", name + ".pt"))
            summary["train"][name] = {"steps": 800, "loaded": True,
                                      "seed": seed}

    if args.train_only:
        save("train_only")
        print("TRAIN_ONLY DONE", flush=True)
        return
    specs = {"body": (0, {}, None, "body")}
    for seed in (0, 1, 2):
        name = f"{prefix}_s{seed}"
        specs[name] = (4, {}, None, name)
        specs[name + "_scale08"] = (4, {}, "scale0.8", name)
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for frames in (EVAL15 + val_list, DISP):
        part, _ = S.evaluate(frames, specs, heads, torch,
                             save_arms=tuple(specs.keys()))
        rows += part
        save(f"eval_part_{len(rows)}")
    summary["eval_peak_vram_gb"] = round(
        torch.cuda.max_memory_allocated() / 1e9, 2)
    val_keys = {(r, i) for r, i in val_list}
    subsets = {
        "eval15": lambda r: (r["run"], r["index"]) in set(EVAL15),
        "clear9": lambda r: (r["run"], r["index"]) in set(EVAL15)
                            and r["run"] != "town10_rain",
        "rain6": lambda r: r["run"] == "town10_rain"
                           and (r["run"], r["index"]) in set(EVAL15),
        "disp50": lambda r: r["run"] == "town10_disp",
        "val29": lambda r: (r["run"], r["index"]) in val_keys,
    }
    for key, pred in subsets.items():
        agg = S.agg_subset(rows, pred)
        if agg:
            summary[key] = agg
            print(key, "body", agg["arms"]["body"]["ssim_gt"],
                  "delta", agg["delta_vs_body"], flush=True)
    # 씨앗 통계
    seed_stats = {}
    for key in subsets:
        if key not in summary:
            continue
        for suffix in ("", "_scale08"):
            vals = [summary[key]["delta_vs_body"][f"{prefix}_s{s}{suffix}"]
                    for s in (0, 1, 2)]
            seed_stats[f"{key}{suffix}"] = {
                "vals": vals, "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
                "range": round(float(max(vals) - min(vals)), 4)}
    summary["seed_stats"] = seed_stats
    # 원경 띠: 대표15와 맑음9
    clear9 = [f for f in EVAL15 if f[0] != "town10_rain"]
    summary["bands_eval15"] = band_metrics(args.res, list(specs), EVAL15)
    summary["bands_clear9"] = band_metrics(args.res, list(specs), clear9)
    print("bands_clear9", json.dumps(summary["bands_clear9"]), flush=True)
    # 속도: 표시 5장 + 대표 맑음 5장
    summary["timing"] = timing(torch, heads[f"{prefix}_s0"],
                               DISP[10:15] + clear9[:5])
    print("timing", json.dumps(summary["timing"]), flush=True)
    summary["rows"] = rows
    save("done")
    print(f"DONE fisheye res={args.res}", flush=True)


def make_media():
    """GT|1280 s0|1920 s0 사진 + GT|1920 영상(표시50)."""
    img720 = os.path.join(OUT, "img720")
    img1080 = os.path.join(OUT, "img1080")
    for suffix1080, tag in (("fisheye1080_s0", "1920"),
                            ("fisheye1080_s0_scale08", "1920 scale08")):
        rows = []
        for pid in REP:
            run, idx = pid.rsplit("_frame_", 1)
            gt = np.asarray(Image.open(os.path.join(
                img1080, f"{pid}_body.png")).convert("RGB"))  # placeholder
            # GT는 캐시에서 직접
            z = np.load(os.path.join(OUT, "cache1080",
                                     f"{run}_{int(idx):06d}.npz"))
            gt = z["gt"]
            cells = []
            for im, t in ((gt, "GT"),
                          (np.asarray(Image.open(os.path.join(
                              img720, f"{pid}_clear_more800_s0.png"))
                              .convert("RGB")), "1280 clear_more s0"),
                          (np.asarray(Image.open(os.path.join(
                              img1080, f"{pid}_{suffix1080}.png"))
                              .convert("RGB")), tag)):
                cells.append(label(np.asarray(Image.fromarray(im).resize(
                    (512, 288), Image.LANCZOS)), f"{pid} {t}"))
            rows.append(np.hstack(cells))
        sheet = os.path.join(OUT, f"contact_sheet_gt_1280_{suffix1080}.jpg")
        Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
        print("sheet", sheet, flush=True)
    for arm in ("fisheye1080_s0", "fisheye1080_s0_scale08"):
        frames = os.path.join(OUT, f"frames_{arm}")
        os.makedirs(frames, exist_ok=True)
        for nn, (run, idx) in enumerate(DISP):
            pid = f"{run}_frame_{idx:06d}"
            z = np.load(os.path.join(OUT, "cache1080",
                                     f"{run}_{idx:06d}.npz"))
            gt = np.asarray(Image.fromarray(z["gt"]).resize(
                (512, 288), Image.LANCZOS))
            im = np.asarray(Image.open(os.path.join(
                img1080, f"{pid}_{arm}.png")).convert("RGB")
                .resize((512, 288), Image.LANCZOS))
            canvas = np.hstack([label(gt, f"GT {pid}"),
                                label(im, f"{arm} {pid}")])
            Image.fromarray(canvas).save(
                os.path.join(frames, f"{nn:03d}.png"))
        video = os.path.join(OUT, f"gt_vs_{arm}.mp4")
        subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                        os.path.join(frames, "%03d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "18",
                        "-movflags", "+faststart", video],
                       check=True, capture_output=True)
        print("video", video, flush=True)


if __name__ == "__main__":
    main()
