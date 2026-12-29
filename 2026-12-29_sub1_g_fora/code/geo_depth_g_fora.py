#!/usr/bin/env python3
"""서브1 G안 FORA 가우시안 예산 배분 부품 (2026-12-29 Lee 승인).

FORA(arXiv:2612.41130)는 공식 코드가 확인되지 않아, 논문의 명시 규칙
(explicit-rule, 학습 보정 g=0)만 자체 구현한다. 논문 규칙: 위치마다
기본 1개 보호 + 수요 q = e(1+1/v)(1+0.35a+0.25p) 순위로 추가분 선택.
여기서는 과거 프레임당 상한 75,000(Lee 유지 결정) 안에서, 기존 균일
간격 솎기(idx[::ceil])를 수요 순위 선택으로 바꾸는 단일 변수다.
점 수 동일, 헤드 재학습 없음(alpha0 씨앗0/1/2 그대로), 추론 선택만 변경.

수요 대리값(미리보기 렌더 오차 e가 파이프라인에 없어 대체):
  a = 1-|normal_z| (지면 경계·기울어진 면)
  c = 0.5m 셀 평균색과의 색 편차 (차선·경계 색 대비)
  e = 0.02 + 0.5a + 0.5c
  v = 같은 0.2m BEV 셀을 관측한 과거 프레임 수 (시간 지지, 1..4)
  fora_a: q = e          (오차 대리만; 논문에서 대부분 이득)
  fora_q: q = e(1+1/v)   (지지 적은 곳 가중)
보호: 0.5m 셀마다 q 최고 1개를 먼저 확보한 뒤 나머지를 q 순으로 채운다.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
from PIL import Image

G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
OUT = os.path.join(G_ROOT, "out_g_fora")
IMG = os.path.join(OUT, "img")
CAP = 75000


def cell_keys(xy, size):
    cell = np.floor(xy / size).astype(np.int64)
    return cell[:, 0] * 100003 + cell[:, 1]


def demand(m_new, idx, item, support, mode):
    nz = np.abs(item["feat_tail"][idx, 2].astype(np.float64))
    a = np.clip(1.0 - nz, 0.0, 1.0)
    cols = item["colors_u8"][idx].astype(np.float64) / 255.0
    keys = cell_keys(m_new[idx, :2], 0.5)
    uniq, inv = np.unique(keys, return_inverse=True)
    sums = np.zeros((len(uniq), 3))
    np.add.at(sums, inv, cols)
    counts = np.bincount(inv).astype(np.float64)
    mean = sums / counts[:, None]
    c = np.clip(np.linalg.norm(cols - mean[inv], axis=1), 0.0, 1.0)
    e = 0.02 + 0.5 * a + 0.5 * c
    if mode == "fora_q":
        return e * (1.0 + 1.0 / np.maximum(support, 1.0))
    return e


def select_fora(idx, q, keys05, cap):
    """보호(0.5m 셀당 최고 q 1개) 후 q 순 채우기. 정확히 min(cap,len)."""
    n = len(idx)
    if n <= cap:
        return idx
    order = np.argsort(-q, kind="stable")
    _u, first = np.unique(keys05[order], return_index=True)
    protected = order[first]
    if len(protected) >= cap:
        chosen = protected[np.argsort(-q[protected], kind="stable")][:cap]
    else:
        rest = np.setdiff1d(order, protected, assume_unique=False)
        chosen = np.concatenate([protected, rest[:cap - len(protected)]])
    return np.sort(idx[chosen])


def stage_eval():
    sys.path.insert(0, os.path.join(G_ROOT, "code"))
    os.chdir(G_ROOT)
    os.makedirs(IMG, exist_ok=True)
    import geo_depth_g_reverify as R
    import geo_depth_g_clear_sweep as S
    import geo_depth_g_fisheye1080 as F
    import geo_depth_g_mix_retrain as M
    from geo_depth_common import DISP, REP, label
    from geo_reproject import EGO_HALF
    R.IMG = IMG
    orig_merge = S.merge_var

    def merge_fora(cur, past, op=1.0, ground_z=0.3, cap=CAP, radius=30.0,
                   select="uniform", **kw):
        if select == "uniform" or not past:
            return orig_merge(cur, past, op=op, ground_z=ground_z,
                              cap=cap, radius=radius, **kw)
        # 1차: 프레임별 후보와 변환 좌표
        frames = []
        for item, Rrel, trel in past:
            m_new = (item["means"].astype(np.float64) @ Rrel.T
                     + trel).astype(np.float32)
            sel = item["means"][:, 2] < ground_z
            sel &= np.linalg.norm(m_new[:, :2], axis=1) <= radius
            in_box = ((np.abs(m_new[:, 0]) < EGO_HALF[0] + 0.25)
                      & (np.abs(m_new[:, 1]) < EGO_HALF[1] + 0.25)
                      & (m_new[:, 2] >= 0.3)
                      & (m_new[:, 2] < EGO_HALF[2]))
            sel &= ~in_box
            frames.append((item, Rrel, m_new, np.nonzero(sel)[0]))
        # 시간 지지 v: 0.2m 셀을 관측한 과거 프레임 수
        key_sets = [np.unique(cell_keys(m_new[idx, :2], 0.2))
                    for _i, _r, m_new, idx in frames]
        all_keys = np.concatenate(key_sets) if key_sets else np.array([])
        uniq, counts = np.unique(all_keys, return_counts=True)
        support_of = dict(zip(uniq.tolist(), counts.tolist()))
        # 2차: 수요 순위 선택으로 병합 (merge_var와 동일 조립)
        means = [cur["means"]]
        colors = [cur["colors_u8"].astype(np.float32) / 255.0]
        scales = [np.repeat(cur["scale"][:, None], 3, axis=1)]
        opac = [np.full(len(cur["means"]), 0.15, np.float32)]
        geom = [cur["feat_tail"][:, 0:5]]
        dino = [cur["feat_tail"][:, 5:21]]
        for item, Rrel, m_new, idx in frames:
            if len(idx) > cap:
                keys02 = cell_keys(m_new[idx, :2], 0.2)
                support = np.array([support_of.get(int(k), 1)
                                    for k in keys02], dtype=np.float64)
                q = demand(m_new, idx, item, support, select)
                idx = select_fora(idx, q, cell_keys(m_new[idx, :2], 0.5),
                                  cap)
            means.append(m_new[idx])
            colors.append(item["colors_u8"][idx].astype(np.float32) / 255.0)
            scales.append(np.repeat(item["scale"][idx][:, None], 3, axis=1))
            opac.append(np.full(len(idx), 0.15 * op, np.float32))
            normals = (item["feat_tail"][idx, 0:3].astype(np.float64)
                       @ Rrel.T).astype(np.float32)
            geom.append(np.concatenate(
                [normals, item["feat_tail"][idx, 3:5]], axis=1))
            dino.append(item["feat_tail"][idx, 5:21])
        means = np.concatenate(means)
        colors = np.concatenate(colors)
        scales = np.concatenate(scales)
        quats = np.zeros((len(means), 4), np.float32)
        quats[:, 0] = 1.0
        g = {"means": means, "colors": colors, "scales": scales,
             "quats": quats, "opacities": np.concatenate(opac)}
        feat = np.concatenate(
            [S.base_features(means, colors * 255, scales),
             np.concatenate(geom), np.concatenate(dino)],
            axis=1).astype(np.float32)
        return {"run": cur["run"], "index": cur["index"], "g": g,
                "feat": feat, "gt": cur["gt"]}

    S.merge_var = merge_fora
    data = R.setup1080()
    torch = R.init_dino(data)
    heads = {f"alpha0_s{s}": R.load_head(torch, f"loss_alpha0_s{s}")
             for s in (0, 1, 2)}
    specs, groups = {}, {}
    for g, sel in (("base75", "uniform"), ("fora_a", "fora_a"),
                   ("fora_q", "fora_q")):
        groups[g] = []
        for s in (0, 1, 2):
            arm = f"{g}_s{s}"
            specs[arm] = {"head": f"alpha0_s{s}", "n": 4, "scale": 0.9,
                          "merge": {"cap": CAP, "select": sel}}
            groups[g].append(arm)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    rows = R.evaluate(R.all_frames(), specs, heads, torch,
                      save_arms=("base75_s0", "fora_q_s0"))
    agg = R.aggregate_all(rows, baseline="base75_s0", body="base75_s0")
    stats = {}
    for k in ("eval15", "clear9", "rain6", "disp50", "val29"):
        stats[k] = {}
        for g, names in groups.items():
            vals = [agg[k]["arms"][n]["ssim_gt"] for n in names]
            stats[k][g] = {
                "per_seed": [round(v, 4) for v in vals],
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
                "edge_f1_mean": round(float(np.mean(
                    [agg[k]["arms"][n]["edge_f1_gt"] for n in names])), 4),
                "coverage_mean": round(float(np.mean(
                    [agg[k]["arms"][n]["coverage"] for n in names])), 4),
                "pts_mean": int(np.mean(
                    [agg[k]["pts_mean"][n] for n in names])),
                "ms_median_mean": round(float(np.mean(
                    [agg[k]["ms_median"][n] for n in names])), 1),
            }
        base = stats[k]["base75"]
        for g in groups:
            d = round(stats[k][g]["mean"] - base["mean"], 4)
            stats[k][g]["delta_vs_base75"] = d
            stats[k][g]["edge_retention"] = round(
                stats[k][g]["edge_f1_mean"]
                / max(base["edge_f1_mean"], 1e-9), 4)
            stats[k][g]["gate_pass"] = bool(
                d >= 0.01 and stats[k][g]["edge_retention"] >= 0.80
                and stats[k][g]["coverage_mean"] >= 0.85)
    summary = {
        "condition": "fisheye4 RGB1920x1080+depth960 sensor, depth only, "
                     "no semantic GT, ego Model3, GT rear8m up5m, sub1",
        "baseline": "loss_alpha0 head + scale090 + past cap75000/frame "
                    "uniform stride, eval15 seed-mean 0.6605",
        "fora": "explicit-rule self-implementation (no official code), "
                "protected 0.5m cell + demand ranking, same point count, "
                "inference selection only, no retrain",
        "eval_sec": round(time.time() - t0, 1),
        "eval_peak_vram_gb": round(
            torch.cuda.max_memory_allocated() / 1e9, 2),
        "seed_stats": stats, "agg": agg, "rows": rows,
    }
    with open(os.path.join(OUT, "summary_fora_final.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print("fora seed_stats", json.dumps(
        {k: {g: (v["mean"], v["delta_vs_base75"], v["gate_pass"])
             for g, v in stats[k].items()} for k in stats}), flush=True)
    # 미디어: 사진 GT|기준|fora_q, 영상 GT|fora_q
    sheet_rows = []
    for pid in REP:
        run, idx = pid.rsplit("_frame_", 1)
        z = np.load(os.path.join(F.OUT, "cache1080",
                                 f"{run}_{int(idx):06d}.npz"))
        cells = []
        for tag, arm in (("GT", None), ("base75_s0", "base75_s0"),
                         ("fora_q_s0", "fora_q_s0")):
            im = z["gt"] if arm is None else np.asarray(Image.open(
                os.path.join(IMG, f"{pid}_{arm}.png")).convert("RGB"))
            cells.append(label(np.asarray(Image.fromarray(im).resize(
                (512, 288), Image.LANCZOS)), f"{pid} {tag}"))
        sheet_rows.append(np.hstack(cells))
    Image.fromarray(np.vstack(sheet_rows)).save(
        os.path.join(OUT, "contact_gt_base75_fora_q.jpg"), quality=88)
    frames_dir = os.path.join(OUT, "frames_fora_q")
    os.makedirs(frames_dir, exist_ok=True)
    for nn, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        z = np.load(os.path.join(F.OUT, "cache1080",
                                 f"{run}_{idx:06d}.npz"))
        gt = np.asarray(Image.fromarray(z["gt"]).resize(
            (512, 288), Image.LANCZOS))
        im = np.asarray(Image.open(os.path.join(
            IMG, f"{pid}_fora_q_s0.png")).convert("RGB").resize(
            (512, 288), Image.LANCZOS))
        Image.fromarray(np.hstack([label(gt, f"GT {pid}"),
                                   label(im, f"fora_q_s0 {pid}")])
                        ).save(os.path.join(frames_dir, f"{nn:03d}.png"))
    subprocess.run(
        ["ffmpeg", "-y", "-framerate", "10", "-i",
         os.path.join(frames_dir, "%03d.png"), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         os.path.join(OUT, "gt_vs_fora_q_s0.mp4")],
        check=True, capture_output=True)
    print("fora media done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("eval",))
    ap.parse_args()
    stage_eval()
