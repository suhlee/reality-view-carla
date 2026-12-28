#!/usr/bin/env python3
"""(깊이센서) 메인 C안 과거 프레임 누적 조건 prep (2026-12-28, Lee 지시).

배경: C안 조건(가이드 정보)에서 실제로 관측된 특징 셀은 약 12%뿐이라
생성 모델이 장면 배치를 못 읽고 평균 직선 도로 템플릿으로 수렴한다
(c_collapse_audit). 카메라가 못 본 곳을 과거 프레임으로 메운다.

방식 (단일 변수: 조건에 과거 누적 추가, 나머지 cam1920 팔과 동일):
- 원본 prep = cam1920 (RGB1920, DINO 756x560, 깊이640 고정)의
  bev_feat(PCA64 특징 BEV 120x120, 0.25m 셀, +-15m)/bev_weight/
  bev_extra(높이/log거리/관측)/canny를 그대로 읽는다.
- 쌍마다 같은 런 과거 4장(3틱 간격, 12틱=0.6초 창)을 자차 자세
  (meta.json ego_location/rotation, 정확값)로 현재 자차 좌표계에
  변환해 BEV 셀에 다시 찍는다.
- 현재 관측 셀(weight>=0.99)은 절대 건드리지 않는다(관측 보존).
  현재 미관측/채움 셀만 과거 관측 셀의 시간 감쇠(0.75^k) 가중평균
  특징으로 메우고, weight는 기여 프레임 수에 따라 0.55~0.85로 둔다.
- bev_extra: 현재 미관측이고 과거로 메워진 셀은 높이=과거 평균,
  log거리=현재 자차 기준 셀 거리로 재계산, 관측=1.
- canny(화면 공간 윤곽 432x768)는 BEV 워프가 안 돼 현재 프레임
  그대로 둔다(한계로 명시). feat_mean/std도 원본 그대로 둔다.
- mode ground: 과거 셀 중 높이<0.3m(지면)만 누적해 움직이는 차량
  잔상을 막는다(지면 누적 선례 geo_depth_ground_accum와 같은 규칙).
  mode all: 높이 무관 전부 누적(잔상 비용 대조/진단용).
시맨틱 GT 없음. 깊이만 사용.
"""
import argparse
import json
import math
import os
import shutil
import time

import numpy as np

BEV_N = 120
EXTENT = 15.0
RES = 0.25
FEAT_DIM = 64


def rot_carla(pitch, yaw, roll):
    """geo_depth_ground_accum.rot_carla와 동일 (자차->월드 회전)."""
    p, y, r = map(math.radians, (pitch, yaw, roll))
    cp, sp, cy, sy, cr, sr = (math.cos(p), math.sin(p), math.cos(y),
                              math.sin(y), math.cos(r), math.sin(r))
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
        [sp, -cp * sr, cp * cr]])


def cell_centers():
    """셀 중심 자차 좌표 (x 전방, y 우측). prep 투영 역산:
    ix=(y+15)/0.25, iy=(15-x)/0.25."""
    iy, ix = np.mgrid[0:BEV_N, 0:BEV_N]
    x = EXTENT - (iy + 0.5) * RES
    y = -EXTENT + (ix + 0.5) * RES
    return x.astype(np.float64), y.astype(np.float64)


CX, CY = cell_centers()


def past_pair_indices(pairs, i, n_past):
    """같은 런에서 3틱 간격 과거 쌍 인덱스 (가까운 순)."""
    q = pairs[i]
    same = [(p["source_frame_index"], j) for j, p in enumerate(pairs)
            if p["run"] == q["run"]
            and p["source_frame_index"] < q["source_frame_index"]]
    same.sort()
    out = []
    for k in range(1, n_past + 1):
        target = q["source_frame_index"] - 3 * k
        cand = [j for idx, j in same if idx <= target]
        if cand and cand[-1] not in out:
            out.append(cand[-1])
    return out


def warp_past(feat_p, weight_p, extra_p, pose_p, pose_c, mode):
    """과거 BEV를 현재 좌표로 워프해 셀별 (특징합, 가중합, 높이합,
    기여여부)를 반환. 과거 관측 셀(weight>=0.99)만 쓴다."""
    obs = weight_p >= 0.99
    if mode == "ground":
        obs &= (extra_p[:, :, 2] > 0) & (extra_p[:, :, 0] < 0.3)
    ys, xs = np.nonzero(obs)
    if len(ys) == 0:
        return None
    z = np.where(extra_p[ys, xs, 2] > 0,
                 np.clip(extra_p[ys, xs, 0], -0.5, 6.0), 0.0)
    pts = np.stack([CX[ys, xs], CY[ys, xs], z.astype(np.float64)], axis=1)
    Rp, tp = pose_p
    Rc, tc = pose_c
    Rrel = Rc.T @ Rp
    trel = Rc.T @ (tp - tc)
    cur = pts @ Rrel.T + trel
    ix = np.floor((cur[:, 1] + EXTENT) / RES).astype(np.int64)
    iy = np.floor((EXTENT - cur[:, 0]) / RES).astype(np.int64)
    ok = (ix >= 0) & (ix < BEV_N) & (iy >= 0) & (iy < BEV_N)
    cell = iy[ok] * BEV_N + ix[ok]
    return cell, feat_p[ys[ok], xs[ok]], extra_p[ys[ok], xs[ok], 0], \
        extra_p[ys[ok], xs[ok], 2]


def accumulate(feats, weights, extras, pairs, poses, i, n_past, mode,
               decay=0.75):
    """쌍 i의 누적 결과와 통계 반환."""
    feat_c = np.asarray(feats[i], dtype=np.float32)
    weight_c = np.asarray(weights[i], dtype=np.float32)
    extra_c = np.asarray(extras[i], dtype=np.float32)
    past = past_pair_indices(pairs, i, n_past)
    acc = np.zeros((BEV_N * BEV_N, FEAT_DIM), dtype=np.float64)
    wacc = np.zeros(BEV_N * BEV_N, dtype=np.float64)
    hacc = np.zeros(BEV_N * BEV_N, dtype=np.float64)
    hwacc = np.zeros(BEV_N * BEV_N, dtype=np.float64)
    contrib = np.zeros(BEV_N * BEV_N, dtype=np.int32)
    for k, j in enumerate(past, start=1):
        w = decay ** k
        r = warp_past(np.asarray(feats[j], dtype=np.float32),
                      np.asarray(weights[j], dtype=np.float32),
                      np.asarray(extras[j], dtype=np.float32),
                      poses[j], poses[i], mode)
        if r is None:
            continue
        cell, fvals, hvals, seen = r
        np.add.at(acc, cell, fvals.astype(np.float64) * w)
        np.add.at(wacc, cell, w)
        hs = seen > 0
        np.add.at(hacc, cell[hs], hvals[hs].astype(np.float64) * w)
        np.add.at(hwacc, cell[hs], w)
        contrib[np.unique(cell)] += 1
    cur_obs = (weight_c >= 0.99).ravel()
    fillable = (~cur_obs) & (wacc > 0)
    feat_out = feat_c.copy()
    weight_out = weight_c.copy()
    extra_out = extra_c.copy()
    if fillable.any():
        past_feat = (acc[fillable] / wacc[fillable][:, None]
                     ).astype(np.float32)
        flat = feat_out.reshape(-1, FEAT_DIM)
        flat[fillable] = past_feat
        wflat = weight_out.ravel()
        wflat[fillable] = np.maximum(
            wflat[fillable],
            np.clip(0.45 + 0.1 * contrib[fillable], 0.55, 0.85))
        # bev_extra: 현재 미관측 셀만 과거 높이로 채움
        ex_flat = extra_out.reshape(-1, 3)
        need = fillable & (ex_flat[:, 2] <= 0) & (hwacc > 0)
        if need.any():
            ex_flat[need, 0] = (hacc[need] / hwacc[need]).astype(np.float32)
            dist = np.sqrt(CX.ravel()[need] ** 2 + CY.ravel()[need] ** 2)
            ex_flat[need, 1] = np.log(np.clip(dist, 0.5, 30.0))
            ex_flat[need, 2] = 1.0
    stats = {
        "past_n": len(past),
        "cov_obs_pre": float(cur_obs.mean()),
        "cov_obs_post": float((cur_obs | fillable).mean()),
        "cov_weight_pre": float((weight_c > 0.01).mean()),
        "cov_weight_post": float((weight_out > 0.01).mean()),
        "extra_seen_pre": float((extra_c[:, :, 2] > 0).mean()),
        "extra_seen_post": float((extra_out[:, :, 2] > 0).mean()),
        "filled_frac": float(fillable.mean()),
    }
    return feat_out, weight_out, extra_out, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="원본 prep (cam1920)")
    p.add_argument("--dataset", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--past", type=int, default=4)
    p.add_argument("--mode", choices=["ground", "all"], default="ground")
    p.add_argument("--diagnose", action="store_true",
                   help="쓰지 않고 커버리지/워프 정합만 측정")
    args = p.parse_args()
    t0 = time.time()
    pairs = json.load(open(os.path.join(args.dataset,
                                        "manifest.json")))["pairs"]
    n = len(pairs)
    src_meta = json.load(open(os.path.join(args.src, "prep_meta.json")))
    assert [q["id"] for q in src_meta["pairs"]] == [q["id"] for q in pairs]
    feats = np.memmap(os.path.join(args.src, "bev_feat.f16"),
                      dtype=np.float16, mode="r",
                      shape=(n, BEV_N, BEV_N, FEAT_DIM))
    weights = np.memmap(os.path.join(args.src, "bev_weight.f16"),
                        dtype=np.float16, mode="r",
                        shape=(n, BEV_N, BEV_N))
    extras = np.memmap(os.path.join(args.src, "bev_extra.f16"),
                       dtype=np.float16, mode="r",
                       shape=(n, BEV_N, BEV_N, 3))
    poses = []
    for q in pairs:
        m = json.load(open(os.path.join(
            args.data_root, q["run"],
            "frame_%06d" % q["source_frame_index"], "meta.json")))
        R = rot_carla(m["ego_rotation"]["pitch"],
                      m["ego_rotation"]["yaw"],
                      m["ego_rotation"]["roll"])
        t = np.array([m["ego_location"][k] for k in "xyz"],
                     dtype=np.float64)
        poses.append((R, t))

    if args.diagnose:
        # 워프 정합 검증: 과거1장 extra 관측 마스크(같은 마스크끼리)를
        # 현재로 워프한 것과 현재 관측 마스크의 겹침(IoU)을 무워프
        # (항등) 및 변환 방향 후보들과 비교. 자세 변환이 맞으면
        # 워프 IoU가 항등보다 높아야 한다.
        def warp_mask(j, i, variant):
            ex = np.asarray(extras[j], dtype=np.float32)
            ys, xs = np.nonzero(ex[:, :, 2] > 0)
            pts = np.stack([CX[ys, xs], CY[ys, xs],
                            np.clip(ex[ys, xs, 0], -0.5, 6.0)], axis=1)
            Rp, tp = poses[j]
            Rc, tc = poses[i]
            if variant == "identity":
                R, t = np.eye(3), np.zeros(3)
            elif variant == "rel":
                R, t = Rc.T @ Rp, Rc.T @ (tp - tc)
            elif variant == "relT":
                R, t = (Rc.T @ Rp).T, Rc.T @ (tp - tc)
            elif variant == "neg_t":
                R, t = Rc.T @ Rp, -(Rc.T @ (tp - tc))
            cur = pts @ R.T + t
            ix = np.floor((cur[:, 1] + EXTENT) / RES).astype(np.int64)
            iy = np.floor((EXTENT - cur[:, 0]) / RES).astype(np.int64)
            ok = (ix >= 0) & (ix < BEV_N) & (iy >= 0) & (iy < BEV_N)
            out = np.zeros((BEV_N, BEV_N), bool)
            out[iy[ok], ix[ok]] = True
            return out
        disp = []
        for variant in ("identity", "rel", "relT", "neg_t"):
            ious = []
            for i in range(0, n, 5):
                past = past_pair_indices(pairs, i, 1)
                if not past:
                    continue
                cur_seen = (np.asarray(extras[i], dtype=np.float32)
                            [:, :, 2] > 0)
                w = warp_mask(past[0], i, variant)
                ious.append((w & cur_seen).sum()
                            / max((w | cur_seen).sum(), 1))
                if variant == "identity":
                    disp.append(float(np.linalg.norm(
                        poses[i][1] - poses[past[0]][1])))
            print(variant, "iou", round(float(np.mean(ious)), 4),
                  "n", len(ious), flush=True)
        print("ego_disp_3tick_m_mean",
              round(float(np.mean(disp)), 3), flush=True)
        # 내용 기반 검증: 관측 마스크 모양은 자차 고정 패턴이라 항등이
        # 유리하다. 대신 현재 관측 지면 셀 특징과, 역워프로 찾은 과거
        # 셀 특징의 코사인 유사도를 항등/역방향과 비교한다.
        for variant in ("identity", "rel", "neg_t"):
            sims = []
            for i in range(0, n, 10):
                past = past_pair_indices(pairs, i, 1)
                if not past:
                    continue
                j = past[0]
                ex_c = np.asarray(extras[i], dtype=np.float32)
                obs = (np.asarray(weights[i], dtype=np.float32) >= 0.99) \
                    & (ex_c[:, :, 2] > 0) & (ex_c[:, :, 0] < 0.3)
                ys, xs = np.nonzero(obs)
                if len(ys) == 0:
                    continue
                pts = np.stack([CX[ys, xs], CY[ys, xs],
                                np.clip(ex_c[ys, xs, 0], -0.5, 6.0)],
                               axis=1)
                Rp, tp = poses[j]
                Rc, tc = poses[i]
                if variant == "identity":
                    cur = pts
                elif variant == "rel":
                    # 현재 -> 과거 좌표 (rel의 역변환)
                    cur = pts @ (Rc.T @ Rp) + Rp.T @ (tc - tp)
                else:
                    cur = pts @ (Rc.T @ Rp).T - Rp.T @ (tc - tp)
                ix = np.floor((cur[:, 1] + EXTENT) / RES).astype(np.int64)
                iy = np.floor((EXTENT - cur[:, 0]) / RES).astype(np.int64)
                ok = (ix >= 0) & (ix < BEV_N) & (iy >= 0) & (iy < BEV_N)
                if ok.sum() < 10:
                    continue
                fc = np.asarray(feats[i], dtype=np.float32)[ys[ok], xs[ok]]
                fp = np.asarray(feats[j], dtype=np.float32)[iy[ok], ix[ok]]
                wp = np.asarray(weights[j], dtype=np.float32)[iy[ok],
                                                              ix[ok]]
                keep = wp >= 0.99
                if keep.sum() < 10:
                    continue
                fc, fp = fc[keep], fp[keep]
                cos = (fc * fp).sum(1) / np.maximum(
                    np.linalg.norm(fc, axis=1)
                    * np.linalg.norm(fp, axis=1), 1e-9)
                sims.append(float(cos.mean()))
            print(variant, "feat_cos", round(float(np.mean(sims)), 4),
                  "n", len(sims), flush=True)
        for mode in ("ground", "all"):
            rows = [accumulate(feats, weights, extras, pairs, poses, i,
                               args.past, mode)[3] for i in range(0, n, 5)]
            agg = {k: round(float(np.mean([r[k] for r in rows])), 4)
                   for k in rows[0]}
            print(mode, json.dumps(agg, ensure_ascii=False), flush=True)
        return

    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(os.path.join(args.out, "prep_meta.json")):
        print("prep already done", args.out, flush=True)
        return
    feats_out = np.memmap(os.path.join(args.out, "bev_feat.f16"),
                          dtype=np.float16, mode="w+",
                          shape=(n, BEV_N, BEV_N, FEAT_DIM))
    weights_out = np.memmap(os.path.join(args.out, "bev_weight.f16"),
                            dtype=np.float16, mode="w+",
                            shape=(n, BEV_N, BEV_N))
    extras_out = np.memmap(os.path.join(args.out, "bev_extra.f16"),
                           dtype=np.float16, mode="w+",
                           shape=(n, BEV_N, BEV_N, 3))
    all_stats = []
    for i in range(n):
        f, w, e, s = accumulate(feats, weights, extras, pairs, poses, i,
                                args.past, args.mode)
        feats_out[i] = f.astype(np.float16)
        weights_out[i] = w.astype(np.float16)
        extras_out[i] = e.astype(np.float16)
        s["split"] = pairs[i]["split"]
        all_stats.append(s)
        if (i + 1) % 100 == 0:
            print(f"accum {i+1}/{n} {time.time()-t0:.0f}s", flush=True)
    feats_out.flush(); weights_out.flush(); extras_out.flush()
    # canny는 현재 프레임 그대로 (하드링크)
    dst = os.path.join(args.out, "canny.u8")
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(os.path.join(args.src, "canny.u8"), dst)
    except OSError:
        shutil.copyfile(os.path.join(args.src, "canny.u8"), dst)

    def agg(rows):
        return {k: round(float(np.mean([r[k] for r in rows])), 4)
                for k in rows[0] if k != "split"}
    meta = dict(src_meta)
    meta["method"] = (
        f"temporal accumulation on cam1920 prep: past{args.past} "
        f"(3-tick spacing, {args.past*3} ticks window) ego-pose warp, "
        f"mode={args.mode}, decay0.75, current observed cells preserved, "
        "unobserved cells filled from past observed, canny current-only, "
        "feat_mean/std from source")
    meta["accum"] = {"past": args.past, "mode": args.mode,
                     "all": agg(all_stats),
                     "by_split": {sp: agg([r for r in all_stats
                                           if r["split"] == sp])
                                  for sp in sorted(set(
                                      r["split"] for r in all_stats))}}
    meta["feat_coverage_pre_fill"] = meta["accum"]["all"]["cov_obs_pre"]
    meta["feat_coverage_post_fill"] = meta["accum"]["all"]["cov_obs_post"]
    meta["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "prep_meta.json"), "w") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(json.dumps(meta["accum"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
