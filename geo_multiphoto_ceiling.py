#!/usr/bin/env python3
"""여러 사진 장면별 3DGS 최적화 천장 (2026-12-24, 메인).

질문(Lee): 3DGS는 사진 여러 장으로 장면을 최적화해 잘 만드는데,
우리도 여러 사진 최적화로 일단 하면 안 되나.

기존 천장 실험(2026-12-22, 서브)은 단일 프레임 어안 4대에서 펼친
가상 핀홀 16뷰만으로 최적화해 무이득이었다. 고전 3DGS와의 차이는
카메라 위치가 서로 다른 사진이 없다는 점이다(같은 중심에서 방향만
다름 = 시차 없음). 주행 중 이웃 프레임은 자차가 이동하므로 카메라
중심이 실제로 달라진다. 이 실험은 그 시간축 여러 사진을 쓴다.

팔 (같은 town10_day 표시 50/키 26, 자차 분리, slerp2+ema0.5):
- rule: 규칙 기반 0스텝 (초기값)
- single300: 현재 프레임 16뷰, 300스텝 (기존 방식 재현)
- past900: 과거 0.8초 5프레임 x 16뷰=80장, 900스텝 (실사용 가능형)
- both1500: 과거+미래 1.6초 9프레임 x 16뷰=144장, 1500스텝 (상한)
- both_init1500: both + 초기화 점도 여러 사진 누적 점
- both_dyn1500: both + 이웃 프레임 동적 차량 픽셀 손실 제외
  (현재 프레임은 제외 안 함; 시맨틱 GT 사용이라 진단용 상한 변형)

정답 위쪽 화면(GT)은 평가에만 쓴다. 초기화는 DA3 깊이 규칙
가우시안(불투명도 0.15, 크기계수 0.009) 그대로다.
라이선스: gsplat(Apache-2.0)만 쓴다.
"""
import argparse, json, math, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
# gsplat JIT에는 CUDA 툴킷이 필요하다(기존 스크립트와 동일 처리).
_cu13 = os.path.join(ROOT, "venv-da3/lib/python3.12/site-packages/"
                           "nvidia/cu13")
if "CUDA_HOME" not in os.environ and os.path.isdir(_cu13):
    os.environ["CUDA_HOME"] = _cu13

from da3_depth import CAMERAS, RIG
from da3_multiview import VEHICLE_TAGS, VIEWS, unfold_view, view_axes
from geo_ego_separated import (composite_ego_opaque, coverage_with_ego,
                               filter_ego_points)
from geo_flicker import label_frame
from geo_gaussian_ceiling import (INDICES, KEYS, KEY_POS, OBS_H, OBS_W,
                                  RUN, Gaussians, evaluate_sequence,
                                  grad_loss, render_gt_view, render_torch,
                                  ssim_gray)
from geo_reproject import ego_matrix
from geo_splat import edge_f1
from geo_video import _load_gt, _load_meta

PAST = (-16, -12, -8, -4, 0)
BOTH = (-16, -12, -8, -4, 0, 4, 8, 12, 16)
ARMS = {
    "rule": dict(offsets=(0,), steps=0, init="cur", dyn=False),
    "single300": dict(offsets=(0,), steps=300, init="cur", dyn=False),
    "past900": dict(offsets=PAST, steps=900, init="cur", dyn=False),
    "both1500": dict(offsets=BOTH, steps=1500, init="cur", dyn=False),
    "both_init1500": dict(offsets=BOTH, steps=1500, init="acc",
                          dyn=False),
    "both_dyn1500": dict(offsets=BOTH, steps=1500, init="cur",
                         dyn=True),
    "short900": dict(offsets=(-8, -4, 0, 4, 8), steps=900, init="cur",
                     dyn=False),
    "both_gentle1500": dict(offsets=BOTH, steps=1500, init="cur",
                            dyn=False, gentle=True),
    "both_l1_300": dict(offsets=BOTH, steps=300, init="cur",
                        dyn=False, loss="l1"),
    "both_l1_gentle300": dict(offsets=BOTH, steps=300, init="cur",
                              dyn=False, loss="l1", gentle=True),
    "past_l1_300": dict(offsets=PAST, steps=300, init="cur",
                        dyn=False, loss="l1"),
    "both_gentle100": dict(offsets=BOTH, steps=100, init="cur",
                           dyn=False, gentle=True),
    "past_gentle100": dict(offsets=PAST, steps=100, init="cur",
                           dyn=False, gentle=True),
    "single_gentle100": dict(offsets=(0,), steps=100, init="cur",
                             dyn=False, gentle=True),
    "both_l1_gentle600": dict(offsets=BOTH, steps=600, init="cur",
                              dyn=False, loss="l1", gentle=True),
    "past_l1_gentle300": dict(offsets=PAST, steps=300, init="cur",
                              dyn=False, loss="l1", gentle=True),
}


def obs_targets_multi(cur_index, offsets, dyn_mask, torch):
    """이웃 프레임 어안 -> 가상 핀홀 뷰 목표/카메라/마스크.

    가우시안은 현재 프레임 ego 좌표계에 있다. 이웃 프레임 s의
    카메라는 그 프레임 ego 좌표계 기준 (rot, pos)이고, 점 변환은
    p_s = R_s^T R_t p_t + R_s^T (t_t - t_s) 이므로
    p_cam = rot @ (p_s - pos) 로 합성한다.
    자차 몸체 픽셀은 프레임마다 그 프레임 기준으로 제외한다.
    dyn_mask면 현재 프레임이 아닌 프레임의 동적 차량 픽셀도 제외.
    """
    cur_meta = _load_meta(ROOT, RUN, cur_index)
    r_t, t_t = ego_matrix(cur_meta)
    imgs, viewmats, masks = [], [], []
    fx = (OBS_W / 2.0) / math.tan(math.radians(45.0))
    k = np.array([[fx, 0, OBS_W / 2.0], [0, fx, OBS_H / 2.0],
                  [0, 0, 1]], dtype=np.float32)
    us, vs = np.meshgrid(np.arange(OBS_W), np.arange(OBS_H))
    du = (us - OBS_W / 2.0) / fx
    dv = (OBS_H / 2.0 - vs) / fx
    norm = np.sqrt(1 + du ** 2 + dv ** 2)
    for off in offsets:
        index = cur_index + off
        frame_dir = os.path.join(ROOT, RUN, f"frame_{index:06d}")
        if not os.path.isdir(frame_dir):
            continue
        meta = _load_meta(ROOT, RUN, index)
        r_s, t_s = ego_matrix(meta)
        a_mat = r_s.T @ r_t                      # p_t -> p_s 회전
        b_vec = r_s.T @ (t_t - t_s)              # p_t -> p_s 이동
        for cam in CAMERAS:
            img = np.asarray(Image.open(
                os.path.join(frame_dir, f"{cam}.png")).convert("RGB"))
            # 자차 몸체 마스크는 시맨틱 차량 태그로 만든다.
            # 기존 기하 상자 판정은 카메라가 상자 안에 있어 모든
            # 광선이 상자와 만나 마스크가 0.16%만 남는 버그였다
            # (2026-12-24 감사에서 발견, 기존 천장 실험도 동일).
            # dyn_mask=False: 모든 프레임 차량 픽셀 제외(정적 장면).
            # dyn_mask=True: 현재 프레임만 차량 포함(옆차는 현재
            # 사진으로만 감독), 이웃 프레임은 제외.
            sem = None
            sem_path = os.path.join(frame_dir, f"{cam}_semantic.png")
            if os.path.exists(sem_path):
                sem = np.asarray(Image.open(sem_path))
                if sem.ndim == 3:
                    sem = sem[:, :, 0]
                if sem.shape != img.shape[:2]:
                    sem = np.asarray(Image.fromarray(
                        sem.astype(np.uint8)).resize(
                        (img.shape[1], img.shape[0]),
                        Image.NEAREST))
            for view_name in ("center", "left", "right", "down"):
                yaw, pitch = VIEWS[view_name]
                view = unfold_view(img, sem, cam, yaw, pitch,
                                   out_w=640, out_h=480)
                small = np.asarray(Image.fromarray(view["image"]).resize(
                    (OBS_W, OBS_H), Image.BILINEAR),
                    dtype=np.float32) / 255.0
                theta = np.asarray(Image.fromarray(
                    np.degrees(view["theta"]).astype(np.float32)
                ).resize((OBS_W, OBS_H), Image.BILINEAR),
                    dtype=np.float32)
                vf, vr, vu, _ = view_axes(cam, yaw, pitch)
                rot = np.stack([vr, -vu, vf])
                pos = np.array(RIG[cam]["pos"], dtype=np.float64)
                vm = np.eye(4, dtype=np.float32)
                vm[:3, :3] = rot @ a_mat
                vm[:3, 3] = rot @ (b_vec - pos)
                mask = theta <= 95.0
                if sem is not None and view["sem"] is not None \
                        and not (dyn_mask and off == 0):
                    sem_small = np.asarray(Image.fromarray(
                        view["sem"].astype(np.uint8)).resize(
                        (OBS_W, OBS_H), Image.NEAREST))
                    mask &= ~np.isin(sem_small, VEHICLE_TAGS)
                imgs.append(small)
                viewmats.append(vm)
                masks.append(mask.astype(np.float32))
    return (torch.tensor(np.stack(imgs), device="cuda"),
            torch.tensor(np.stack(viewmats), device="cuda"),
            torch.tensor(np.tile(k[None], (len(imgs), 1, 1)),
                         device="cuda"),
            torch.tensor(np.stack(masks), device="cuda"))


def optimize_multi(gs, cur_index, arm, gt_img, torch, checkpoints=(),
                   seed=0):
    steps = arm["steps"]
    if steps <= 0:
        return {}
    target, vm_all, kk_all, mask_all = obs_targets_multi(
        cur_index, arm["offsets"], arm["dyn"], torch)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    opt = torch.optim.Adam(
        gs.params(gentle=arm.get("gentle", False)), eps=1e-8)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=0.0)
    base_lrs = [g["lr"] for g in opt.param_groups]
    history = {}
    for step in range(1, steps + 1):
        # 코사인 감쇠를 초기 lr의 10% 바닥까지만 적용
        frac = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g, lr0 in zip(opt.param_groups, base_lrs):
            g["lr"] = lr0 * frac
        opt.zero_grad(set_to_none=True)
        sel = torch.randperm(len(target), generator=gen,
                             device="cuda")[:4]
        rgb, alpha = render_torch(gs, vm_all[sel], kk_all[sel],
                                  OBS_W, OBS_H)
        m, tgt = mask_all[sel], target[sel]
        l1 = ((rgb - tgt).abs().mean(-1) * m).sum() / m.sum().clamp_min(1)
        l_alpha = ((1.0 - alpha) * m).sum() / m.sum().clamp_min(1)
        if arm.get("loss") == "l1":
            loss = l1 + 0.01 * (gs.means - gs.means0).pow(2) \
                .sum(-1).mean()
        else:
            loss = l1 + 0.5 * grad_loss(rgb, tgt, m) \
                + 0.05 * l_alpha \
                + 0.01 * (gs.means - gs.means0).pow(2).sum(-1).mean()
        loss.backward()
        opt.step()
        if step in checkpoints:
            img, cov, _ = render_gt_view(gs, torch)
            comp = composite_ego_opaque(img)
            history[str(step)] = {
                "key_ssim": round(float(ssim_gray(comp, gt_img)), 4),
                "key_edge": round(float(edge_f1(comp, gt_img)), 4),
                "coverage": round(coverage_with_ego(cov), 4),
                "loss": round(float(loss.detach()), 5),
            }
            print(f"  ckpt step{step}", history[str(step)], flush=True)
    return history


def diag_offsets(gs, cur_index, torch):
    """초기 가우시안으로 오프셋별 관측 손실. 변환 감사: 이웃 프레임
    손실이 현재와 비슷하면 카메라 변환이 맞고, 폭증하면 변환 오류
    또는 동적 장면 불일치다."""
    rows = {}
    for off in BOTH:
        target, vm, kk, mask = obs_targets_multi(
            cur_index, (off,), False, torch)
        with torch.no_grad():
            rgb, alpha = render_torch(gs, vm, kk, OBS_W, OBS_H)
            l1 = ((rgb - target).abs().mean(-1) * mask).sum() \
                / mask.sum().clamp_min(1)
            rows[str(off)] = {
                "l1": round(float(l1), 4),
                "alpha_mean": round(float(
                    (alpha * mask).sum() / mask.sum().clamp_min(1)), 4),
                "mask_frac": round(float(mask.mean()), 4)}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--probe", action="store_true",
                    help="대표 키 3장 스텝 곡선만")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch
    from geo_nosem import PointCache, warmup_splat_kernel
    from geo_sdxl_combo import make_depth_src
    import gsplat
    print("gsplat", getattr(gsplat, "__version__", "?"),
          "warmup", warmup_splat_kernel(), flush=True)
    gts = [_load_gt(ROOT, RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, RUN, i) for i in INDICES]

    class A:
        da3_model = os.path.expanduser("~/carla-work/da3-weights/DA3-BASE")
        model = "da3"
        lora_file = ""
    cache = PointCache(make_depth_src("da3", A()), prune_window=False)
    cur_points, acc_points, collect_ms = [], [], []
    for index in KEYS:
        t0 = time.perf_counter()
        cur_points.append(cache.collect(ROOT, RUN, index, offsets=(0,)))
        acc_points.append(cache.collect(ROOT, RUN, index, offsets=BOTH))
        collect_ms.append((time.perf_counter() - t0) * 1000)
        print("collect", index, "cur", len(cur_points[-1][0]),
              "acc", len(acc_points[-1][0]), flush=True)
    cache.cache.clear()
    torch.cuda.empty_cache()

    def fresh_gs(ki, init):
        pts, cols = filter_ego_points(
            *(acc_points[ki] if init == "acc" else cur_points[ki]))
        return Gaussians(np.asarray(pts, dtype=np.float32),
                         np.clip(np.asarray(cols), 0, 255).astype(np.uint8),
                         torch)

    summary = {"arms": {}, "probe": {},
               "collect_median_ms": round(statistics.median(collect_ms), 1)}
    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]

    if args.probe:
        probe_pos = [0, len(KEYS) // 2, len(KEYS) - 1]
        for ki in probe_pos:
            gs = fresh_gs(ki, "cur")
            summary.setdefault("diag", {})[str(KEYS[ki])] = \
                diag_offsets(gs, KEYS[ki], torch)
            print("diag", KEYS[ki],
                  json.dumps(summary["diag"][str(KEYS[ki])]), flush=True)
            del gs
            torch.cuda.empty_cache()
        for name in arm_names:
            arm = ARMS[name]
            rows = []
            for ki in probe_pos:
                gs = fresh_gs(ki, arm["init"])
                img, cov, _ = render_gt_view(gs, torch)
                comp = composite_ego_opaque(img)
                row = {"frame": KEYS[ki], "gaussians": gs.n, "step0": {
                    "key_ssim": round(float(
                        ssim_gray(comp, gts[KEY_POS[ki]])), 4),
                    "key_edge": round(float(
                        edge_f1(comp, gts[KEY_POS[ki]])), 4),
                    "coverage": round(coverage_with_ego(cov), 4)}}
                ck = tuple(s for s in (25, 50, 100, 300, 600, 900,
                                       1200, 1500)
                           if s <= arm["steps"])
                t0 = time.perf_counter()
                row.update(optimize_multi(gs, KEYS[ki], arm,
                                          gts[KEY_POS[ki]], torch,
                                          checkpoints=ck))
                row["opt_s"] = round(time.perf_counter() - t0, 2)
                rows.append(row)
                print("probe", name, json.dumps(row), flush=True)
                del gs
                torch.cuda.empty_cache()
            summary["probe"][name] = rows
            with open(os.path.join(args.out, "summary.json"), "w") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
        print("PROBE DONE", flush=True)
        return

    images = {}
    for name in arm_names:
        arm = ARMS[name]
        renders, opt_ms, counts = [], [], []
        for ki, index in enumerate(KEYS):
            gs = fresh_gs(ki, arm["init"])
            counts.append(gs.n)
            t0 = time.perf_counter()
            optimize_multi(gs, index, arm, gts[KEY_POS[ki]], torch)
            opt_ms.append((time.perf_counter() - t0) * 1000)
            renders.append(render_gt_view(gs, torch))
            del gs
            torch.cuda.empty_cache()
            print(name, "key", ki + 1, "/", len(KEYS),
                  "opt_ms", round(opt_ms[-1]), flush=True)
        m, imgs = evaluate_sequence(name, renders, gts, metas, opt_ms)
        m["opt_median_ms_per_key"] = round(statistics.median(opt_ms), 1)
        m["gaussians_median"] = int(statistics.median(counts))
        m["photos_per_key"] = len(arm["offsets"]) * 16
        m["steps"] = arm["steps"]
        summary["arms"][name] = m
        images[name] = imgs
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    print("SUMMARY", json.dumps(
        {k: v["ssim_mean"] for k, v in summary["arms"].items()}),
        flush=True)
    mid = len(INDICES) // 2
    rows = []
    for name, imgs in images.items():
        m = summary["arms"][name]
        rows.append(label_frame(
            gts[mid], imgs[mid],
            f"multiphoto {name} SSIM {m['ssim_mean']} "
            f"edge {m['edge_f1']} cov {m['coverage_mean']}",
            smoothing="ego_separated"))
    if rows:
        Image.fromarray(np.vstack(rows)).save(
            os.path.join(args.out, "contact_sheet.jpg"), quality=88)
    for name, imgs in images.items():
        seg = os.path.join(args.out, f"frames_{name}")
        os.makedirs(seg, exist_ok=True)
        for n, (img, gt) in enumerate(zip(imgs, gts)):
            Image.fromarray(label_frame(
                gt, img, f"multiphoto {name} frame {INDICES[n]}",
                smoothing="ego_separated")).save(
                os.path.join(seg, f"frame_{n:04d}.png"))
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10", "-i",
             os.path.join(seg, "frame_%04d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18",
             os.path.join(args.out, f"gt_vs_multiphoto_{name}.mp4")],
            check=True, capture_output=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
