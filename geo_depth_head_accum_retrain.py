#!/usr/bin/env python3
"""(깊이센서) 누적 입력 헤드 재학습 (2026-12-26, 메인).

지면 시간 누적 실험(로그 #36)에서 상시 누적은 맑음 손해로
기각됐지만 비 이득이 held-out까지 재현됐다. 남은 가설은
"헤드가 단일 프레임 밀도 분포로 학습돼 누적 입력에서 분포
이동이 생긴다"이다. 같은 헤드 구조(color0.25+edge4 본체와
동일: 오프셋 진폭 0.15m, 색 진폭 0.25, 엣지 가중 4)를
누적 점군 입력으로 처음부터 재학습해 가설을 가른다.

팔 (전부 같은 평가·같은 과거 점 예산 cap 75k/장·반경30m):
  body               현재 프레임만 + 본체 가중치 (0.6240 재현)
  ground4_prev       과거4 지면 누적 + 본체 가중치 (0.6309 재현)
  ground8op03_prev   과거8 지면·불투명도0.3 + 본체 (0.6322 재현)
  ground4_retrain    과거4 누적 입력으로 재학습한 헤드
  ground8op03_retrain 과거8·op0.3 입력으로 재학습한 헤드
  single_retrain4    재학습 헤드를 단일 프레임에 적용 (분포 대조)

학습: 다양화 풀 546장에서 평가/표시 프레임 ±6 이내 과거 창이
닿는 15장을 누출 방지로 빼고 531장, 1200스텝, lr1e-3,
seed0, 손실은 본체 학습과 동일(L1+4*엣지+0.05*알파+규제).
병합은 스텝마다 즉석 수행(과거 지면 z<0.3m, 시맨틱 미사용).
헤드 적용은 20만 점 청크+체크포인트로 나눠 8GiB에서 돌린다
(수학은 본체 학습과 동일). 게이트: body 대비 ΔSSIM>=+0.01,
엣지 유지>=80%, 커버리지>=0.85. Town15 미학습 유지.
"""
import argparse, json, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
import geo_depth_head as H
import geo_depth_head_div as DIV
from geo_depth_common import DISP, EVAL15, REP, aggregate, \
    finish_eval, label, save_summary
from geo_depth_ground_accum import BODY_W, CAP, GROUND_Z, RADIUS, \
    enrich, merge, past_indices, pose
from geo_depth_head_color2 import HeadC, head_gaussians_c
from geo_3dgs_render import gt_camera, render_gsplat
from geo_ego_separated import ego_pixel_mask
from geo_gaussian_ceiling import grad_loss, render_torch
from geo_gaussian_head2 import DinoFeaturizer

OUT = "/mnt/data/geo-head-accum-retrain-out"
IMG = os.path.join(OUT, "img")
H.IMG = IMG
TW, TH = 512, 288
CHUNK = 200000


def past_items(cache, run, idx, n):
    R_cur, t_cur = pose(run, idx)
    lst = []
    for pi in past_indices(run, idx, n):
        R_p, t_p = pose(run, pi)
        lst.append((cache[(run, pi)], R_cur.T @ R_p,
                    R_cur.T @ (t_p - t_cur)))
    return lst


def merged(cache, run, idx, n, op):
    cur = cache[(run, idx)]
    if n == 0:
        return cur
    return merge(cur, past_items(cache, run, idx, n), "ground", op)


def apply_chunked(head, gs, feat, torch):
    ds = []
    for s in range(0, len(feat), CHUNK):
        f = feat[s:s + CHUNK]
        ds.append(torch.utils.checkpoint.checkpoint(
            lambda x: head.net(x), f, use_reentrant=False))
    d = torch.cat(ds)
    gs.log_scales = gs.log_scales0 + \
        torch.tanh(d[:, 0:1]) * head.scale_amp
    gs.op_logit = gs.op_logit0 + torch.tanh(d[:, 1]) * head.op_amp
    gs.means = gs.means0 + torch.tanh(d[:, 2:5]) * head.offset_amp
    gs.col_logit = gs.col_logit0 + \
        torch.tanh(d[:, 5:8]) * head.color_amp
    return d


def train_accum(head, frames, cache, n, op, steps, torch):
    opt = torch.optim.Adam(head.net.parameters(), lr=1e-3)
    viewmat, k = gt_camera(TW, TH)
    vm = torch.tensor(viewmat[None], device="cuda")
    kk = torch.tensor(k[None], device="cuda")
    mask = torch.tensor((~ego_pixel_mask(TW, TH)).astype(np.float32),
                        device="cuda")[None]
    rng = np.random.default_rng(0)
    losses, merge_ms = [], []
    for step in range(1, steps + 1):
        run, idx = frames[rng.integers(len(frames))]
        t0 = time.perf_counter()
        item = merged(cache, run, idx, n, op)
        merge_ms.append((time.perf_counter() - t0) * 1000)
        gs, feat = H.make_gs(item, "offset", torch)
        d = apply_chunked(head, gs, feat, torch)
        rgb, alpha = render_torch(gs, vm, kk, TW, TH)
        tgt = torch.tensor(
            np.asarray(Image.fromarray(item["gt"]).resize((TW, TH)))
            .astype(np.float32) / 255.0, device="cuda")[None]
        l1 = ((rgb - tgt).abs().mean(-1) * mask).sum() / mask.sum()
        l_alpha = ((1.0 - alpha) * mask).sum() / mask.sum()
        loss = l1 + 4.0 * grad_loss(rgb, tgt, mask) + 0.05 * l_alpha
        loss = loss + 0.01 * (torch.tanh(d[:, 2:5]) ** 2).mean()
        loss = loss + 0.01 * (torch.tanh(d[:, 5:8]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward(); opt.step()
        losses.append(float(loss.detach()))
        if step % 200 == 0:
            print("step", step,
                  round(statistics.mean(losses[-100:]), 5),
                  "merge_ms", round(statistics.mean(merge_ms[-100:])),
                  "pts", len(item["g"]["means"]), flush=True)
        del item, gs, feat, rgb, alpha, d
        torch.cuda.empty_cache()
    return losses, merge_ms


def evaluate(frames, cache, arms, torch, save_img=True):
    rows = []
    for run, idx in frames:
        cur = cache[(run, idx)]
        res, cov, ms, pts = {}, {}, {}, {}
        for arm, (n, op, head) in arms.items():
            t0 = time.perf_counter()
            item = merged(cache, run, idx, n, op)
            t_merge = (time.perf_counter() - t0) * 1000
            g = head_gaussians_c(item, "offset", head, torch)
            raw, _h, _z, alpha = render_gsplat(
                g, alpha_threshold=0.05, normalize=True)
            final, m, c = finish_eval(raw, alpha < 0.05, cur["gt"])
            res[arm], cov[arm] = m, c
            ms[arm] = {"merge_ms": round(t_merge, 1),
                       "total_ms": round(
                           (time.perf_counter() - t0) * 1000, 1)}
            pts[arm] = int(len(item["g"]["means"]))
            if save_img:
                Image.fromarray(final).save(os.path.join(
                    IMG, f"{run}_frame_{idx:06d}_{arm}.png"))
            del item, g
            torch.cuda.empty_cache()
        if save_img:
            Image.fromarray(cur["gt"]).save(os.path.join(
                IMG, f"{run}_frame_{idx:06d}_gt.png"))
        rows.append({"id": f"{run}_frame_{idx:06d}", "run": run,
                     "index": idx, "arms": res, "coverage": cov,
                     "ms": ms, "pts": pts,
                     "past8": past_indices(run, idx, 8)})
        print(rows[-1]["id"],
              {a: res[a]["ssim_gt"] for a in res}, flush=True)
    return rows


def make_media():
    rows = []
    for pid in REP:
        cells = []
        for suffix, tag in (("gt", "GT"), ("body", "body 0.6240"),
                            ("ground4_retrain", "ground4 retrain"),
                            ("ground8op03_retrain",
                             "ground8op03 retrain")):
            im = np.asarray(Image.open(os.path.join(
                IMG, f"{pid}_{suffix}.png")).convert("RGB")
                .resize((512, 288), Image.LANCZOS))
            cells.append(label(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    sheet = os.path.join(OUT, "contact_sheet.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    videos = {}
    for arm in ("ground4_retrain", "ground8op03_retrain"):
        frames = os.path.join(OUT, f"frames_{arm}")
        os.makedirs(frames, exist_ok=True)
        for nn, (run, idx) in enumerate(DISP):
            pid = f"{run}_frame_{idx:06d}"
            cells = []
            for suffix, tag in (("gt", "GT"), (arm, arm)):
                im = np.asarray(Image.open(os.path.join(
                    IMG, f"{pid}_{suffix}.png")).convert("RGB")
                    .resize((512, 288), Image.LANCZOS))
                cells.append(label(im, f"{tag} {pid}"))
            Image.fromarray(np.hstack(cells)).save(
                os.path.join(frames, f"{nn:03d}.png"))
        video = os.path.join(OUT, f"gt_vs_{arm}.mp4")
        subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                        os.path.join(frames, "%03d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "18", video],
                       check=True, capture_output=True)
        videos[arm] = video
    return sheet, videos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.makedirs(IMG, exist_ok=True)
    import torch
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    train_list, val_list, per_run = DIV.train_frames()
    excl = {}
    for r, i in EVAL15 + DISP:
        excl.setdefault(r, set()).add(i)

    def leak(f):
        r, i = f
        return any(abs(p - e) <= 6
                   for p in past_indices(r, i, 8)
                   for e in excl.get(r, ()))
    dropped = [f for f in train_list if leak(f)]
    train_list = [f for f in train_list if not leak(f)]
    print("per_run", per_run, "train", len(train_list),
          "dropped_leak", len(dropped), "val", len(val_list),
          flush=True)
    if args.smoke:
        train_list = train_list[:6]
        val_list = val_list[:2]
    eval_frames = EVAL15[:2] if args.smoke else EVAL15
    disp_frames = DISP[:2] if args.smoke else DISP
    dino = DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    all_train, _v, _p = DIV.train_frames()
    if dino.ok:
        dino.fit_pca_from_runs(
            "b-depth-data/town10_sunset",
            [i for r, i in all_train[:20] if r == "town10_sunset"])
    needed = set(train_list + val_list + eval_frames + disp_frames)
    for r, i in list(needed):
        for p in past_indices(r, i, 8):
            needed.add((r, p))
    print("collect frames", len(needed), flush=True)
    t0 = time.time()
    cache = {}
    for nn, (run, idx) in enumerate(sorted(needed)):
        cache[(run, idx)] = H.collect([(run, idx)], dino, "c")[0]
        if (nn + 1) % 50 == 0:
            print("collected", nn + 1, "/", len(needed),
                  round(time.time() - t0, 1), "s", flush=True)
    collect_sec = round(time.time() - t0, 1)
    print("collect sec", collect_sec, flush=True)

    def new_head(weights=None):
        torch.manual_seed(0)
        h = HeadC(torch, 32, offset_amp=0.15, color=True,
                  color_amp=0.25)
        if weights:
            h.net.load_state_dict(torch.load(weights))
        h.net.eval()
        return h
    body = new_head(BODY_W)
    summary = {"train_frames": len(train_list),
               "dropped_leak": len(dropped),
               "val_frames": len(val_list), "per_run": per_run,
               "collect_frames": len(needed),
               "collect_sec": collect_sec,
               "cap_per_past_frame": CAP, "radius_m": RADIUS,
               "ground_z_m": GROUND_Z, "loss": {}}
    heads = {}
    steps = 5 if args.smoke else 1200
    for arm, n, op in (("ground4_retrain", 4, 1.0),
                       ("ground8op03_retrain", 8, 0.3)):
        head = new_head()
        head.net.train()
        t0 = time.time()
        losses, merge_ms = train_accum(
            head, train_list, cache, n, op, steps, torch)
        head.net.eval()
        summary["loss"][arm] = {
            "steps": steps, "past_n": n, "op_scale": op,
            "edge_w": 4.0, "color_amp": 0.25, "offset_amp": 0.15,
            "first100": round(statistics.mean(losses[:100]), 5),
            "last100": round(statistics.mean(losses[-100:]), 5),
            "merge_ms_mean": round(statistics.mean(merge_ms), 1),
            "train_sec": round(time.time() - t0, 1)}
        if not args.smoke:
            torch.save(head.net.state_dict(),
                       os.path.join(OUT, f"{arm}.pt"))
            save_summary(OUT, {**summary, "partial": arm})
        heads[arm] = head
        print("trained", arm, summary["loss"][arm], flush=True)
    arms = {"body": (0, 1.0, body),
            "ground4_prev": (4, 1.0, body),
            "ground8op03_prev": (8, 0.3, body),
            "ground4_retrain": (4, 1.0, heads["ground4_retrain"]),
            "ground8op03_retrain": (8, 0.3,
                                    heads["ground8op03_retrain"]),
            "single_retrain4": (0, 1.0, heads["ground4_retrain"])}
    for name, frames, save in (("val", val_list, False),
                               ("eval15", eval_frames, True),
                               ("disp50", disp_frames, True)):
        rows = evaluate(frames, cache, arms, torch,
                        save_img=save and not args.smoke)
        summary[name] = enrich(aggregate(rows), rows)
        summary[name + "_rows"] = rows
        print(name, summary[name]["arms"], "delta",
              summary[name]["delta_vs_body"], "gate",
              summary[name]["gate_vs_body"], flush=True)
        if name == "eval15":
            sub = [r for r in rows if r["past8"]]
            summary["eval15_with_past"] = enrich(aggregate(sub), sub)
            print("eval15_with_past n", len(sub),
                  summary["eval15_with_past"]["delta_vs_body"],
                  flush=True)
        if not args.smoke:
            save_summary(OUT, {**summary, "partial": name})
    if not args.smoke:
        print("media", make_media(), flush=True)
        save_summary(OUT, summary)
    print("DONE head-accum-retrain", flush=True)


if __name__ == "__main__":
    main()
