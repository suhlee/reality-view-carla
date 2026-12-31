#!/usr/bin/env python3
"""V2 probe: V generation head + previous generated frame noise-mixed input.

Lee instruction 2026-12-31 18:51 KST. Tesla-style temporal continuity:
the previous generated frame residual is mixed with Gaussian noise and fed
into the V generator stem (coord+mask+hole+prev), while the V parallel
branch encoders + Spatial Adapter stay unchanged. Initialised from probe3
parallel checkpoint; prev stem channels start at zero so step 0 == probe3.
Controls: prev remove (zeros), prev shuffle (hard-negative scene prev),
noise ratio 0 / 0.3 / 0.5, branch all remove/shuffle. Input-use evidence
only if fusion > remove AND fusion > shuffle. VRAM 30% start, free<6GiB
guard, other users untouched. Supervision/render 768x432 cache continuity.
"""
import argparse, importlib.util, json, math, os, sys, time
import numpy as np
import cv2
from PIL import Image, ImageDraw

BASE = "/mnt/hdd/suhlee/v-orv-probe-20261231"
OUT = os.path.join(BASE, "v2_prev_frame")
os.makedirs(os.path.join(OUT, "media"), exist_ok=True)
spec = importlib.util.spec_from_file_location(
    "probe3", os.path.join(BASE, "v_orv_probe3_parallel.py"))
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def prev_map(pids):
    """Previous index in same run with smaller frame, else -1."""
    parsed = [P.parse_pid(p) for p in pids]
    out = []
    for i, (run, fr) in enumerate(parsed):
        cands = [j for j, (r, f) in enumerate(parsed)
                 if r == run and f < fr]
        out.append(max(cands, key=lambda j: parsed[j][1]) if cands else -1)
    return out


def composite(base, resid):
    hole_mask = None
    r768 = cv2.resize(np.moveaxis(resid, 0, -1), (768, 432),
                      interpolation=cv2.INTER_LINEAR)
    return np.clip(base.astype(np.float32) + r768 * 127.5, 0, 255), r768


def final_comp(mm, i, resid):
    base = np.asarray(mm["base"][i])
    hole = np.asarray(mm["hole"][i])
    raw, _ = composite(base, resid)
    mask = cv2.dilate(hole.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    dm = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    alpha = np.clip(dm / 48.0, 0, 1) * 0.30
    return np.clip(np.round(base.astype(np.float32)
                            + alpha[..., None] * (raw - base.astype(np.float32))),
                   0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    args = ap.parse_args()
    free, total = P.wait_vram_start(max_wait=3600)
    cache_pids = {f[:-4] for f in os.listdir(P.CACHE) if f.endswith(".npz")}
    train_pids = sorted(p for p in cache_pids if p.startswith("o2best_"))
    eval_pids = [f"{r}_frame_{i:06d}" for r, i in P.EVAL15]
    disp_pids = [f"{r}_frame_{i:06d}" for r, i in P.DISP]
    pids = train_pids + eval_pids + disp_pids
    n_train, n_eval = len(train_pids), len(eval_pids)
    train_idx = list(range(n_train))
    eval_idx = list(range(n_train, n_train + n_eval))
    disp_idx = list(range(n_train + n_eval, len(pids)))
    print("train/eval15/disp", n_train, n_eval, len(disp_idx), flush=True)
    mm, _ = P.build_cache(pids, cache_pids, workers=8)
    import torch
    print("torch", torch.__version__, torch.cuda.get_device_name(0),
          flush=True)
    dino_tok, _ = P.dino_tokens(torch, mm, len(pids))
    prev_idx = prev_map(pids)
    print("prev available train/eval/disp",
          sum(prev_idx[i] >= 0 for i in train_idx),
          sum(prev_idx[i] >= 0 for i in eval_idx),
          sum(prev_idx[i] >= 0 for i in disp_idx), flush=True)
    runs = [P.parse_pid(p)[0] for p in pids]
    hole_ratio = np.asarray(mm["meta_num"][:, 2], np.float64)
    hard_idx = {}
    for i in train_idx:
        cands = [j for j in train_idx if runs[j] == runs[i]
                 and abs(int(mm["meta_num"][j][3])
                         - int(mm["meta_num"][i][3])) > 60]
        hard_idx[i] = min(cands, key=lambda j: abs(hole_ratio[j] - hole_ratio[i]))

    # Frozen probe3 residuals for every cache index (previous generated
    # frame approximation for training / eval15).
    resid_path = os.path.join(OUT, "probe3_resid.npy")
    if os.path.exists(resid_path):
        probe3_resid = np.load(resid_path, mmap_mode="r")
        print("probe3 resid cache reuse", probe3_resid.shape, flush=True)
    else:
        frozen = P.build_model(torch, False)
        ck = torch.load(os.path.join(P.OUT, "parallel.pt"),
                        map_location="cuda", weights_only=False)
        frozen.load_state_dict(ck["state"])
        frozen.eval()
        arr = np.lib.format.open_memmap(
            resid_path, mode="w+", dtype=np.float16,
            shape=(len(pids), 3, P.H, P.W))
        with torch.no_grad():
            for s in range(0, len(pids), 2):
                idx = list(range(s, min(s + 2, len(pids))))
                bt = P.batch_tensors(torch, mm, dino_tok, idx,
                                     np.zeros(len(idx), bool))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = frozen(bt)
                arr[idx] = out["residual"].float().cpu().numpy().astype(np.float16)
                if s % 200 == 0:
                    P.guard()
                    print("probe3 resid", s, flush=True)
        arr.flush()
        probe3_resid = arr
        del frozen
        torch.cuda.empty_cache()

    def prev_resid_np(idxs, flips, mode="normal"):
        rows = []
        for j, i in enumerate(idxs):
            if mode == "remove":
                r = np.zeros((3, P.H, P.W), np.float32)
            else:
                src = hard_idx[int(i)] if mode == "shuffle" and int(i) in hard_idx else int(i)
                pi = prev_idx[src]
                r = (np.asarray(probe3_resid[pi], np.float32)
                     if pi >= 0 else np.zeros((3, P.H, P.W), np.float32))
            if flips[j]:
                r = r[:, :, ::-1]
            rows.append(np.ascontiguousarray(r))
        return torch.as_tensor(np.stack(rows), device="cuda")

    # V2 model: probe3 parallel + prev stem channels.
    torch.manual_seed(0)
    base_model = P.build_model(torch, False)
    ck = torch.load(os.path.join(P.OUT, "parallel.pt"),
                    map_location="cuda", weights_only=False)
    base_model.load_state_dict(ck["state"])
    nn = torch.nn
    F = torch.nn.functional
    old_conv = base_model.e1[0]
    new_conv = nn.Conv2d(7, old_conv.out_channels, 3, padding=1).cuda()
    with torch.no_grad():
        new_conv.weight.zero_()
        new_conv.weight[:, :4] = old_conv.weight
        new_conv.bias.copy_(old_conv.bias)
    base_model.e1[0] = new_conv

    class V2(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.branches = base.branches

        def branch_tokens(self, bt):
            return self.base.branch_tokens(bt)

        def forward(self, bt, prev, alpha=0.3, drop=None, override=None,
                    noise=None):
            m = self.base
            toks = m.branch_tokens(bt)
            parts = []
            for bi, name in enumerate(m.branches):
                t = toks[name]
                if override is not None and name in override:
                    t = override[name]
                if drop is not None and name in drop:
                    null = m.null_tok[bi].expand_as(t)
                    dm = drop[name].float().view(-1, 1, 1)
                    t = t * (1 - dm) + null * dm
                parts.append(t)
            tokens = torch.cat(parts, dim=1)
            if noise is None:
                noise = torch.randn_like(prev) * 0.5
            prev_mixed = (1.0 - alpha) * prev + alpha * noise
            b = bt["weak"].shape[0]
            stem = torch.cat([m.coord.expand(b, -1, -1, -1),
                              bt["mask"].float(), bt["hole_small"].float(),
                              prev_mixed.float()], dim=1)
            e1 = m.e1(stem)
            e2 = m.inject2(m.e2(m.pool(e1)), tokens)
            e3 = m.inject3(m.e3(m.pool(e2)), tokens)
            e4 = m.inject4(m.e4(m.pool(e3)), tokens)
            d3 = m.injectd3(m.d3(torch.cat([m.up3(e4), e3], 1)), tokens)
            d2 = m.injectd2(m.d2(torch.cat([m.up2(d3), e2], 1)), tokens)
            d1 = m.d1(torch.cat([m.up1(d2), e1], 1))
            gen = m.gen_head(d1)
            gauss = m.gauss_head(d1)
            gauss_rgb = gauss[:, :3]
            opacity = torch.sigmoid(gauss[:, 3:4])
            scale = torch.sigmoid(gauss[:, 4:5])
            blurred = F.conv2d(gauss_rgb, m.blur_kernel, padding=2, groups=3)
            gauss_render = (1 - scale) * gauss_rgb + scale * blurred
            residual = 0.5 * gen + 0.5 * opacity * gauss_render
            planner = m.planner(e4.mean(dim=(2, 3)))
            return {"residual": residual, "gauss_rgb": gauss_rgb,
                    "opacity_logit": gauss[:, 3:4], "scale": scale,
                    "planner": planner}

    model = V2(base_model).cuda()
    print("v2 params", sum(p.numel() for p in model.parameters()),
          "branches", model.branches, flush=True)
    rng_sample = np.random.default_rng(0)
    rng_aug = np.random.default_rng(100)
    probs = np.asarray(mm["meta_num"][train_idx, 1], np.float64)
    probs = probs / probs.sum()
    schedule = []
    for _ in range(args.steps):
        pos = rng_sample.choice(n_train, size=8, p=probs)
        idx = np.array([train_idx[p] for p in pos])
        flips = rng_aug.random(8) < 0.5
        drops = rng_aug.random((4, 8)) < 0.15
        alphas = rng_aug.uniform(0.1, 0.5, size=8)
        schedule.append((idx, flips, drops, alphas))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    hist, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        if step % 10 == 1:
            P.guard()
        idx, flips, drops, alphas = schedule[step - 1]
        opt.zero_grad()
        agg = {"loss": 0.0, "l1": 0.0, "contrast": 0.0, "gap": 0.0,
               "planner": 0.0}
        for a, b in ((0, 2), (2, 4), (4, 6), (6, 8)):
            bt = P.batch_tensors(torch, mm, dino_tok, idx[a:b], flips[a:b])
            drop = {name: torch.as_tensor(drops[bi][a:b], device="cuda")
                    for bi, name in enumerate(model.branches)}
            prev = prev_resid_np(idx[a:b], flips[a:b], "normal")
            prev_sh = prev_resid_np(idx[a:b], flips[a:b], "shuffle")
            alpha = float(np.mean(alphas[a:b]))
            noise = torch.randn_like(prev) * 0.5
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(bt, prev, alpha=alpha, drop=drop, noise=noise)
            loss, parts = P.loss_fn(torch, out, bt)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_sh = model(bt, prev_sh, alpha=alpha, drop=drop,
                               noise=noise)
            l1_sh = (bt["w"] * (out_sh["residual"] - bt["y"]).abs()).mean()
            gap = l1_sh - parts["final_l1"]
            contrast = torch.relu(0.02 - gap) * 2.0
            loss = loss + contrast
            (loss / 4.0).backward()
            agg["loss"] += float(loss.detach()) / 4.0
            agg["l1"] += float(parts["final_l1"].detach()) / 4.0
            agg["contrast"] += float(contrast.detach()) / 4.0
            agg["gap"] += float(gap.detach()) / 4.0
            agg["planner"] += float(parts["planner"].detach()) / 4.0
            del bt, out, out_sh, loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == args.steps:
            row = {"step": step, "loss": round(agg["loss"], 5),
                   "l1": round(agg["l1"], 5),
                   "contrast": round(agg["contrast"], 5),
                   "gap": round(agg["gap"], 5),
                   "planner": round(agg["planner"], 5),
                   "sec": round(time.time() - t0, 1)}
            hist.append(row)
            print("v2", row, flush=True)
    train_sec = time.time() - t0
    torch.save({"state": model.state_dict(), "hist": hist},
               os.path.join(OUT, "v2.pt"))
    model.eval()

    def predict_set(idxs, prev_mode="normal", alpha=0.3,
                    drop_branches=(), shuffle_branches=(),
                    sequential=False):
        preds, prev_seq = {}, None
        hard = {i: min((j for j in idxs if j != i),
                       key=lambda j: abs(hole_ratio[j] - hole_ratio[i]))
                for i in idxs}
        with torch.no_grad():
            for s in range(0, len(idxs), 1 if sequential else 2):
                batch = idxs[s:s + (1 if sequential else 2)]
                flips = np.zeros(len(batch), bool)
                bt = P.batch_tensors(torch, mm, dino_tok, batch, flips)
                if sequential:
                    if prev_mode == "remove" or prev_seq is None:
                        prev = torch.zeros((len(batch), 3, P.H, P.W),
                                           device="cuda")
                    elif prev_mode == "shuffle":
                        prev = prev_resid_np(batch, flips, "shuffle")
                    else:
                        prev = prev_seq
                else:
                    prev = prev_resid_np(batch, flips, prev_mode)
                override = None
                if shuffle_branches:
                    bt_h = P.batch_tensors(
                        torch, mm, dino_tok, batch, flips,
                        src_idxs=[hard[int(i)] for i in batch])
                    toks_h = model.branch_tokens(bt_h)
                    override = {n: toks_h[n] for n in shuffle_branches}
                drop = None
                if drop_branches:
                    drop = {n: torch.ones(len(batch), dtype=torch.bool,
                                          device="cuda")
                            for n in drop_branches}
                torch.manual_seed(1234 + int(batch[0]))
                noise = torch.randn_like(prev) * 0.5
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(bt, prev, alpha=alpha, drop=drop,
                                override=override, noise=noise)
                resid = out["residual"].float().cpu().numpy()
                for i, r in zip(batch, resid):
                    preds[int(i)] = final_comp(mm, int(i), r)
                if sequential:
                    prev_seq = out["residual"].float().detach()
        return preds

    sys.path.insert(0, "/mnt/hdd/suhlee/o-mesh-boundary-20261228/code")
    sys.path.insert(0, os.path.expanduser("~/carla-work"))
    from geo_depth_o_boundary_color import apply_ego
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    pred_sets = {}
    for set_name, idxs, seq in (("eval15", eval_idx, False),
                                ("disp50", disp_idx, True)):
        pred_sets[set_name] = {
            "input": {i: np.asarray(mm["base"][i]).copy() for i in idxs},
            "v2": predict_set(idxs, "normal", 0.3, sequential=seq),
            "v2_remove_prev": predict_set(idxs, "remove", 0.3,
                                          sequential=seq),
            "v2_shuffle_prev": predict_set(idxs, "shuffle", 0.3,
                                           sequential=seq),
            "v2_noise0": predict_set(idxs, "normal", 0.0, sequential=seq),
            "v2_noise05": predict_set(idxs, "normal", 0.5, sequential=seq),
            "v2_all_remove": predict_set(idxs, "normal", 0.3,
                                         drop_branches=model.branches,
                                         sequential=seq),
            "v2_all_shuffle": predict_set(idxs, "normal", 0.3,
                                          shuffle_branches=model.branches,
                                          sequential=seq),
        }
        for branch in model.branches:
            pred_sets[set_name][f"v2_remove_{branch}"] = predict_set(
                idxs, "normal", 0.3, drop_branches=[branch], sequential=seq)
            pred_sets[set_name][f"v2_shuffle_{branch}"] = predict_set(
                idxs, "normal", 0.3, shuffle_branches=[branch],
                sequential=seq)

    summary = {
        "probe": "V2 previous generated frame noise-mixed input (Tesla-style temporal continuity)",
        "conditions": {
            "server": "sub2", "vram_free_start_mib": free,
            "vram_total_mib": total, "steps": args.steps, "batch": 8,
            "train_frames": n_train,
            "init": "probe3 parallel checkpoint, prev stem channels zero-init",
            "prev_train": "frozen probe3 residual of previous sampled frame in same run",
            "prev_eval15": "frozen probe3 residual of previous cached frame in same run if available else zeros",
            "prev_disp50": "sequential own previous generated residual",
            "noise_alpha_train": "uniform 0.1-0.5, noise std 0.5",
            "noise_alpha_eval": 0.3,
            "branch_dropout": 0.15,
            "contrastive": "prev shuffle hard-negative margin0.02 weight2.0",
            "supervision_render": "768x432 cache continuity",
            "composite": "feather48_a30 + Model3 ego",
            "train_sec": round(train_sec, 1),
            "prev_available": {
                "train": int(sum(prev_idx[i] >= 0 for i in train_idx)),
                "eval15": int(sum(prev_idx[i] >= 0 for i in eval_idx)),
                "disp50": int(sum(prev_idx[i] >= 0 for i in disp_idx))},
        },
        "hist": hist, "arms": {},
    }
    final_imgs = {}
    for set_name, idxs in (("eval15", eval_idx), ("disp50", disp_idx)):
        summary["arms"][set_name] = {}
        final_imgs[set_name] = {}
        for arm, preds in pred_sets[set_name].items():
            rows, imgs = [], {}
            for i in idxs:
                gt = np.asarray(mm["gt"][i])
                hole = np.asarray(mm["hole"][i])
                final = apply_ego(preds[i])
                imgs[i] = final
                rows.append(P.metrics(final, gt, hole))
            agg = P.aggregate(rows)
            if set_name == "disp50":
                gt_motion = np.mean([
                    np.abs(np.asarray(mm["gt"][idxs[k + 1]]).astype(float)
                           - np.asarray(mm["gt"][idxs[k]]).astype(float)).mean()
                    for k in range(len(idxs) - 1)])
                motion = np.mean([
                    np.abs(imgs[idxs[k + 1]].astype(float)
                           - imgs[idxs[k]].astype(float)).mean()
                    for k in range(len(idxs) - 1)])
                agg["background_motion_ratio"] = round(
                    float(motion / gt_motion), 4)
                agg["temporal_diff_mae"] = round(float(motion), 4)
                agg["gt_temporal_diff_mae"] = round(float(gt_motion), 4)
            summary["arms"][set_name][arm] = agg
            final_imgs[set_name][arm] = imgs
            print(set_name, arm, agg, flush=True)
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Media: contact sheet + GT|v2 / GT|v2_remove_prev videos.
    arms_show = ["input", "v2", "v2_remove_prev", "v2_shuffle_prev",
                 "v2_noise0", "v2_noise05"]
    rows_img = []
    for i in eval_idx[::3][:6]:
        gt = np.asarray(mm["gt"][i])
        cells = [P.label(cv2.resize(gt, (256, 144)), f"GT {pids[i]}")]
        for arm in arms_show:
            cells.append(P.label(
                cv2.resize(final_imgs["eval15"][arm][i], (256, 144)), arm))
        rows_img.append(np.concatenate(cells, axis=1))
    contact = np.concatenate(rows_img, axis=0)
    cv2.imwrite(os.path.join(OUT, "media", "contact_v2.jpg"),
                cv2.cvtColor(contact, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    for arm in ("v2", "v2_remove_prev"):
        frames_dir = os.path.join(OUT, "media", f"frames_{arm}")
        os.makedirs(frames_dir, exist_ok=True)
        for k, i in enumerate(disp_idx):
            gt = cv2.resize(np.asarray(mm["gt"][i]), (512, 288))
            res = cv2.resize(final_imgs["disp50"][arm][i], (512, 288))
            frame = np.concatenate([P.label(gt, "GT"),
                                    P.label(res, arm)], axis=1)
            cv2.imwrite(os.path.join(frames_dir, f"{k:03d}.png"),
                        cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        import subprocess
        subprocess.run([
            "ffmpeg", "-y", "-framerate", "10", "-i",
            os.path.join(frames_dir, "%03d.png"), "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            os.path.join(OUT, "media", f"gt_vs_{arm}.mp4")],
            check=True, capture_output=True)
    print(json.dumps(summary["arms"], indent=2), flush=True)
    print("V2 DONE", flush=True)


if __name__ == "__main__":
    main()
