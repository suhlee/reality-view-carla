#!/usr/bin/env python3
"""O2 queue Q12 (last): lane-constraint loss (Lee 2026-12-30 14:39 KST).

Same residual UNet + learned condition channels as Q5 cond arm, plus a
lane/edge constraint loss during training only: Sobel gradient L1 between
predicted image and GT, weighted by GT edge magnitude, so lane markings and
other long edges must stay continuous and in place. GT edges are a training
target only; inference uses no GT and no semantic labels.
Compare vs Q5 cond seed average. Gate +0.01 vs input 0.6746 eval15,
edge>=80%, disp50 no drop, primary composite feather48_a30.
"""
import json, os, sys, time
import numpy as np

ROOT = "/mnt/hdd/suhlee/o2-flux-queue-20261230"
OUT = os.path.join(ROOT, "q12_lane_loss")
os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
for p in ["/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",
          os.path.expanduser("~/carla-work"), os.path.join(ROOT, "code")]:
    sys.path.insert(0, p)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import q5_learned_condition as Q5

LAMBDA_LANE = float(os.environ.get("Q12_LAMBDA", "1.0"))


def train_lane(torch, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = Q5.load_train(True)
    model = Q5.build_model(torch, data[0][0].shape[0])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=Q5.STEPS)
    sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                           device="cuda").view(1, 1, 3, 3) / 4.0
    sobel_y = sobel_x.transpose(2, 3).contiguous()
    F = torch.nn.functional
    t0 = time.time()
    hist = []
    for step in range(1, Q5.STEPS + 1):
        if step % 200 == 1:
            Q5.guard()
        xs, ys, ws = [], [], []
        for _ in range(Q5.BS):
            x, y, mask = data[int(rng.integers(0, len(data)))]
            top = int(rng.integers(0, x.shape[1] - Q5.CROP + 1))
            left = int(rng.integers(0, x.shape[2] - Q5.CROP + 1))
            xc = x[:, top:top + Q5.CROP, left:left + Q5.CROP]
            yc = y[:, top:top + Q5.CROP, left:left + Q5.CROP]
            mc = mask[top:top + Q5.CROP, left:left + Q5.CROP]
            if rng.random() < 0.5:
                xc, yc, mc = xc[:, :, ::-1], yc[:, :, ::-1], mc[:, ::-1]
            xs.append(np.ascontiguousarray(xc))
            ys.append(np.ascontiguousarray(yc))
            ws.append(1.0 + 3.0 * mc.astype(np.float32))
        xb = torch.as_tensor(np.stack(xs), device="cuda")
        yb = torch.as_tensor(np.stack(ys), device="cuda")
        wb = torch.as_tensor(np.stack(ws), device="cuda")[:, None]
        pred = model(xb)
        loss = (wb * (pred - yb).abs()).mean() + \
            0.5 * (wb * (pred - yb) ** 2).mean()
        # lane constraint: gradient match weighted by GT edge strength
        base_gray = xb[:, :3].mean(1, keepdim=True)
        pred_gray = base_gray + pred.mean(1, keepdim=True)
        gt_gray = base_gray + yb.mean(1, keepdim=True)
        pgx = F.conv2d(pred_gray, sobel_x, padding=1)
        pgy = F.conv2d(pred_gray, sobel_y, padding=1)
        ggx = F.conv2d(gt_gray, sobel_x, padding=1)
        ggy = F.conv2d(gt_gray, sobel_y, padding=1)
        edge_w = 1.0 + 8.0 * (ggx.abs() + ggy.abs()).clamp(max=1.0)
        lane = (edge_w * ((pgx - ggx).abs() + (pgy - ggy).abs())).mean()
        loss = loss + LAMBDA_LANE * lane
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == Q5.STEPS:
            row = {"step": step, "loss": round(float(loss.detach()), 5),
                   "lane": round(float(lane.detach()), 5),
                   "sec": round(time.time() - t0, 1)}
            hist.append(row)
            print("lane", seed, row, flush=True)
    tag = f"lane_s{seed}"
    torch.save({"state": model.state_dict(), "seed": seed, "hist": hist,
                "lambda": LAMBDA_LANE}, os.path.join(OUT, f"{tag}.pt"))
    return model, tag, hist


def main():
    import torch
    Q5.guard()
    # redirect Q5 evaluate media/frames into Q12 out
    Q5.OUT = OUT
    t0 = time.time()
    models, hists = {}, {}
    for seed in (0, 1):
        model, tag, hist = train_lane(torch, seed)
        model.eval()
        models[tag] = (model, True)
        hists[tag] = hist
    summary = Q5.evaluate(torch, models)
    # evaluate() seed_avg assumes cond/ctrl tags; recompute for lane
    summary.pop("seed_avg_primary", None)
    summary["seed_avg_primary"] = {
        s: round(float(np.mean([
            summary["arms"][f"lane_s{seed}"][s]["feather48_a30"]["ssim_gt"]
            for seed in (0, 1)])), 4)
        for s in ("eval15", "disp50")}
    summary["hist"] = hists
    summary["lambda_lane"] = LAMBDA_LANE
    summary["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(summary, open(os.path.join(OUT, "summary_q12.json"), "w"),
              ensure_ascii=False, indent=1)
    print("Q12_DONE", json.dumps(summary["seed_avg_primary"]), flush=True)


if __name__ == "__main__":
    main()
