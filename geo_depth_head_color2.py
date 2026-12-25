#!/usr/bin/env python3
"""(깊이센서) 헤드 오프셋 진폭 확대+색 오프셋 (2026-12-25, 메인).

본체 다양화1200(SSIM 0.6177, 오프셋 진폭 0.15m) 기준 쌍 비교.
팔: rule / div1200_prev(기존 가중치) / amp030 / amp045 /
    amp015_color / amp030_color. 전부 같은 학습 풀 546장·1200스텝.
색 오프셋은 출력 3축 추가, col_logit에 tanh*0.5 가산.
게이트 Δ+0.01·엣지80%·커버리지0.85, Town15 미학습 유지.
"""
import json, os, statistics, sys, time
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
import geo_depth_head as H
import geo_depth_head_div as DIV
from geo_depth_common import DISP, EVAL15, aggregate, make_media, save_summary
from geo_gaussian_head2 import DinoFeaturizer, Head2
from geo_3dgs_render import gt_camera
from geo_ego_separated import ego_pixel_mask
from geo_gaussian_ceiling import grad_loss, render_torch
TW, TH = 512, 288

OUT = "/mnt/data/geo-head-color2-out"
IMG = os.path.join(OUT, "img")
H.IMG = IMG
PREV = "/mnt/data/geo-head-div-out/head_div1200.pt"


class HeadC(Head2):
    def __init__(self, torch, in_dim, offset_amp=0.15, color=False,
                 color_amp=0.5):
        super().__init__(torch, in_dim, offset=True,
                         offset_amp=offset_amp)
        self.color, self.color_amp = color, color_amp
        if color:
            out = 8
            self.net[-1] = torch.nn.Linear(128, out).cuda()
            with torch.no_grad():
                self.net[-1].weight.zero_(); self.net[-1].bias.zero_()

    def apply(self, gs, feat):
        d = super().apply(gs, feat)
        if self.color:
            gs.col_logit = gs.col_logit0 + \
                self.torch.tanh(d[:, 5:8]) * self.color_amp
        return d


_orig_hg = H.head_gaussians


def head_gaussians_c(item, stage, head, torch):
    g = _orig_hg(item, stage, head, torch)
    if head is not None and getattr(head, "color", False):
        gs, feat = H.make_gs(item, stage, torch)
        with torch.no_grad():
            head.apply(gs, feat)
            g["colors"] = torch.sigmoid(
                gs.col_logit).detach().cpu().numpy().astype(np.float32)
        del gs, feat
        torch.cuda.empty_cache()
    return g


H.head_gaussians = head_gaussians_c


def train_c(head, data, steps, torch, lr=1e-3, edge_w=2.0):
    opt = torch.optim.Adam(head.net.parameters(), lr=lr)
    viewmat, k = gt_camera(TW, TH)
    vm = torch.tensor(viewmat[None], device="cuda")
    kk = torch.tensor(k[None], device="cuda")
    mask = torch.tensor((~ego_pixel_mask(TW, TH)).astype(np.float32),
                        device="cuda")[None]
    rng = np.random.default_rng(0)
    losses = []
    for step in range(1, steps + 1):
        item = data[rng.integers(len(data))]
        gs, feat = H.make_gs(item, "offset", torch)
        d = head.apply(gs, feat)
        rgb, alpha = render_torch(gs, vm, kk, TW, TH)
        tgt = torch.tensor(
            np.asarray(Image.fromarray(item["gt"]).resize((TW, TH)))
            .astype(np.float32) / 255.0, device="cuda")[None]
        l1 = ((rgb - tgt).abs().mean(-1) * mask).sum() / mask.sum()
        l_alpha = ((1.0 - alpha) * mask).sum() / mask.sum()
        loss = l1 + edge_w * grad_loss(rgb, tgt, mask) + 0.05 * l_alpha
        loss = loss + 0.01 * (torch.tanh(d[:, 2:5]) ** 2).mean()
        if head.color:
            loss = loss + 0.01 * (torch.tanh(d[:, 5:8]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward(); opt.step()
        losses.append(float(loss.detach()))
        if step % 200 == 0:
            print("step", step, round(statistics.mean(losses[-100:]), 5),
                  flush=True)
        del gs, feat, rgb, alpha
        torch.cuda.empty_cache()
    return losses


def main():
    os.makedirs(IMG, exist_ok=True)
    import torch
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    train_list, val_list, per_run = DIV.train_frames()
    print("per_run", per_run, "train", len(train_list),
          "val", len(val_list), flush=True)
    dino = DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    if dino.ok:
        dino.fit_pca_from_runs(
            "b-depth-data/town10_sunset",
            [i for r, i in train_list[:20] if r == "town10_sunset"])
    t0 = time.time()
    train_data = H.collect(train_list, dino, "train")
    val_data = H.collect(val_list, dino, "val")
    eval_data = H.collect(EVAL15, dino, "eval15")
    disp_data = H.collect(DISP, dino, "disp50")
    print("collect sec", round(time.time() - t0, 1), flush=True)

    heads = {"rule": ("data", None)}
    prev = Head2(torch, 32, offset=True)
    prev.net.load_state_dict(torch.load(PREV)); prev.net.eval()
    heads["div1200_prev"] = ("offset", prev)
    summary = {"train_frames": len(train_data),
               "val_frames": len(val_data), "per_run": per_run,
               "dino_used": bool(dino.ok), "loss": {}}
    # existing color0.5 weight as paired control
    prev_c = HeadC(torch, 32, offset_amp=0.15, color=True, color_amp=0.5)
    prev_c.net.load_state_dict(torch.load("/mnt/data/geo-head-offset-out/amp015_color.pt")); prev_c.net.eval()
    heads["color05_prev"] = ("offset", prev_c)
    arms = [("color025", 0.25, 2.0), ("color05_edge4", 0.5, 4.0),
            ("color025_edge4", 0.25, 4.0)]
    for arm, camp, edge_w in arms:
        amp, color = 0.15, True
        torch.manual_seed(0)
        head = HeadC(torch, 32, offset_amp=amp, color=color, color_amp=camp)
        t0 = time.time()
        losses = train_c(head, train_data, 1200, torch, edge_w=edge_w)
        summary["loss"][arm] = {
            "steps": 1200, "offset_amp": amp, "color": color, "color_amp": camp, "edge_w": edge_w,
            "first100": round(statistics.mean(losses[:100]), 5),
            "last100": round(statistics.mean(losses[-100:]), 5),
            "train_sec": round(time.time() - t0, 1)}
        torch.save(head.net.state_dict(), os.path.join(OUT, f"{arm}.pt"))
        heads[arm] = ("offset", head)
        print("trained", arm, summary["loss"][arm], flush=True)
    for name, items, save in (("val", val_data, False),
                              ("eval15", eval_data, True),
                              ("disp50", disp_data, True)):
        rows = H.evaluate(items, heads, torch, save_img=save)
        summary[name] = aggregate(rows)
        summary[name + "_rows"] = rows
        print(name, summary[name]["arms"], "delta",
              summary[name].get("delta_vs_rule"), "gate",
              summary[name].get("gate"), flush=True)
        save_summary(OUT, {**summary, "partial": name})
    for arm in heads:
        if arm != "rule":
            print("media", arm, make_media(OUT, arm, IMG), flush=True)
    save_summary(OUT, summary)
    print("DONE head-color2", flush=True)


if __name__ == "__main__":
    main()
