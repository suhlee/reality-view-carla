#!/usr/bin/env python3
"""층별 토큰 중간 체크포인트(200/500스텝) 화면 평가.

깊이 오차는 학습할수록 줄지만 화면은 반점 때문에 나빠질 수 있어,
최종(1000스텝)만 보지 않고 중간 체크포인트도 같은 화면 평가로 잰다.
사용: --out <기존 out 디렉터리> --variant all12_n64
"""
import argparse, json, os, sys
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
import geo_da3_layer_token as M
import geo_da3_fisheye_token as base
from da3_depth import CAMERAS
from geo_video import _load_gt, _load_meta

SPECS = {
    "late4_n64": dict(layers=[8, 9, 10, 11], n_tokens=64, percam=False),
    "all12_n64": dict(layers=list(range(12)), n_tokens=64, percam=False),
    "all12_n16": dict(layers=list(range(12)), n_tokens=16, percam=False),
    "all12_n64_percam": dict(layers=list(range(12)), n_tokens=64,
                             percam=True),
    "all12_n64_lr1e4": dict(layers=list(range(12)), n_tokens=64,
                            percam=False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", required=True)
    args = ap.parse_args()
    print("splat warmup", base.warmup_splat_kernel(), flush=True)
    for idx in M.NEEDED:
        base.META[idx] = base.load_meta(
            os.path.join(ROOT, M.RUN, f"frame_{idx:06d}"))
        for cam in CAMERAS:
            base.RGB[(idx, cam)] = np.asarray(Image.open(os.path.join(
                ROOT, M.RUN, f"frame_{idx:06d}", f"{cam}.png"))
                .convert("RGB").resize((base.TW, base.TH), Image.BILINEAR))
    gts = [_load_gt(ROOT, M.RUN, i) for i in M.INDICES]
    metas = [_load_meta(ROOT, M.RUN, i) for i in M.INDICES]
    net = M.LayerNet()
    torch = net.torch
    spec = SPECS[args.variant]
    results = {}
    for step in (200, 500):
        path = os.path.join(args.out, f"tokens_{args.variant}_s{step}.pt")
        if not os.path.exists(path):
            print("missing", path, flush=True)
            continue
        lt = M.LayerTokens(net.blocks, spec["layers"], spec["n_tokens"],
                           spec["percam"], torch)
        state = torch.load(path)
        with torch.no_grad():
            for i, p in lt.params.items():
                p.copy_(state[str(i)].cuda())
        cache, infer_ms = M.predict_screen_layer(net)
        scales = [cache[i]["scale"] for i in M.NEEDED]
        kp, cms = M.collect(cache, 1.0, "a04")
        name = f"{args.variant}_s{step}"
        m, _ = M.evaluate(name, kp, cms, infer_ms, gts, metas,
                          "scale30_tol15", 0.5)
        m["scale_median"] = round(float(np.median(scales)), 4)
        m["scale_iqr"] = round(float(np.percentile(scales, 75)
                                     - np.percentile(scales, 25)), 4)
        results[name] = m
        lt.restore(net.blocks)
    out_path = os.path.join(args.out, f"ckpt_eval_{args.variant}.json")
    with open(out_path, "w") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print("CKPT", json.dumps({k: v["ssim_mean"]
                              for k, v in results.items()}), flush=True)


if __name__ == "__main__":
    main()
