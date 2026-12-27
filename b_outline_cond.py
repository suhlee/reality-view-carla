#!/usr/bin/env python3
"""(깊이센서) 메인 B안 깊이 윤곽/의미 윤곽 조건 데이터셋 생성.

정의는 서브2 B안 보강(sdxl_b_boost.py prep-conds)과 동일하게 맞춘다:
- depth(깊이 윤곽): BEV 셀 높이 차>0.4m 또는 log거리 차>0.3인 경계
  + 관측 경계, 1셀 팽창. 입력은 깊이센서 투영 BEV(bev_extra)뿐.
- semantic(의미 윤곽): DINO 특징 kmeans8 의사라벨 경계, 1셀 팽창.
  시맨틱 GT 입력 없음(깊이센서 모드 규칙).
원본 b-depth-dataset-depth의 bev/gt는 symlink, canny 경로만 새 조건으로
교체한 manifest를 쓴다(condcolor와 같은 방식). 서버(메인) 실행 전제.
"""
import argparse, json, os
import numpy as np
from PIL import Image

BEV_N = 120
INFER_RES = (768, 432)

def edge_from_label(label, valid):
    e = np.zeros(label.shape, dtype=bool)
    d = (label[:, 1:] != label[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    e[:, 1:] |= d; e[:, :-1] |= d
    d = (label[1:] != label[:-1]) & valid[1:] & valid[:-1]
    e[1:] |= d; e[:-1] |= d
    return e

def dilate1(e):
    out = e.copy()
    out[1:] |= e[:-1]; out[:-1] |= e[1:]
    out[:, 1:] |= e[:, :-1]; out[:, :-1] |= e[:, 1:]
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["depth", "semantic"], required=True)
    ap.add_argument("--dataset", default=os.path.expanduser(
        "~/carla-work/b-depth-dataset-depth"))
    ap.add_argument("--prep", default="/mnt/data/c-direct-prep")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kmeans-k", type=int, default=8)
    args = ap.parse_args()

    manifest = json.load(open(os.path.join(args.dataset, "manifest.json")))
    pairs = manifest["pairs"]; n = len(pairs)
    meta = json.load(open(os.path.join(args.prep, "prep_meta.json")))
    meta_ids = [p["id"] for p in meta["pairs"]]
    assert meta_ids == [p["id"] for p in pairs], \
        "prep_meta pair order != dataset manifest order"
    extra = np.memmap(os.path.join(args.prep, "bev_extra.f16"),
                      dtype=np.float16, mode="r", shape=(n, BEV_N, BEV_N, 3))

    centers = mu = sd = None
    feats = weight = None
    if args.arm == "semantic":
        feats = np.memmap(os.path.join(args.prep, "bev_feat.f16"),
                          dtype=np.float16, mode="r",
                          shape=(n, BEV_N, BEV_N, 64))
        weight = np.memmap(os.path.join(args.prep, "bev_weight.f16"),
                           dtype=np.float16, mode="r", shape=(n, BEV_N, BEV_N))
        rng = np.random.default_rng(0)
        samples = []
        for i, p in enumerate(pairs):
            if p["split"] != "train":
                continue
            w = np.asarray(weight[i], dtype=np.float32)
            f = np.asarray(feats[i], dtype=np.float32).reshape(-1, 64)
            idx = np.where(w.ravel() > 0.01)[0]
            if len(idx) > 800:
                idx = rng.choice(idx, 800, replace=False)
            samples.append(f[idx])
        X = np.concatenate(samples, axis=0)
        mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
        Xn = (X - mu) / sd
        K = args.kmeans_k
        centers = Xn[rng.choice(len(Xn), K, replace=False)].copy()
        for it in range(30):
            d = ((Xn[:, None, :] - centers[None]) ** 2).sum(axis=-1)
            lab = d.argmin(axis=1)
            new = centers.copy()
            for k in range(K):
                if (lab == k).any():
                    new[k] = Xn[lab == k].mean(axis=0)
            shift = np.abs(new - centers).max(); centers = new
            print(f"kmeans iter {it} shift {shift:.5f} sizes "
                  f"{np.bincount(lab, minlength=K).tolist()}", flush=True)
            if shift < 1e-4:
                break

    src_abs = os.path.abspath(args.dataset)
    kind = f"cond{args.arm}"
    os.makedirs(args.out, exist_ok=True)
    for split in sorted({p["split"] for p in pairs}):
        os.makedirs(os.path.join(args.out, split, kind), exist_ok=True)
        for k in ("bev", "gt"):
            link = os.path.join(args.out, split, k)
            if os.path.islink(link):
                os.unlink(link)
            if not os.path.exists(link):
                os.symlink(os.path.join(src_abs, split, k), link)

    densities = []
    for i, p in enumerate(pairs):
        if args.arm == "depth":
            ex = np.asarray(extra[i], dtype=np.float32)
            height, logrng, seen = ex[..., 0], ex[..., 1], ex[..., 2] > 0.5
            e = np.zeros((BEV_N, BEV_N), dtype=bool)
            for a, b, sl_a, sl_b in (
                    (height[:, 1:], height[:, :-1],
                     (slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                    (height[1:], height[:-1],
                     (slice(1, None), slice(None)), (slice(None, -1), slice(None)))):
                dh = np.abs(a - b)
                dl = np.abs(logrng[sl_a] - logrng[sl_b])
                both = seen[sl_a] & seen[sl_b]
                d = both & ((dh > 0.4) | (dl > 0.3))
                e[sl_a] |= d; e[sl_b] |= d
            e |= edge_from_label(seen.astype(np.int32), np.ones_like(seen))
            e = dilate1(e)
        else:
            w = np.asarray(weight[i], dtype=np.float32)
            f = (np.asarray(feats[i], dtype=np.float32).reshape(-1, 64)
                 - mu) / sd
            lab = np.empty(len(f), dtype=np.int32)
            for s in range(0, len(f), 4096):
                d = ((f[s:s + 4096, None, :] - centers[None]) ** 2).sum(axis=-1)
                lab[s:s + 4096] = d.argmin(axis=1)
            lab = lab.reshape(BEV_N, BEV_N)
            e = dilate1(edge_from_label(lab, w > 0.01))
        densities.append(float(e.mean()))
        img = Image.fromarray((e * 255).astype(np.uint8)).convert("RGB")
        img = img.resize(INFER_RES, Image.NEAREST)
        rel = os.path.join(p["split"], kind, os.path.basename(p["canny"]))
        img.save(os.path.join(args.out, rel))
        p["canny"] = rel
        if i % 100 == 0:
            print(f"{kind} {i}/{n}", flush=True)

    manifest["condition"] = {
        "kind": ("bev_height_logrange_boundary_plus_seen_boundary"
                 if args.arm == "depth"
                 else "dino_kmeans8_pseudo_label_boundary_no_semantic_gt"),
        "source_dataset": os.path.basename(src_abs),
        "prep": args.prep,
        "edge_density_mean": round(float(np.mean(densities)), 4)}
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps({"pairs": n, "out": args.out, "arm": args.arm,
                      "edge_density_mean":
                      round(float(np.mean(densities)), 4)}))

if __name__ == "__main__":
    main()
