#!/usr/bin/env python3
"""서브2 재실행 ① DA3+가우시안 헤드 최고안 (메인 0.6041).
저장된 head_exp2400_amp025_reg003 가중치로 평가만 재실행한다(재학습 아님).
조건은 geo_sidecar_rescue.py gaussian 부분과 동일: town10_day 표시 50장,
키프레임 26장, 현재 프레임만, 자차 분리, slerp2+ema0.5,
DINO PCA는 town15_clear 0,25,...,500 프레임에서 맞춤.
"""
import json, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image
ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
from geo_flicker import label_frame
from geo_gaussian_ceiling import INDICES, KEYS, evaluate_sequence, render_gt_view
import geo_gaussian_head2 as head2
from geo_nosem import warmup_splat_kernel
from geo_video import _load_gt, _load_meta

RUN = "geo-night-ped-data/town10_day"
OUT = os.path.expanduser("~/carla-work/sub2-best1-out")

def main():
    os.makedirs(OUT, exist_ok=True)
    import torch
    from geo_nosem import PointCacheGpu
    from geo_sdxl_combo import make_depth_src
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          torch.cuda.get_device_name(0), flush=True)
    print("warmup", warmup_splat_kernel(), flush=True)
    class A:
        da3_model = os.path.expanduser("~/carla-work/da3-weights/DA3-BASE")
        model = "da3"; lora_file = ""
    t0 = time.perf_counter()
    cache = PointCacheGpu(make_depth_src("da3", A()))
    print("da3 load s", round(time.perf_counter()-t0,1), flush=True)
    dino = head2.DinoFeaturizer(os.path.expanduser(
        "~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    assert dino.ok, "dino weights missing"
    dino.fit_pca_from_runs("geo-nosem-data/town15_clear",
                           list(range(0, 501, 25)))
    gts = [_load_gt(ROOT, RUN, i) for i in INDICES]
    metas = [_load_meta(ROOT, RUN, i) for i in INDICES]
    t0 = time.perf_counter()
    eval_data = head2.collect(cache, RUN, KEYS, dino)
    collect_s = time.perf_counter()-t0
    print("collect eval", len(eval_data), "s", round(collect_s,1),
          "ms/key", round(collect_s*1000/len(eval_data),1), flush=True)
    cache.clear(); torch.cuda.empty_cache()
    head = head2.Head2(torch, head2.FEAT_DIMS["offset"], offset=True,
                       offset_amp=0.25)
    head.net.load_state_dict(torch.load(os.path.expanduser(
        "~/carla-work/sidecar-rescue-out/head_exp2400_amp025_reg003.pt"),
        map_location="cuda"))
    summary = {"collect_ms_per_key": round(collect_s*1000/len(eval_data),1),
               "variants": {}}
    images = {}
    for name, h in [("gs_rule_cur", None),
                    ("head_exp2400_amp025_reg003", head)]:
        renders, ms = [], []
        for item in eval_data:
            t0 = time.perf_counter()
            gs, feat = head2.make_gs(item, "offset", dino, torch)
            if h is not None:
                with torch.no_grad():
                    h.apply(gs, feat)
            renders.append(render_gt_view(gs, torch))
            torch.cuda.synchronize()
            ms.append((time.perf_counter()-t0)*1000)
            del gs, feat; torch.cuda.empty_cache()
        m, imgs = evaluate_sequence(name, renders, gts, metas, ms)
        m["render_median_ms"] = round(statistics.median(ms),1)
        summary["variants"][name] = m; images[name] = imgs
        json.dump(summary, open(os.path.join(OUT,"summary.json"),"w"),
                  ensure_ascii=False, indent=2)
    mid = len(INDICES)//2
    rows = [label_frame(gts[mid], images[n][mid],
            f"sub2 {n} SSIM {summary['variants'][n]['ssim_mean']}",
            smoothing="ego_separated") for n in images]
    Image.fromarray(np.vstack(rows)).save(
        os.path.join(OUT,"contact_sheet.jpg"), quality=88)
    seg = os.path.join(OUT,"frames_best"); os.makedirs(seg, exist_ok=True)
    best = "head_exp2400_amp025_reg003"
    for n,(img,gt) in enumerate(zip(images[best],gts)):
        Image.fromarray(label_frame(gt,img,
            f"sub2 da3+gaussian-head frame {INDICES[n]}",
            smoothing="ego_separated")).save(
            os.path.join(seg,f"frame_{n:04d}.png"))
    if subprocess.run(["which","ffmpeg"],capture_output=True).returncode==0:
        subprocess.run(["ffmpeg","-y","-framerate","10","-i",
            os.path.join(seg,"frame_%04d.png"),"-c:v","libx264",
            "-pix_fmt","yuv420p","-crf","18",
            os.path.join(OUT,"gt_vs_head_best.mp4")],
            check=True,capture_output=True)
    print("SUMMARY", json.dumps(summary,ensure_ascii=False), flush=True)
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
