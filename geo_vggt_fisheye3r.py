#!/usr/bin/env python3
"""VGGT+Fisheye3R 격리 실험 (2026-12-21, Lee 결정).

기하 재투영 안은 대안으로 남겨두고, 깊이 소스만 DA3(가상 핀홀
전개)에서 VGGT+Fisheye3R(어안 직접 입력)로 바꿔 같은 주간
구간·누적 간격4·cross_mean·scale30_tol15 렌더로 비교한다.

- VGGT: 사진 여러 장에서 카메라·깊이·점구름을 한 번에 뽑는
  1B 모델. 원래 체크포인트는 비상업용이라 개인 연구 격리
  실험에만 쓰고 가중치를 GitHub에 올리지 않는다.
- Fisheye3R: 동결된 VGGT에 캘리브레이션 토큰(작은 학습
  파라미터)을 붙여 어안 입력을 직접 받게 적응시키는 방법.
- VGGT 깊이는 미터 단위가 아니라 장면마다 임의 스케일이라,
  지면 앵커(아래 광선이 지면과 만나는 거리와 예측 비율의
  가장 밀집한 구간)로 프레임당 배율 1개를 맞춰 미터로 바꾼다.
- 깊이 지도는 입력 픽셀에 대응하므로, 예측 광선 깊이를 우리
  어안 광선 방향에 그대로 얹어 점구름을 만든다.
"""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from da3_depth import CAMERAS, FOV_DEG, RIG, ground_range
from da3_multiview import TARGET_H, TARGET_W
from geo_flicker import label_frame
from geo_night_gap import render_sequence, sequence_metrics
from geo_nosem import (DEFAULT_TEMPORAL_OFFSETS, PointCacheGpu,
                       warmup_splat_kernel)
from geo_video import _load_gt, _load_meta, is_keyframe


class LoRALinear:
    pass

def inject_lora(model, rank=8, alpha=16.0):
    """Camera3R 방식 재현: 동결 본체 aggregator Linear에
    어안 전문가 LoRA를 붙인다. 공식 저장소가 비공개(404)라
    논문 방식(rank 적응 전문가)을 우리 구현으로 재현한다."""
    import torch
    import torch.nn as nn
    class LoRA(nn.Module):
        def __init__(self, base):
            super().__init__(); self.base=base
            self.A=nn.Parameter(torch.randn(rank, base.in_features)*0.01)
            self.B=nn.Parameter(torch.zeros(base.out_features, rank))
            self.scale=alpha/rank
        def forward(self,x):
            return self.base(x)+(x@self.A.t()@self.B.t())*self.scale
    targets=[]
    for name,mod in list(model.named_modules()):
        if 'aggregator' in name and ('frame_blocks' in name or 'global_blocks' in name):
            for child_name,child in list(mod.named_children()):
                if isinstance(child,nn.Linear) and child_name in ('qkv','proj','fc1','fc2'):
                    targets.append((mod,child_name,child))
    for parent,name,child in targets:
        lora=LoRA(child).to(child.weight.device, child.weight.dtype)
        setattr(parent,name,lora)
    return len(targets)

def ground_scale(preds, ground_ts):
    """지면 앵커로 프레임 공통 배율을 추정한다.

    preds/ground_ts: 카메라별 (H,W) 배열 목록. 지면 픽셀은
    배율*pred ~= ground_t라 log(ground_t/pred)가 한 값 근처에
    몰린다. 가장 밀집한 0.2폭 구간의 중앙값을 배율로 쓴다.
    반환 (배율, 앵커 비율).
    """
    logs = []
    total = 0
    for pred, gt in zip(preds, ground_ts):
        valid = (np.isfinite(pred) & np.isfinite(gt) & (pred > 0)
                 & (gt > 2) & (gt < 25))
        total += valid.size
        logs.append(np.log(gt[valid] / pred[valid]))
    logs = np.concatenate(logs) if logs else np.zeros(0)
    if len(logs) < 100:
        return 1.0, 0.0
    hist, edges = np.histogram(logs, bins=120, range=(-3.0, 3.0))
    threshold = max(0.3 * hist.max(), 5)
    first = int(np.argmax(hist >= threshold))
    lo = edges[first]
    in_peak = logs[(logs >= lo) & (logs < lo + 0.2)]
    center = float(np.median(in_peak))
    anchor_frac = float(np.mean(np.abs(logs - center) < 0.35)
                        * len(logs) / max(total, 1))
    return math.exp(center), anchor_frac


class VggtFisheye3rDepth:
    """frame_points_mode가 기대하는 깊이 소스 인터페이스."""

    def __init__(self, fisheye3r_dir, model_dir, width=518,
                 height=294, depth_correction="cross_mean",
                 use_fisheye3r=True, calib_file=None, lora_file=None):
        self.anchor_mode = "geo"
        self.night = False
        self.night_tone = "identity"
        self.fused = "cpu"
        self.fused_batched = False
        self.cross_gpu = False
        self.eval_gt = False
        self.rig = RIG
        self.fisheye_fov_deg = FOV_DEG
        self.depth_correction = depth_correction
        self._depth_correction_ms = []
        self._depth_correction_events = []
        self._depth_correction_frac = []
        self._depth_correction_fallback = None
        self._rgb_small_cache = {}
        self._cache = {}
        self.width, self.height = width, height
        self.infer_ms = []
        self.scales = []
        self.peak_mib = 0

        sys.path.insert(0, fisheye3r_dir)
        import torch
        self.torch = torch
        assert torch.cuda.is_available(), "CUDA 필요"
        from inference import load_model
        t0 = time.perf_counter()
        self.model, self.cfg = load_model(
            "vggt", model_dir, torch.device("cuda"))
        # 안 쓰는 점구름·추적 헤드(97M)를 내려 8GiB 메모리를 확보.
        del self.model.model.point_head
        del self.model.model.track_head
        torch.cuda.empty_cache()
        # 래퍼 내부 autocast(bf16)는 가중치 사본 캐시 약1.8GB를
        # 만들어 8GiB에서 OOM이라 fp32로 둔다.
        self.model.dtype = torch.float32
        if calib_file:
            import torch as _t
            ckpt=_t.load(calib_file,map_location='cuda',weights_only=True)
            self.model.calib_tokens.load_state_dict({k.removeprefix('calib_tokens.'):v for k,v in ckpt.items()},strict=True)
        if lora_file:
            inject_lora(self.model)
            ckpt=torch.load(lora_file,map_location='cuda',weights_only=True)
            missing=self.model.load_state_dict(ckpt,strict=False)
            print('lora loaded',len(ckpt),'missing',len(missing.missing_keys),'unexpected',missing.unexpected_keys,flush=True)
        if not use_fisheye3r:
            # 토큰을 끈 대조: 카메라 모델을 핀홀로 넘긴다.
            self.model.calib_tokens = None
        self.use_fisheye3r = use_fisheye3r
        self.load_s = round(time.perf_counter() - t0, 1)
        self._ground = {name: ground_range(name, TARGET_W,
                                           TARGET_H)[0]
                        for name in CAMERAS}

    def depth_correction_status(self):
        ms = self._depth_correction_ms
        return {"mode": self.depth_correction,
                "fallback_reason": self._depth_correction_fallback,
                "frames": len(ms),
                "ms_per_frame_median": (
                    round(float(np.median(ms)), 1) if ms else None)}

    def preload_frame(self, frame_dir):
        if frame_dir in self._cache:
            return
        torch = self.torch
        import torch.nn.functional as F
        views = []
        for name in CAMERAS:
            img = Image.open(os.path.join(
                frame_dir, f"{name}.png")).convert("RGB")
            small = np.asarray(img.resize(
                (TARGET_W, TARGET_H), Image.BILINEAR))
            self._rgb_small_cache[(frame_dir, name)] = small
            resized = img.resize((self.width, self.height),
                                 Image.BILINEAR)
            arr = np.asarray(resized).astype(np.float32) / 255.0
            tensor = torch.from_numpy(
                arr.transpose(2, 0, 1))[None].cuda()
            views.append({
                "img": tensor,
                "data_norm_type": ["identity"],
                "camera_model": [
                    "OPENCV_FISHEYE" if self.use_fisheye3r
                    else "PINHOLE"],
            })
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        # autocast는 bf16 가중치 사본 캐시로 8GiB에서 OOM이라 끈다.
        with torch.no_grad():
            preds = self.model(views,
                               memory_efficient_inference=True)
        torch.cuda.synchronize()
        self.infer_ms.append((time.perf_counter() - t0) * 1000)
        self.peak_mib = max(
            self.peak_mib,
            torch.cuda.max_memory_allocated() // (1024 * 1024))
        raw = []
        for pred in preds:
            depth = pred["depth_along_ray"][0, :, :, 0].float()
            depth = F.interpolate(
                depth[None, None], size=(TARGET_H, TARGET_W),
                mode="bilinear", align_corners=False)[0, 0]
            raw.append(depth.cpu().numpy())
        scale, anchor_frac = ground_scale(
            raw, [self._ground[name] for name in CAMERAS])
        self.scales.append(scale)
        self._cache[frame_dir] = {
            name: (raw[i] * scale).astype(np.float32)
            for i, name in enumerate(CAMERAS)}
        self._cache[frame_dir]["_anchor_frac"] = anchor_frac

    def fused_depth(self, frame_dir, name):
        self.preload_frame(frame_dir)
        depth = self._cache[frame_dir][name]
        stats = {"anchor_frac_mean":
                 self._cache[frame_dir]["_anchor_frac"],
                 "gt_all": None}
        return depth, stats

    def evict_frame(self, frame_dir):
        removed = int(self._cache.pop(frame_dir, None) is not None)
        for name in CAMERAS:
            self._rgb_small_cache.pop((frame_dir, name), None)
        return removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=os.path.expanduser(
        "~/carla-work"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--fisheye3r-dir", default=os.path.expanduser(
        "~/carla-work/vggt-fisheye3r-exp/fisheye3r"))
    ap.add_argument("--model-dir", default=os.path.expanduser(
        "~/carla-work/vggt-fisheye3r-exp/model/vggt"))
    ap.add_argument("--run", default="geo-night-ped-data/town10_day")
    ap.add_argument("--segment", default="20:118:2")
    ap.add_argument("--width", type=int, default=518)
    ap.add_argument("--height", type=int, default=294)
    ap.add_argument("--media", type=int, default=1)
    ap.add_argument("--no-fisheye3r", type=int, default=0)
    ap.add_argument("--calib-file", default=None)
    ap.add_argument("--lora-file", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    start, end, stride = (int(v) for v in args.segment.split(":"))
    indices = list(range(start, end + 1, stride))
    gts = [_load_gt(args.data_root, args.run, i) for i in indices]
    metas = [_load_meta(args.data_root, args.run, i)
             for i in indices]
    print("splat warmup", warmup_splat_kernel(), flush=True)
    depth_src = VggtFisheye3rDepth(
        args.fisheye3r_dir, args.model_dir, args.width,
        args.height, use_fisheye3r=not args.no_fisheye3r, calib_file=args.calib_file, lora_file=args.lora_file)
    print("model load s", depth_src.load_s, flush=True)
    # 첫 프레임은 워밍업으로 따로 재고 본 구간에서 제외한다.
    warm_dir = os.path.join(args.data_root, args.run,
                            f"frame_{indices[0]:06d}")
    depth_src.preload_frame(warm_dir)
    warm_ms = depth_src.infer_ms.pop()
    depth_src.evict_frame(warm_dir)

    cache = PointCacheGpu(depth_src)
    key_points, collect_ms = [], []
    for n, index in enumerate(indices):
        if not is_keyframe(n, len(indices)):
            continue
        t0 = time.perf_counter()
        points, colors = cache.collect_gpu(
            args.data_root, args.run, index,
            offsets=DEFAULT_TEMPORAL_OFFSETS)
        collect_ms.append((time.perf_counter() - t0) * 1000)
        key_points.append((points, colors))
        print("keyframe", index, round(collect_ms[-1]), "ms",
              flush=True)
    cache.clear()
    imgs, coverages, render_ms, f1s = render_sequence(
        key_points, indices, gts, metas, ego=1.0)
    key_ms = [c + r for c, r in zip(collect_ms, render_ms)]
    metrics = sequence_metrics(imgs, gts, coverages, key_ms)
    metrics.pop("rows", None)
    summary = {
        "run": args.run, "segment": args.segment,
        "input_size": [args.width, args.height],
        "use_fisheye3r": not args.no_fisheye3r,
        "offsets": list(DEFAULT_TEMPORAL_OFFSETS),
        "display_frames": len(indices),
        "keyframes": len(collect_ms),
        "model_load_s": depth_src.load_s,
        "warmup_infer_ms": round(warm_ms, 1),
        "infer_ms_median": round(
            statistics.median(depth_src.infer_ms), 1),
        "infer_ms_mean": round(
            statistics.mean(depth_src.infer_ms), 1),
        "new_frames_processed": len(depth_src.infer_ms),
        "scale_median": round(
            float(np.median(depth_src.scales)), 4),
        "scale_min": round(float(np.min(depth_src.scales)), 4),
        "scale_max": round(float(np.max(depth_src.scales)), 4),
        "peak_vram_mib": int(depth_src.peak_mib),
        "keyframe_median_ms": round(
            statistics.median(key_ms), 1),
        "keyframe_steady_median_ms": round(
            statistics.median(key_ms[1:]), 1),
        "collect_steady_median_ms": round(
            statistics.median(collect_ms[1:]), 1),
        "render_steady_median_ms": round(
            statistics.median(render_ms[1:]), 1),
        "metrics": metrics,
        "edge_f1_key_mean": round(float(np.mean(f1s)), 4),
        "depth_correction_status":
            depth_src.depth_correction_status(),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if args.media:
        seg_dir = os.path.join(args.out, "frames")
        os.makedirs(seg_dir, exist_ok=True)
        for n, (img, gt) in enumerate(zip(imgs, gts)):
            Image.fromarray(label_frame(
                gt, img, f"camera3r-lora frame {indices[n]}",
                smoothing="slerp2_ema05")).save(
                os.path.join(seg_dir, f"frame_{n:04d}.png"))
        mid = len(indices) // 2
        Image.fromarray(label_frame(
            gts[mid], imgs[mid],
            f"camera3r-lora SSIM {metrics['ssim_mean']}",
            smoothing="slerp2_ema05")).save(
            os.path.join(args.out, "contact_sheet.jpg"),
            quality=88)
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", "10",
             "-i", os.path.join(seg_dir, "frame_%04d.png"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-crf", "18",
             os.path.join(args.out, "gt_vs_vggt.mp4")],
            check=True, capture_output=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
