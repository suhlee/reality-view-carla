#!/usr/bin/env python3
"""T안 0단계 데이터 감사: 아틀라스 투영 입력의 존재·완전성 확인 (읽기 전용)."""
import json
import os
import time
from collections import Counter
from pathlib import Path

ROOT = Path("/mnt/data/suhlee/t-3d-space-20261230")
DATA = Path("/mnt/data/suhlee/g-plan-20261227/b-depth-data-rgb1920-depth1920")
REQUIRED = [
    "front.png", "rear.png", "left.png", "right.png",
    "front_depth.png", "rear_depth.png", "left_depth.png", "right_depth.png",
    "gt.png", "meta.json",
]


def image_size(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            return list(im.size), im.mode
    except Exception as exc:
        return None, f"error:{type(exc).__name__}:{exc}"


def main():
    started = time.time()
    runs = []
    totals = Counter()
    meta_key_sets = Counter()
    sample_meta = None
    sample_sizes = {}
    for run in sorted(p for p in DATA.iterdir() if p.is_dir()):
        frames = sorted(p for p in run.iterdir() if p.is_dir() and p.name.startswith("frame_"))
        missing = Counter()
        complete = 0
        meta_errors = 0
        for frame in frames:
            absent = [name for name in REQUIRED if not (frame / name).is_file()]
            missing.update(absent)
            if not absent:
                complete += 1
            meta_path = frame / "meta.json"
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text())
                    if isinstance(meta, dict):
                        meta_key_sets[tuple(sorted(meta.keys()))] += 1
                        if sample_meta is None:
                            sample_meta = {"run": run.name, "frame": frame.name, "meta": meta}
                    else:
                        meta_errors += 1
                except Exception:
                    meta_errors += 1
            if not sample_sizes and complete:
                for name in REQUIRED:
                    if name.endswith(".png"):
                        size, mode = image_size(frame / name)
                        sample_sizes[name] = {"size": size, "mode": mode}
        runs.append({
            "run": run.name,
            "frames": len(frames),
            "complete_frames": complete,
            "missing": dict(missing),
            "meta_errors": meta_errors,
            "first_frame": frames[0].name if frames else None,
            "last_frame": frames[-1].name if frames else None,
        })
        totals["runs"] += 1
        totals["frames"] += len(frames)
        totals["complete_frames"] += complete
        totals["meta_errors"] += meta_errors
        print(f"{run.name}: frames={len(frames)} complete={complete} missing={dict(missing)}", flush=True)

    result = {
        "stage": "T stage0 data audit",
        "created_unix": time.time(),
        "elapsed_sec": time.time() - started,
        "data_root": str(DATA),
        "required_files": REQUIRED,
        "totals": dict(totals),
        "runs": runs,
        "sample_image_sizes": sample_sizes,
        "meta_key_sets": [
            {"keys": list(keys), "count": count}
            for keys, count in meta_key_sets.most_common()
        ],
        "sample_meta": sample_meta,
        "atlas_candidates": [
            {"range_m": [-15, 15], "resolution": 512, "cell_cm": 3000 / 512},
            {"range_m": [-15, 15], "resolution": 768, "cell_cm": 3000 / 768},
        ],
        "stage1_ready": totals["complete_frames"] > 0 and totals["meta_errors"] == 0,
        "notes": [
            "Semantic GT is not required or read by this audit.",
            "Stage 1 still needs projection/oracle implementation and evaluation-frame mapping verification.",
        ],
    }
    out = ROOT / "stage0_audit.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    md = ROOT / "stage0_audit.md"
    md.write_text(
        "# T안 0단계 데이터 감사\n\n"
        f"- 데이터: `{DATA}`\n"
        f"- 런: {totals['runs']}개\n"
        f"- 프레임: {totals['frames']}개, 필수 10파일 완전 프레임 {totals['complete_frames']}개\n"
        f"- meta 오류: {totals['meta_errors']}개\n"
        f"- 1단계 착수 가능(데이터 존재 기준): {result['stage1_ready']}\n"
        "- 아틀라스 후보: ±15m, 512(셀 5.86cm), 768(셀 3.91cm)\n"
        "- 상세: `stage0_audit.json`\n"
    )
    print(json.dumps({"totals": dict(totals), "stage1_ready": result["stage1_ready"],
                      "out": str(out), "md": str(md)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
