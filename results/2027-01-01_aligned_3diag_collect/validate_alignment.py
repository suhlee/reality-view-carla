#!/usr/bin/env python3
"""인스턴스+actor box 캐시와 서브2 O2 캐시의 프레임 정렬 검증.

사용: validate_alignment.py <instance_box_data_root> <sub2_q14_data_root>
전 프레임 ego_location 거리 / ego_rotation yaw 차이를 측정한다.
허용: 거리 max <= 0.05m, yaw max <= 0.1deg, 누락 0.
"""
import json
import math
import os
import sys

RUNS = [
    "town15_clear", "town10_rain", "town10_clear", "town12_clear",
    "town12_cloudy", "town10_disp", "o2best_town15_s500",
    "o2best_town12_s3000",
]


def yaw_diff(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def main():
    inst_root, sub2_root = sys.argv[1], sys.argv[2]
    total = 0
    missing = []
    dist_max = 0.0
    dist_sum = 0.0
    yaw_max = 0.0
    worst = None
    per_run = {}
    for run in RUNS:
        frames = sorted(
            d for d in os.listdir(os.path.join(sub2_root, run))
            if d.startswith("frame_")
        )
        run_dist_max = 0.0
        for frame in frames:
            ref_path = os.path.join(sub2_root, run, frame, "meta.json")
            new_path = os.path.join(inst_root, run, frame, "meta.json")
            if not os.path.exists(new_path):
                missing.append(f"{run}/{frame}")
                continue
            if not os.path.exists(
                os.path.join(inst_root, run, frame, "front_instance.png")
            ):
                missing.append(f"{run}/{frame}/front_instance.png")
                continue
            ref = json.load(open(ref_path))
            new = json.load(open(new_path))
            if not new.get("actor_boxes_enabled"):
                missing.append(f"{run}/{frame}/actor_boxes")
                continue
            a, b = ref["ego_location"], new["ego_location"]
            dist = math.sqrt(
                (a["x"] - b["x"]) ** 2
                + (a["y"] - b["y"]) ** 2
                + (a["z"] - b["z"]) ** 2
            )
            yaw = yaw_diff(
                ref["ego_rotation"]["yaw"], new["ego_rotation"]["yaw"]
            )
            total += 1
            dist_sum += dist
            run_dist_max = max(run_dist_max, dist)
            if dist > dist_max:
                dist_max = dist
                worst = f"{run}/{frame}"
            yaw_max = max(yaw_max, yaw)
        per_run[run] = {"frames": len(frames), "dist_max_m": run_dist_max}
    result = {
        "compared_frames": total,
        "missing_count": len(missing),
        "missing_sample": missing[:20],
        "dist_mean_m": dist_sum / total if total else None,
        "dist_max_m": dist_max,
        "dist_worst": worst,
        "yaw_max_deg": yaw_max,
        "per_run": per_run,
        "gate": "dist_max<=0.05m and yaw_max<=0.1deg and missing=0",
        "pass": bool(total) and not missing and dist_max <= 0.05
        and yaw_max <= 0.1,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
