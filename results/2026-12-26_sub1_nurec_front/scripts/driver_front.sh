#!/usr/bin/env bash
# 서브1 NuRec 전면 렌더: bg0.5 200step + cap0.04, 검증4x18, 병합800만
# 추론 1회로 PLY 확보 -> 후방 재현 확인 + 전면 핀홀 렌더
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
WORK=/mnt/data/suhlee/nurec-front-20261226
source $BASE/scripts/env.sh
export HF_HUB_OFFLINE=1
mkdir -p $WORK/eval
PY=$HOME/carla-work/instant-nurec/.venv/bin/python
export INSTANT_NUREC_FULL_PT=/mnt/data/suhlee/nurec-archive-eval-pth-20261226/expand_bg05_200.pth
export SIZECAP_SCALE_MAX=0.006 SIZECAP_SHIFT=-0.88509
echo "=== FRONT START ==="; date
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
CAMS3="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov"
cd ~/carla-work/instant-nurec
for v in val01 val02 val03 val04; do
  echo "=== $v infer cap004 ==="; date
  $PY $BASE/scripts/run_inference_sizecap.py --model pa-multiview \
    --ncore-path $BASE/ncore-3cam/carla_sub1_${v}_3cam.json \
    --output-dir $WORK/eval/out_${v} \
    --merge --n-gaussians 8000000 $CAMS3 || { echo "INFER_FAIL $v"; continue; }
  $PY $BASE/scripts/eval_render.py --ply "$WORK/eval/out_${v}/*/*/*/*.ply" \
    --clip $BASE/data-raw/${v}/clip00 --out $WORK/eval/rear_${v} \
    --tag rear_${v} || echo "REAR_FAIL $v"
  $PY ~/carla-work/front_render.py --ply "$WORK/eval/out_${v}/*/*/*/*.ply" \
    --clip $BASE/data-raw/${v}/clip00 --out $WORK/eval/front_${v} \
    --tag front_${v} || echo "FRONT_FAIL $v"
  rm -rf "$WORK/eval/out_${v}"
done
$PY - <<'PY'
import json
for view in ("rear", "front"):
    per = {}
    for v in ["val01", "val02", "val03", "val04"]:
        d = json.load(open(f"/mnt/data/suhlee/nurec-front-20261226/eval/{view}_{v}/{view}_{v}_metrics.json"))
        per[v] = d["mean"]
    keys = per["val01"].keys()
    mean = {k: sum(per[v][k] for v in per) / 4 for k in keys}
    print(view, {k: round(x, 4) for k, x in mean.items()})
    json.dump({"mean": mean, "per_clip": per},
              open(f"/mnt/data/suhlee/nurec-front-20261226/eval/aggregate_{view}.json", "w"), indent=1)
PY
echo DRIVER_FRONT_ALL_DONE; date
