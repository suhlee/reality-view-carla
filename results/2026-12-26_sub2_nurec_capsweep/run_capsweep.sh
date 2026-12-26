#!/usr/bin/env bash
# 서브2 NuRec B팔(bg05sky 400step) 추론 크기 상한 스윕 2026-12-26
# cap 0.05/0.06/0.08 신규, 0.04는 match5 기존 결과 재사용. 학습 없음.
set -uo pipefail
WORK=~/carla-work/nurec-match5
BASE=/mnt/hdd/suhlee/nurec-match5
PILOT=/mnt/hdd/suhlee/nurec-20261225/finetune-pilot
OUT=/mnt/hdd/suhlee/nurec-capsweep
mkdir -p "$OUT/render" "$OUT/media"
mark(){ echo "$(date '+%F %T %Z') $*" | tee -a "$OUT/status.log"; }
CAMS="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov --camera-id camera_rear_left_70fov --camera-id camera_rear_right_70fov"
cd ~/carla-work/instant-nurec
for spec in "cap005 0.0075 -1.10823" "cap006 0.009 -1.29055" "cap008 0.012 -1.57824"; do
  set -- $spec; tag=$1; smax=$2; shiftv=$3
  for v in val01 val02 val03 val04; do
    if [ -f "$OUT/render/${v}/bg05sky_${tag}_400_${v}_metrics.json" ]; then echo "skip $tag $v"; continue; fi
    mark "STAGE infer_${tag}_${v} start"
    export INSTANT_NUREC_FULL_PT="$BASE/eval/bg05sky_400.pth"
    export SIZECAP_SCALE_MAX=$smax SIZECAP_SHIFT=$shiftv
    .venv/bin/python "$WORK/run_inference_sizecap.py" --model pa-multiview \
      --ncore-path "$PILOT/ncore-pilot/carla_pilot_${v}.json" \
      --output-dir "$OUT/out_${tag}_${v}" --merge --n-gaussians 8000000 $CAMS \
      >> "$OUT/logs_${tag}.log" 2>&1 || { mark "FAIL infer $tag $v"; exit 1; }
    .venv/bin/python "$PILOT/eval/eval_render.py" \
      --ply "$OUT/out_${tag}_${v}/*/*/*/*.ply" \
      --clip "/mnt/hdd/suhlee/nurec-pilot-data/${v}/clip00" \
      --out "$OUT/render/${v}" --tag "bg05sky_${tag}_400_${v}" \
      >> "$OUT/logs_${tag}.log" 2>&1 || { mark "FAIL render $tag $v"; exit 1; }
    grep "EVAL_OK bg05sky_${tag}_400_${v}" "$OUT/logs_${tag}.log" | tail -1
    rm -rf "$OUT/out_${tag}_${v}"
  done
  mark "STAGE_OK $tag"
done
mark "SWEEP_DONE"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
