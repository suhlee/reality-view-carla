#!/usr/bin/env bash
# 서브2 SDXL 전체학습 깊이조건 2026-12-26. VRAM 여유 기준 가드(Lee 완화).
set -uo pipefail
cd /mnt/hdd/suhlee/sdxl-full-depth
PY=~/carla-work/venv-sdxl/bin/python
DISP=$(python3 -c "print(','.join(f'town10_disp_frame_{i:06d}' for i in range(30,80)))")
mark(){ echo "$(date '+%F %T %Z') $*" | tee -a status.log; }
guard(){
  read -r USED TOTAL <<< "$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | tr ',' ' ')"
  echo "vram pre-check ${USED}/${TOTAL}MiB"
  awk -v m="$USED" -v t="$TOTAL" 'BEGIN{exit !(m/t<=0.5)}'
}
run_arm(){ # arm lr_cond
  local arm=$1 lr=$2
  if [ ! -f done_train_$arm ]; then
    guard || { mark "VRAM_GUARD_FAIL $arm"; return 2; }
    mark "STAGE train_$arm start"
    $PY sdxl_full_depth.py train --arm $arm --dataset b-depth-dataset-depth \
      --prep c-direct-prep --cache c-depth-cache --model sdxl-base-1.0 \
      --controlnet controlnet-canny-sdxl-1.0 --out out-$arm \
      --steps 1200 --batch 4 --lr-unet 1e-5 --lr-cond $lr --warmup 50 \
      --ckpts 200,400,600,800,1000,1200 > logs_train_$arm.log 2>&1
    rc=$?; tail -3 logs_train_$arm.log
    [ $rc -eq 0 ] || { mark "STAGE_FAIL train_$arm rc=$rc"; return $rc; }
    touch done_train_$arm; mark "STAGE_OK train_$arm"
  fi
  for ck in 200 400 600 800 1000 1200; do
    if [ ! -f eval-$arm-ck$ck/metrics.json ]; then
      mark "STAGE eval_${arm}_ck$ck start"
      $PY sdxl_full_depth.py eval --arm $arm --dataset b-depth-dataset-depth \
        --prep c-direct-prep --cache c-depth-cache --model sdxl-base-1.0 \
        --controlnet controlnet-canny-sdxl-1.0 --ckpt out-$arm/ckpt$ck \
        --out eval-$arm-ck$ck --cond-scale 0.6 > logs_eval_${arm}_ck$ck.log 2>&1
      rc=$?; tail -2 logs_eval_${arm}_ck$ck.log
      [ $rc -eq 0 ] || { mark "STAGE_FAIL eval_${arm}_ck$ck rc=$rc"; return $rc; }
    fi
  done
  mark "STAGE_OK eval_$arm"
}
run_arm cfull 5e-4 || exit $?
run_arm bfull 2e-5 || exit $?
# best ckpt cond sweep + disp50 (python picks best by ssim)
$PY - <<'PY' > best.txt
import json
for arm in ("cfull","bfull"):
    rows=[]
    for ck in (200,400,600,800,1000,1200):
        m=json.load(open(f"eval-{arm}-ck{ck}/metrics.json"))
        rows.append((m["mean_all"]["ssim_gt"],ck))
    print(arm,max(rows)[1],max(rows)[0])
PY
cat best.txt
while read arm ck ssim; do
  for cs in 0 0.3 1.0; do
    if [ ! -f eval-$arm-best-cond$cs/metrics.json ]; then
      mark "STAGE eval_${arm}_best_cond$cs start"
      $PY sdxl_full_depth.py eval --arm $arm --dataset b-depth-dataset-depth \
        --prep c-direct-prep --cache c-depth-cache --model sdxl-base-1.0 \
        --controlnet controlnet-canny-sdxl-1.0 --ckpt out-$arm/ckpt$ck \
        --out eval-$arm-best-cond$cs --cond-scale $cs > logs_eval_${arm}_cond$cs.log 2>&1 || { mark "FAIL cond $arm $cs"; exit 1; }
    fi
  done
  if [ ! -f eval-$arm-disp50/metrics.json ]; then
    mark "STAGE eval_${arm}_disp50 start"
    $PY sdxl_full_depth.py eval --arm $arm --dataset b-depth-dataset-depth \
      --prep c-direct-prep --cache c-depth-cache --model sdxl-base-1.0 \
      --controlnet controlnet-canny-sdxl-1.0 --ckpt out-$arm/ckpt$ck \
      --out eval-$arm-disp50 --cond-scale 0.6 --pair-ids "$DISP" > logs_eval_${arm}_disp50.log 2>&1 || { mark "FAIL disp $arm"; exit 1; }
  fi
done < best.txt
mark "PIPELINE_DONE"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
du -sh . /mnt/hdd/suhlee
