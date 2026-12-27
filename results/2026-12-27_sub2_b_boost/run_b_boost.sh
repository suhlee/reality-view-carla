#!/usr/bin/env bash
# 서브2 B안 보강 4종 2026-12-27. 기준 레시피 fresh-lowunet 전체학습.
set -uo pipefail
cd /mnt/hdd/suhlee/sdxl-full-depth
W=b-boost-20261227; mkdir -p $W/media
PY=~/carla-work/venv-sdxl/bin/python
export PYTHONPATH=/mnt/hdd/suhlee/sdxl-full-depth
DISP=$(python3 -c "print(','.join(f'town10_disp_frame_{i:06d}' for i in range(30,80)))")
mark(){ echo "$(date '+%F %T %Z') $*" | tee -a $W/status.log; }
guard_wait(){
  local tries=0
  while true; do
    read -r USED TOTAL <<< "$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | tr ',' ' ')"
    if awk -v m="$USED" -v t="$TOTAL" 'BEGIN{exit !(m/t<=0.5)}'; then
      echo "vram ok used=${USED}/${TOTAL}MiB"; return 0; fi
    tries=$((tries+1)); [ $tries -gt 360 ] && { echo "VRAM guard 6h abort"; return 2; }
    [ $((tries % 10)) -eq 1 ] && mark "VRAM_WAIT used=${USED}/${TOTAL}MiB try=$tries"
    sleep 60
  done
}
stage(){ # name cmd...
  local name=$1; shift
  if [ -f $W/done_$name ]; then mark "SKIP $name"; return 0; fi
  guard_wait || return 2
  mark "STAGE $name start"
  "$@" > $W/logs_$name.log 2>&1
  local rc=$?; tail -2 $W/logs_$name.log
  [ $rc -ne 0 ] && { mark "STAGE_FAIL $name rc=$rc"; return $rc; }
  touch $W/done_$name; mark "STAGE_OK $name"
}
eval_arm(){ # arm spec textemb
  local arm=$1 spec=$2 text=$3
  read -r BCK BSS < $W/best-$arm.txt
  local ck=$W/out-$arm/ckpt$BCK
  stage eval-$arm-best-g2 $PY $W/sdxl_b_boost.py eval --spec $spec \
    --text-emb $text --rep15 $W/rep15_ids.json --ckpt $ck \
    --out $W/eval-$arm-best-g2 --cond-scale 0.3 --guidance 2 || return $?
  stage eval-$arm-best-g3 $PY $W/sdxl_b_boost.py eval --spec $spec \
    --text-emb $text --rep15 $W/rep15_ids.json --ckpt $ck \
    --out $W/eval-$arm-best-g3 --cond-scale 0.3 --guidance 3 || return $?
  stage eval-$arm-best-g7 $PY $W/sdxl_b_boost.py eval --spec $spec \
    --text-emb $text --rep15 $W/rep15_ids.json --ckpt $ck \
    --out $W/eval-$arm-best-g7 --cond-scale 0.3 --guidance 7 || return $?
  stage eval-$arm-cond0-g2 $PY $W/sdxl_b_boost.py eval --spec $spec \
    --text-emb $text --rep15 $W/rep15_ids.json --ckpt $ck \
    --out $W/eval-$arm-cond0-g2 --cond-scale 0 --guidance 2 || return $?
  stage eval-$arm-cond0.6-g2 $PY $W/sdxl_b_boost.py eval --spec $spec \
    --text-emb $text --rep15 $W/rep15_ids.json --ckpt $ck \
    --out $W/eval-$arm-cond0.6-g2 --cond-scale 0.6 --guidance 2 || return $?
  stage eval-$arm-cond1.0-g2 $PY $W/sdxl_b_boost.py eval --spec $spec \
    --text-emb $text --rep15 $W/rep15_ids.json --ckpt $ck \
    --out $W/eval-$arm-cond1.0-g2 --cond-scale 1.0 --guidance 2 || return $?
  stage eval-$arm-seed1-g2 $PY $W/sdxl_b_boost.py eval --spec $spec \
    --text-emb $text --rep15 $W/rep15_ids.json --ckpt $ck \
    --out $W/eval-$arm-seed1-g2 --cond-scale 0.3 --guidance 2 --seed 1 || return $?
  stage eval-$arm-disp50-g2 $PY $W/sdxl_b_boost.py eval --spec $spec \
    --text-emb $text --pair-ids "$DISP" --ckpt $ck \
    --out $W/eval-$arm-disp50-g2 --cond-scale 0.3 --guidance 2 || return $?
}

mark "PIPELINE_START pid=$$"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
for i in $(seq 1 180); do [ -f $W/transfer_done ] && break; sleep 10; done
[ -f $W/transfer_done ] || { mark "TRANSFER_NOT_READY"; exit 3; }
mark "TRANSFER_READY"
du -sb /mnt/hdd/suhlee | tee -a $W/status.log

stage prep-conds $PY $W/sdxl_b_boost.py prep-conds --out $W || exit $?
stage prep-expand $PY $W/sdxl_b_boost.py prep-expand \
  --expand-dataset $W/expand-dataset --out $W --cap 56 || exit $?

# 0. 기준안 재학습(동일 선택 절차 쌍비교 + 재현 확인)
stage train-base $PY $W/sdxl_b_boost.py train --arm base \
  --spec $W/spec-base.json --latents c-depth-cache/latents.pt \
  --text-emb c-depth-cache/text_emb.pt --rep15 $W/rep15_ids.json \
  --out $W/out-base || exit $?
eval_arm base $W/spec-base.json c-depth-cache/text_emb.pt || exit $?

# 1. 색 윤곽
stage train-color $PY $W/sdxl_b_boost.py train --arm color \
  --spec $W/spec-color.json --latents c-depth-cache/latents.pt \
  --text-emb c-depth-cache/text_emb.pt --rep15 $W/rep15_ids.json \
  --out $W/out-color || exit $?
eval_arm color $W/spec-color.json c-depth-cache/text_emb.pt || exit $?

# 2. 깊이 윤곽
stage train-depth $PY $W/sdxl_b_boost.py train --arm depth \
  --spec $W/spec-depth.json --latents c-depth-cache/latents.pt \
  --text-emb c-depth-cache/text_emb.pt --rep15 $W/rep15_ids.json \
  --out $W/out-depth || exit $?
eval_arm depth $W/spec-depth.json c-depth-cache/text_emb.pt || exit $?

# 3. 의미 윤곽 (DINO kmeans 의사라벨, GT 없음)
stage train-semantic $PY $W/sdxl_b_boost.py train --arm semantic \
  --spec $W/spec-semantic.json --latents c-depth-cache/latents.pt \
  --text-emb c-depth-cache/text_emb.pt --rep15 $W/rep15_ids.json \
  --out $W/out-semantic || exit $?
eval_arm semantic $W/spec-semantic.json c-depth-cache/text_emb.pt || exit $?

# 4. 데이터 확장 (균형 501쌍, 같은 스텝 예산)
stage train-expand $PY $W/sdxl_b_boost.py train --arm expand \
  --spec $W/spec-expand.json --latents $W/expand-latents.pt \
  --text-emb $W/expand-text.pt --rep15 $W/rep15_ids.json \
  --out $W/out-expand || exit $?
eval_arm expand $W/spec-expand.json $W/expand-text.pt || exit $?

python3 $W/summarize_b_boost.py | tee $W/summary_table.md
stage media $PY $W/make_media_b_boost.py || mark "MEDIA_FAIL"
mark "PIPELINE_DONE"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
du -sh $W; du -sb /mnt/hdd/suhlee
