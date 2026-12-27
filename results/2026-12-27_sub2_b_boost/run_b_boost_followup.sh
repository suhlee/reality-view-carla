#!/usr/bin/env bash
# 후속: 가이던스 스윕(최고 팔 vs 기준 쌍비교) + 시드 재학습 검증.
# 본 파이프라인(PIPELINE_DONE) 뒤에 실행. Lee 추가 지시 2026-12-27.
set -uo pipefail
cd /mnt/hdd/suhlee/sdxl-full-depth
W=b-boost-20261227
PY=~/carla-work/venv-sdxl/bin/python
export PYTHONPATH=/mnt/hdd/suhlee/sdxl-full-depth
DISP=$(python3 -c "print(','.join(f'town10_disp_frame_{i:06d}' for i in range(30,80)))")
mark(){ echo "$(date '+%F %T %Z') $*" | tee -a $W/status_followup.log; }
guard_wait(){
  local tries=0
  while true; do
    read -r USED TOTAL <<< "$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | tr ',' ' ')"
    if awk -v m="$USED" -v t="$TOTAL" 'BEGIN{exit !(m/t<=0.5)}'; then
      echo "vram ok used=${USED}/${TOTAL}MiB"; return 0; fi
    tries=$((tries+1)); [ $tries -gt 360 ] && return 2
    sleep 60
  done
}
stage(){
  local name=$1; shift
  if [ -f $W/done_$name ]; then mark "SKIP $name"; return 0; fi
  guard_wait || return 2
  mark "STAGE $name start"
  "$@" > $W/logs_$name.log 2>&1
  local rc=$?; tail -2 $W/logs_$name.log
  [ $rc -ne 0 ] && { mark "STAGE_FAIL $name rc=$rc"; return $rc; }
  touch $W/done_$name; mark "STAGE_OK $name"
}
spec_of(){ if [ "$1" = expand ]; then echo "$W/spec-expand.json"; else echo "$W/spec-$1.json"; fi; }
text_of(){ if [ "$1" = expand ]; then echo "$W/expand-text.pt"; else echo "c-depth-cache/text_emb.pt"; fi; }
lat_of(){ if [ "$1" = expand ]; then echo "$W/expand-latents.pt"; else echo "c-depth-cache/latents.pt"; fi; }

mark "FOLLOWUP_WAIT pipeline"
for i in $(seq 1 720); do
  grep -q PIPELINE_DONE $W/status.log 2>/dev/null && break
  sleep 30
done
grep -q PIPELINE_DONE $W/status.log || { mark "PIPELINE_NOT_DONE abort"; exit 3; }
mark "FOLLOWUP_START"

# 최고 팔 선정 (보강 4종 중 대표15 g2 cond0.3 최고; 기준 포함 여부 기록)
BEST=$(python3 - <<'PY'
import json
arms = ["color", "depth", "semantic", "expand"]
rows = []
for a in arms:
    m = json.load(open(f"b-boost-20261227/eval-{a}-best-g2/metrics.json"))
    rows.append((m["mean_all"]["ssim_gt"], a))
print(max(rows)[1])
PY
)
echo "$BEST" > $W/best_arm.txt
mark "BEST_ARM $BEST"

# 1) 가이던스 스윕: 최고 팔 + 기준, guidance 1.5/5 x cond 0/0.3/0.6,
#    guidance 3/7 cond0 (기존 g2 cond스윕, g3/g7 cond0.3과 합쳐 표 완성)
for arm in base $BEST; do
  read -r BCK BSS < $W/best-$arm.txt
  ck=$W/out-$arm/ckpt$BCK
  for g in 1.5 5; do
    for cs in 0 0.3 0.6; do
      stage eval-$arm-g$g-cond$cs $PY $W/sdxl_b_boost.py eval \
        --spec $(spec_of $arm) --text-emb $(text_of $arm) \
        --rep15 $W/rep15_ids.json --ckpt $ck \
        --out $W/eval-$arm-g$g-cond$cs --cond-scale $cs --guidance $g || exit $?
    done
  done
  for g in 3 7; do
    stage eval-$arm-g$g-cond0 $PY $W/sdxl_b_boost.py eval \
      --spec $(spec_of $arm) --text-emb $(text_of $arm) \
      --rep15 $W/rep15_ids.json --ckpt $ck \
      --out $W/eval-$arm-g$g-cond0 --cond-scale 0 --guidance $g || exit $?
  done
done

# 2) 시드 검증: 최고 팔 seed1, seed2 재학습 (같은 레시피/예산)
for s in 1 2; do
  stage train-$BEST-seed$s $PY $W/sdxl_b_boost.py train --arm $BEST-seed$s \
    --spec $(spec_of $BEST) --latents $(lat_of $BEST) \
    --text-emb $(text_of $BEST) --rep15 $W/rep15_ids.json \
    --out $W/out-$BEST-seed$s --seed $s || exit $?
  read -r BCK BSS < $W/best-$BEST-seed$s.txt
  ck=$W/out-$BEST-seed$s/ckpt$BCK
  stage eval-$BEST-seed$s-best-g2 $PY $W/sdxl_b_boost.py eval \
    --spec $(spec_of $BEST) --text-emb $(text_of $BEST) \
    --rep15 $W/rep15_ids.json --ckpt $ck \
    --out $W/eval-$BEST-seed$s-best-g2 --cond-scale 0.3 --guidance 2 || exit $?
  stage eval-$BEST-seed$s-cond0-g2 $PY $W/sdxl_b_boost.py eval \
    --spec $(spec_of $BEST) --text-emb $(text_of $BEST) \
    --rep15 $W/rep15_ids.json --ckpt $ck \
    --out $W/eval-$BEST-seed$s-cond0-g2 --cond-scale 0 --guidance 2 || exit $?
  stage eval-$BEST-seed$s-disp50-g2 $PY $W/sdxl_b_boost.py eval \
    --spec $(spec_of $BEST) --text-emb $(text_of $BEST) \
    --pair-ids "$DISP" --ckpt $ck \
    --out $W/eval-$BEST-seed$s-disp50-g2 --cond-scale 0.3 --guidance 2 || exit $?
done

python3 $W/summarize_followup.py | tee $W/summary_followup.md
stage media-followup $PY $W/make_media_followup.py || mark "MEDIA_FOLLOWUP_FAIL"
mark "FOLLOWUP_DONE"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
du -sh $W; du -sb /mnt/hdd/suhlee
