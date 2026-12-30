#!/bin/bash
# O2 best clear2 30s pipeline on sub2. Waits for O2 Q4 to finish first
# (inserted media request; Q5-H order resumes after), then:
# collect -> G fill render (2 runs parallel) -> O prep CPU -> FLUX videos.
# VRAM rule: GPU stages start only when >=30% VRAM free (Lee 2026-12-30).
# Guard: free<6144MiB kills only our o2best processes/CARLA port2200.
set -u
ROOT=/mnt/hdd/suhlee/o2-best-clear2-30s-20261230
mkdir -p "$ROOT/logs" "$ROOT/out"
exec >>"$ROOT/logs/pipeline.log" 2>&1
exec 9>"$ROOT/pipeline.lock"
flock -n 9 || { echo PIPELINE_ALREADY_RUNNING; exit 0; }
PY=~/carla-work/venv-sdxl/bin/python
echo "PIPELINE_START $(date -Is) pid=$$"

guard(){
  while true; do
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ -n "$FREE" ] && [ "$FREE" -lt 6144 ]; then
      echo "GUARD free=${FREE}MiB killing o2best only $(date -Is)"
      pkill -f "o2best_collect.sh|o2best_g_render.py|o2best_flux_videos.py|carla-rpc-port=2200" 2>/dev/null
      echo GUARD_STOPPED > "$ROOT/GUARD_STOPPED"
      sleep 60
    fi
    sleep 15
  done
}
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT

wait_q4(){
  # Q4 guard-stopped 09:38 and a resume runner is waiting; do not jump
  # ahead of it with GPU-heavy stages. Collection (CARLA) may proceed.
  while pgrep -f "code/q4_condition.py|code/q4_resume_disp.py" >/dev/null \
        || { [ -f /mnt/hdd/suhlee/o2-flux-queue-20261230/Q4_GUARD_STOPPED ] \
             && [ ! -f /mnt/hdd/suhlee/o2-flux-queue-20261230/Q4_DONE ] \
             && pgrep -f "run_queue_q4_resume.sh" >/dev/null; }; do
    echo "WAIT_Q4 $(date -Is)"; sleep 30
  done
  echo "Q4_NOT_RUNNING $(date -Is)"
}

wait_vram30(){
  local stage=$1
  while true; do
    read -r USED FREE TOTAL <<< "$(nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader,nounits | tr -d ',')"
    AVAIL=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    if [ $((FREE * 100)) -ge $((TOTAL * 30)) ] && [ "$AVAIL" -ge 20 ]; then break; fi
    echo "WAIT_VRAM30 $stage used=$USED free=$FREE total=$TOTAL availGB=$AVAIL $(date -Is)"; sleep 60
  done
  echo "READY $stage used=$USED free=$FREE total=$TOTAL availGB=$AVAIL $(date -Is)"
}

echo "=== COLLECT $(date -Is) ==="
bash "$ROOT/code/o2best_collect.sh" || { echo COLLECT_FAILED; exit 1; }

echo "=== G_RENDER $(date -Is) ==="
# Sequential (not parallel) to keep GPU footprint small under other-user
# expansion; each run retries up to 8 times after guard/OOM stops,
# reusing disk cache and already-rendered g_img frames.
for pair in "o2best_town15_s500 g_town15" "o2best_town12_s3000 g_town12"; do
  set -- $pair; run=$1; log=$2; rc=1
  for attempt in $(seq 1 8); do
    wait_q4
    wait_vram30 "g_render_$run"
    echo "G_RENDER $run attempt=$attempt $(date -Is)"
    $PY -u "$ROOT/code/o2best_g_render.py" --run "$run" \
      >> "$ROOT/logs/$log.log" 2>&1
    rc=$?
    echo "G_RENDER $run attempt=$attempt rc=$rc $(date -Is)"
    [ $rc -eq 0 ] && break
    sleep 60
  done
  tail -n 3 "$ROOT/logs/$log.log"
  [ $rc -eq 0 ] || { echo G_RENDER_FAILED; exit 1; }
done

echo "=== O_PREP $(date -Is) ==="
$PY -u "$ROOT/code/o2best_o_prep.py" > "$ROOT/logs/o_prep.log" 2>&1
rc=$?; echo "O_PREP rc=$rc $(date -Is)"; tail -n 3 "$ROOT/logs/o_prep.log"
[ $rc -eq 0 ] || { echo O_PREP_FAILED; exit 1; }

echo "=== FLUX $(date -Is) ==="
rc=1
for attempt in $(seq 1 8); do
  wait_q4
  wait_vram30 flux
  echo "FLUX attempt=$attempt $(date -Is)"
  $PY -u "$ROOT/code/o2best_flux_videos.py" >> "$ROOT/logs/flux.log" 2>&1
  rc=$?
  echo "FLUX attempt=$attempt rc=$rc $(date -Is)"
  [ $rc -eq 0 ] && break
  sleep 60
done
tail -n 5 "$ROOT/logs/flux.log"
[ $rc -eq 0 ] || { echo FLUX_FAILED; exit 1; }

ls -lh "$ROOT"/out/*.mp4 "$ROOT"/out/*.jpg "$ROOT"/summary_flux.json
sha256sum "$ROOT"/out/*.mp4
echo PIPELINE_DONE > "$ROOT/PIPELINE_DONE"
echo "PIPELINE_ALL_DONE $(date -Is)"
