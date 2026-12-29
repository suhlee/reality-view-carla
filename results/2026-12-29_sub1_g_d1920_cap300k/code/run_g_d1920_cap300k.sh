#!/bin/bash
# 서브1 G안 깊이1920+alpha0+scale08+과거점 cap300k 조합 큐 (2026-12-29 13:30 Lee 승인)
# 시작 조건: VRAM 사용 50% 이하(<=48943MiB)일 때만 시작 (오버라이드 없음).
# 실행 중 여유 VRAM <6144MiB면 본 실험만 양보 중단 후 재대기. 다른 사용자 작업 방해 금지.
cd /mnt/data/suhlee/g-plan-20261227 || exit 1
OUTD=/mnt/data/suhlee/g-plan-20261227/out_g_depth1920
export CUDA_HOME=$HOME/carla-work/cuda-redist/cuda-home
export PATH=$HOME/carla-work/venv-sub/bin:$HOME/carla-work/cuda-redist/gcc14-root/usr/bin:$PATH
export CC=gcc-14 CXX=g++-14
PY=$HOME/carla-work/venv-sub/bin/python
echo "D1920_CAP300K_QUEUE_START $(date -Is)"
read_vram(){ nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d ','; }
wait_free(){
  while true; do
    OTHER=$(pgrep -af "python.*geo_depth" | grep -v geo_depth_g_d1920_cap300k || true)
    read -r USED TOTAL <<< "$(read_vram)"
    LIMIT=$((TOTAL / 2))
    if [ -z "$OTHER" ] && [ -n "$USED" ] && [ "$USED" -le "$LIMIT" ]; then break; fi
    echo "WAIT vram=${USED}/${TOTAL}MiB limit=${LIMIT} other=[$OTHER] $(date -Is)"
    sleep 60
  done
  echo "D1920_CAP300K_FREE $(date -Is)"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
}
watcher(){
  while true; do
    read -r USED TOTAL <<< "$(read_vram)"
    if [ -n "$TOTAL" ] && [ $((TOTAL - USED)) -lt 6144 ]; then
      echo "VRAM_FREE_UNDER_6GB used=$USED total=$TOTAL $(date -Is)"
      pkill -f "geo_depth_g_d1920_cap300k.py --stage eval"
      exit 0
    fi
    sleep 15
  done
}
for attempt in $(seq 1 40); do
  wait_free
  watcher & WATCH=$!
  ok=1
  echo "STAGE eval_d1920_cap300k START $(date -Is)"
  timeout 21600 $PY -u code/geo_depth_g_d1920_cap300k.py --stage eval > "$OUTD/stage_eval_d1920_cap300k.log" 2>&1 || ok=0
  echo "STAGE eval_d1920_cap300k DONE ok=$ok $(date -Is)"
  tail -n 8 "$OUTD/stage_eval_d1920_cap300k.log"
  if [ $ok -eq 1 ]; then
    $PY -u code/make_d1920_cap300k_summary_media.py > "$OUTD/stage_summary_media_d1920_cap300k.log" 2>&1 || ok=0
    echo "STAGE summary_media DONE ok=$ok $(date -Is)"
    tail -n 3 "$OUTD/stage_summary_media_d1920_cap300k.log"
  fi
  kill $WATCH 2>/dev/null
  if [ $ok -eq 1 ]; then
    echo "D1920_CAP300K_ALL_DONE $(date -Is)"
    ls -lh "$OUTD"/summary_d1920_cap300k_final.json "$OUTD"/contact_gt_cap75k_cap300k.jpg "$OUTD"/gt_vs_depth1920_alpha0_s1_scale08_cap300k.mp4
    exit 0
  fi
  echo "D1920_CAP300K_RETRY attempt=$attempt $(date -Is)"
  sleep 60
done
echo "D1920_CAP300K_QUEUE_EXHAUSTED $(date -Is)"
exit 1
