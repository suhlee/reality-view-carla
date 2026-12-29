#!/bin/bash
# 서브1 G안 깊이 기반 엣지 가중 손실 큐 (2026-12-29 04:43 Lee 승인, Gemini 제안)
# 순서: 씨앗 확정 큐(run_g_depth1920_alpha0_seeds.sh) 종료 후 시작.
# 오버라이드 조건 유지: VRAM 50% 초과여도 시작하되, 여유 VRAM <6144MiB면
# 본 실험만 양보 중단 후 재대기. jk 등 다른 사용자 작업은 건드리지 않는다.
# 단계 멱등(학습 완료 시 skip).
cd /mnt/data/suhlee/g-plan-20261227 || exit 1
OUTD=/mnt/data/suhlee/g-plan-20261227/out_g_depth1920
export CUDA_HOME=$HOME/carla-work/cuda-redist/cuda-home
export PATH=$HOME/carla-work/venv-sub/bin:$HOME/carla-work/cuda-redist/gcc14-root/usr/bin:$PATH
export CC=gcc-14 CXX=g++-14
PY=$HOME/carla-work/venv-sub/bin/python
echo "DEPTH_EDGE_QUEUE_START $(date -Is)"
read_vram(){ nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d ','; }
wait_free(){
  while true; do
    SEEDS=$(pgrep -f "^bash run_g_depth1920_alpha0_seeds\.sh$" | wc -l)
    OTHER=$(pgrep -af "python.*geo_depth" | grep -v geo_depth_g_depth_edge_loss || true)
    read -r USED TOTAL <<< "$(read_vram)"
    if [ "$SEEDS" -eq 0 ] && [ -z "$OTHER" ]; then break; fi
    echo "WAIT seeds=$SEEDS vram=${USED}/${TOTAL}MiB other=[$OTHER] $(date -Is)"
    sleep 60
  done
  echo "DEPTH_EDGE_FREE $(date -Is)"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
}
watcher(){
  while true; do
    read -r USED TOTAL <<< "$(read_vram)"
    if [ -n "$TOTAL" ] && [ $((TOTAL - USED)) -lt 6144 ]; then
      echo "VRAM_FREE_UNDER_6GB used=$USED total=$TOTAL $(date -Is)"
      pkill -f "geo_depth_g_depth_edge_loss.py --stage train"
      pkill -f "geo_depth_g_depth_edge_loss.py --stage eval"
      exit 0
    fi
    sleep 15
  done
}
for attempt in $(seq 1 40); do
  wait_free
  watcher & WATCH=$!
  ok=1
  echo "STAGE train_dedge2_s0_s1_s2 START $(date -Is)"
  timeout 21600 $PY -u code/geo_depth_g_depth_edge_loss.py --stage train --seed 0 > "$OUTD/stage_train_dedge2_s0.log" 2>&1 &
  P0=$!
  timeout 21600 $PY -u code/geo_depth_g_depth_edge_loss.py --stage train --seed 1 > "$OUTD/stage_train_dedge2_s1.log" 2>&1 &
  P1=$!
  timeout 21600 $PY -u code/geo_depth_g_depth_edge_loss.py --stage train --seed 2 > "$OUTD/stage_train_dedge2_s2.log" 2>&1 &
  P2=$!
  wait $P0 || ok=0
  wait $P1 || ok=0
  wait $P2 || ok=0
  echo "STAGE train_dedge2_s0_s1_s2 DONE ok=$ok $(date -Is)"
  tail -n 2 "$OUTD"/stage_train_dedge2_s0.log "$OUTD"/stage_train_dedge2_s1.log "$OUTD"/stage_train_dedge2_s2.log
  if [ $ok -eq 1 ]; then
    echo "STAGE eval_depth_edge START $(date -Is)"
    timeout 21600 $PY -u code/geo_depth_g_depth_edge_loss.py --stage eval > "$OUTD/stage_eval_depth_edge.log" 2>&1 || ok=0
    echo "STAGE eval_depth_edge DONE ok=$ok $(date -Is)"
    tail -n 8 "$OUTD/stage_eval_depth_edge.log"
  fi
  if [ $ok -eq 1 ]; then
    $PY -u code/make_depth_edge_summary.py > "$OUTD/stage_summary_depth_edge.log" 2>&1 || ok=0
    $PY -u code/make_depth_edge_media.py > "$OUTD/stage_media_depth_edge.log" 2>&1 || ok=0
    echo "STAGE summary_media DONE ok=$ok $(date -Is)"
    tail -n 3 "$OUTD/stage_summary_depth_edge.log" "$OUTD/stage_media_depth_edge.log"
  fi
  kill $WATCH 2>/dev/null
  if [ $ok -eq 1 ]; then
    echo "DEPTH_EDGE_ALL_DONE $(date -Is)"
    ls -lh "$OUTD"/summary_depth_edge_loss_final.json "$OUTD"/report_depth_edge_loss_auto.md "$OUTD"/contact_gt_alpha0_depth_edge.jpg "$OUTD"/gt_vs_depth1920_alpha0_dedge2_s1_scale090.mp4
    exit 0
  fi
  echo "DEPTH_EDGE_RETRY attempt=$attempt $(date -Is)"
  sleep 60
done
echo "DEPTH_EDGE_QUEUE_EXHAUSTED $(date -Is)"
exit 1
