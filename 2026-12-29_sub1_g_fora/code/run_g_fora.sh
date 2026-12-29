#!/bin/bash
# 서브1 G안 FORA 예산 배분 부품 큐 (2026-12-29 Lee 승인)
# 순서: 깊이 엣지 손실 큐(run_g_depth_edge_loss.sh) 종료 후 시작.
# 오버라이드 조건 유지: VRAM 50% 초과여도 시작하되, 여유 VRAM <6144MiB면
# 본 실험만 양보 중단 후 재대기. jk 등 다른 사용자 작업은 건드리지 않는다.
cd /mnt/data/suhlee/g-plan-20261227 || exit 1
OUTD=/mnt/data/suhlee/g-plan-20261227/out_g_fora
mkdir -p "$OUTD"
export CUDA_HOME=$HOME/carla-work/cuda-redist/cuda-home
export PATH=$HOME/carla-work/venv-sub/bin:$HOME/carla-work/cuda-redist/gcc14-root/usr/bin:$PATH
export CC=gcc-14 CXX=g++-14
PY=$HOME/carla-work/venv-sub/bin/python
echo "FORA_QUEUE_START $(date -Is)"
read_vram(){ nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d ','; }
wait_free(){
  while true; do
    EDGE=$(pgrep -f "^bash run_g_depth_edge_loss\.sh$" | wc -l)
    SEEDS=$(pgrep -f "^bash run_g_depth1920_alpha0_seeds\.sh$" | wc -l)
    OTHER=$(pgrep -af "python.*geo_depth" | grep -v geo_depth_g_fora || true)
    read -r USED TOTAL <<< "$(read_vram)"
    if [ "$EDGE" -eq 0 ] && [ "$SEEDS" -eq 0 ] && [ -z "$OTHER" ]; then break; fi
    echo "WAIT edge=$EDGE seeds=$SEEDS vram=${USED}/${TOTAL}MiB other=[$OTHER] $(date -Is)"
    sleep 60
  done
  echo "FORA_FREE $(date -Is)"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
}
watcher(){
  while true; do
    read -r USED TOTAL <<< "$(read_vram)"
    if [ -n "$TOTAL" ] && [ $((TOTAL - USED)) -lt 6144 ]; then
      echo "VRAM_FREE_UNDER_6GB used=$USED total=$TOTAL $(date -Is)"
      pkill -f "geo_depth_g_fora.py --stage eval"
      exit 0
    fi
    sleep 15
  done
}
for attempt in $(seq 1 40); do
  wait_free
  watcher & WATCH=$!
  ok=1
  echo "STAGE eval_fora START $(date -Is)"
  timeout 21600 $PY -u code/geo_depth_g_fora.py --stage eval > "$OUTD/stage_eval_fora.log" 2>&1 || ok=0
  echo "STAGE eval_fora DONE ok=$ok $(date -Is)"
  tail -n 8 "$OUTD/stage_eval_fora.log"
  kill $WATCH 2>/dev/null
  if [ $ok -eq 1 ]; then
    echo "FORA_ALL_DONE $(date -Is)"
    ls -lh "$OUTD"/summary_fora_final.json "$OUTD"/contact_gt_base75_fora_q.jpg "$OUTD"/gt_vs_fora_q_s0.mp4
    exit 0
  fi
  echo "FORA_RETRY attempt=$attempt $(date -Is)"
  sleep 60
done
echo "FORA_QUEUE_EXHAUSTED $(date -Is)"
exit 1
