#!/bin/bash
# 서브1 O·G 같은 데이터 직접 비교 큐 (2026-12-29 Lee 서브1 선택)
# 순서: 깊이 엣지 손실·FORA 큐 종료 후 시작. jk 방해 금지.
cd /mnt/data/suhlee/g-plan-20261227 || exit 1
OUTD=/mnt/data/suhlee/g-plan-20261227/out_o_vs_g
mkdir -p "$OUTD"
export CUDA_HOME=$HOME/carla-work/cuda-redist/cuda-home
export PATH=$HOME/carla-work/venv-sub/bin:$HOME/carla-work/cuda-redist/gcc14-root/usr/bin:$PATH
export CC=gcc-14 CXX=g++-14
PY=$HOME/carla-work/venv-sub/bin/python
echo "O_VS_G_QUEUE_START $(date -Is)"
read_vram(){ nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d ','; }
wait_free(){
  while true; do
    EDGE=$(pgrep -f "^bash run_g_depth_edge_loss\.sh$" | wc -l)
    FORA=$(pgrep -f "^bash run_g_fora\.sh$" | wc -l)
    OTHER=$(pgrep -af "python.*geo_depth" | grep -v geo_depth_o_vs_g || true)
    read -r USED TOTAL <<< "$(read_vram)"
    if [ "$EDGE" -eq 0 ] && [ "$FORA" -eq 0 ] && [ -z "$OTHER" ]; then break; fi
    echo "WAIT edge=$EDGE fora=$FORA vram=${USED}/${TOTAL}MiB $(date -Is)"
    sleep 60
  done
  echo "O_VS_G_FREE $(date -Is)"
}
watcher(){
  while true; do
    read -r USED TOTAL <<< "$(read_vram)"
    if [ -n "$TOTAL" ] && [ $((TOTAL - USED)) -lt 6144 ]; then
      echo "VRAM_FREE_UNDER_6GB used=$USED total=$TOTAL $(date -Is)"
      pkill -f "geo_depth_o_vs_g.py"
      exit 0
    fi
    sleep 15
  done
}
for attempt in $(seq 1 40); do
  wait_free
  watcher & WATCH=$!
  ok=1
  echo "STAGE o_vs_g START $(date -Is)"
  timeout 21600 $PY -u code/geo_depth_o_vs_g.py > "$OUTD/stage_o_vs_g.log" 2>&1 || ok=0
  echo "STAGE o_vs_g DONE ok=$ok $(date -Is)"
  tail -n 8 "$OUTD/stage_o_vs_g.log"
  kill $WATCH 2>/dev/null
  if [ $ok -eq 1 ]; then
    echo "O_VS_G_ALL_DONE $(date -Is)"
    ls -lh "$OUTD"/summary_o_vs_g.json "$OUTD"/contact_gt_g_o.jpg "$OUTD"/*.mp4
    exit 0
  fi
  echo "O_VS_G_RETRY attempt=$attempt $(date -Is)"
  sleep 60
done
echo "O_VS_G_QUEUE_EXHAUSTED $(date -Is)"
exit 1
