#!/bin/bash
# 서브1 G안 헤드 특징 추가+데이터 확장 큐 (2026-12-29 16:46 Lee 승인)
# 시작 조건: VRAM 사용 50% 이하(<=48943MiB)일 때만 시작 (오버라이드 없음).
# 실행 중 여유 VRAM <6144MiB면 본 실험만 양보 중단 후 재대기.
# 다른 사용자(jk 등) 작업 방해 금지. 삭제 없음. 단계는 멱등(완료분 건너뜀).
cd /mnt/data/suhlee/g-plan-20261227 || exit 1
OUTD=/mnt/data/suhlee/g-plan-20261227/out_g_headfeat_data
mkdir -p "$OUTD"
exec 9>"$OUTD/queue.lock"
if ! flock -n 9; then
  echo "HEADFEAT_DATA_QUEUE_ALREADY_RUNNING $(date -Is)"
  exit 0
fi
export CUDA_HOME=$HOME/carla-work/cuda-redist/cuda-home
export PATH=$HOME/carla-work/venv-sub/bin:$HOME/carla-work/cuda-redist/gcc14-root/usr/bin:$PATH
export CC=gcc-14 CXX=g++-14
PY=$HOME/carla-work/venv-sub/bin/python
echo "HEADFEAT_DATA_QUEUE_START $(date -Is)"
hostname; whoami
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
read_vram(){ nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d ','; }
wait_free(){
  while true; do
    OTHER=$(pgrep -af "python.*geo_depth" | grep -v geo_depth_g_headfeat_data | grep -v make_headfeat_data || true)
    read -r USED TOTAL <<< "$(read_vram)"
    LIMIT=$((TOTAL / 2))
    if [ -z "$OTHER" ] && [ -n "$USED" ] && [ "$USED" -le "$LIMIT" ]; then break; fi
    echo "WAIT vram=${USED}/${TOTAL}MiB limit=${LIMIT} other=[$OTHER] $(date -Is)"
    sleep 60
  done
  echo "HEADFEAT_DATA_FREE $(date -Is)"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
}
watcher(){
  while true; do
    read -r USED TOTAL <<< "$(read_vram)"
    if [ -n "$TOTAL" ] && [ $((TOTAL - USED)) -lt 6144 ]; then
      echo "VRAM_FREE_UNDER_6GB used=$USED total=$TOTAL $(date -Is)"
      pkill -f "geo_depth_g_headfeat_data.py --stage"
      pkill -f "make_headfeat_data_summary_media.py"
      exit 0
    fi
    sleep 15
  done
}
run_stage(){
  # $1=이름 $2=타임아웃초 나머지=명령
  local name=$1 tmo=$2; shift 2
  echo "STAGE $name START $(date -Is)"
  timeout "$tmo" "$@" > "$OUTD/stage_${name}.log" 2>&1
  local rc=$?
  echo "STAGE $name DONE rc=$rc $(date -Is)"
  tail -n 8 "$OUTD/stage_${name}.log"
  return $rc
}
for attempt in $(seq 1 60); do
  wait_free
  watcher & WATCH=$!
  ok=1
  run_stage equiv 3600 $PY -u code/geo_depth_g_headfeat_data.py --stage equiv || ok=0
  if [ $ok -eq 1 ]; then
    echo "STAGE cache_weather START $(date -Is)"
    CPIDS=""
    for w in 0 1 2 3; do
      timeout 14400 $PY -u code/geo_depth_g_headfeat_data.py --stage cache_weather --wid $w --nworkers 4 \
        > "$OUTD/stage_cache_weather_w${w}.log" 2>&1 &
      CPIDS="$CPIDS $!"
    done
    for pid in $CPIDS; do wait $pid || ok=0; done
    for w in 0 1 2 3; do tail -n 2 "$OUTD/stage_cache_weather_w${w}.log"; done
    grep -q "DONE\|worker.*DONE" "$OUTD/stage_cache_weather_w0.log" || true
    # 캐시 누락이 남으면 학습이 실패하므로 여기서 확인한다
    timeout 14400 $PY -u code/geo_depth_g_headfeat_data.py --stage cache_weather --wid 0 --nworkers 1 \
      > "$OUTD/stage_cache_weather_check.log" 2>&1 || ok=0
    tail -n 3 "$OUTD/stage_cache_weather_check.log"
    echo "STAGE cache_weather DONE ok=$ok $(date -Is)"
  fi
  for arm in feat_age feat_view data_weather800 data_weather_prop; do
    if [ $ok -eq 1 ]; then
      run_stage "train_${arm}" 21600 $PY -u code/geo_depth_g_headfeat_data.py --stage train --arm $arm || ok=0
    fi
    if [ $ok -eq 1 ]; then
      run_stage "eval_${arm}" 7200 $PY -u code/geo_depth_g_headfeat_data.py --stage eval --arm $arm || ok=0
    fi
    if [ $ok -eq 1 ]; then
      # 팔별 부분 요약·미디어 (중간 보고용, 최종 단계에서 재생성)
      run_stage "summary_partial_${arm}" 3600 $PY -u code/make_headfeat_data_summary_media.py || ok=0
    fi
  done
  if [ $ok -eq 1 ]; then
    run_stage summary_media 3600 $PY -u code/make_headfeat_data_summary_media.py || ok=0
  fi
  kill $WATCH 2>/dev/null
  if [ $ok -eq 1 ]; then
    echo "HEADFEAT_DATA_ALL_DONE $(date -Is)"
    ls -lh "$OUTD"/summary_headfeat_data_final.json "$OUTD"/report_auto.md \
      "$OUTD"/contact_gt_base_*.jpg "$OUTD"/gt_vs_*_s1.mp4
    cat "$OUTD/report_auto.md"
    echo "FOLLOWUP: 사진·영상 확인, 의견 작성, Space 로그, sub1-depth-camera 커밋, Lee 보고"
    exit 0
  fi
  echo "HEADFEAT_DATA_RETRY attempt=$attempt $(date -Is)"
  sleep 60
done
echo "HEADFEAT_DATA_QUEUE_EXHAUSTED $(date -Is)"
exit 1
