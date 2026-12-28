#!/bin/bash
# 서브1 G안 깊이 960x540 -> 1920x1080 검증 큐 (2026-12-28, Lee 지시)
# 조합 검증(loss_alpha0+scale090) 종료 후 충돌 없이 순차 실행:
# 수집(23런 RGB1920+깊이1920) -> 동등성 -> 캐시 -> 재학습 씨앗0
# -> 평가 -> 1.5M 상한 팔 -> 같은-장면 깊이960 대조 -> 속도 -> 미디어
cd /mnt/data/suhlee/g-plan-20261227 || exit 1
echo "QUEUE_START $(date -Is) host=$(hostname) user=$(whoami)"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
uptime; df -h / /mnt/data | tail -2; free -g | head -2

# 앞 작업(조합 검증 등 suhlee 실험) 종료 대기
while pgrep -f "geo_depth_g_combo_alpha0.py" > /dev/null; do
  echo "WAIT combo $(date -Is)"
  sleep 20
done
echo "COMBO_DONE_OR_ABSENT $(date -Is)"
# 다른 suhlee 실험이 돌고 있으면 그 뒤에 큐 (자기 자신 제외)
while true; do
  OTHER=$(pgrep -af "python.*geo_depth" | grep -v geo_depth_g_depth1920 | grep -v "$$" || true)
  [ -z "$OTHER" ] && break
  echo "WAIT other suhlee experiment: $OTHER $(date -Is)"
  sleep 30
done

check_free(){
  BAD=$(for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do ps -o user= -p $p 2>/dev/null; done | grep -v -x -e ollama -e suhlee | wc -l)
  UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
  echo "check_free bad=$BAD util=$UTIL $(date -Is)"
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
  uptime; free -g | head -2; df -h / /mnt/data | tail -2
  [ "$BAD" -eq 0 ]
}
watcher(){
  while true; do
    for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null); do
      u=$(ps -o user= -p $p 2>/dev/null | tr -d " ")
      if [ -n "$u" ] && [ "$u" != "ollama" ] && [ "$u" != "suhlee" ]; then
        echo "OTHER_USER_APPEARED pid=$p user=$u $(date -Is)"
        pkill -f CarlaUnreal-Linux; pkill -f "collect.py"; pkill -f geo_depth_g_depth1920.py
        exit 0
      fi
    done
    sleep 15
  done
}
check_free || { echo ABORT_BUSY; exit 3; }
watcher & WATCH=$!
trap "kill $WATCH 2>/dev/null; pkill -f CarlaUnreal-Linux" EXIT

export CUDA_HOME=$HOME/carla-work/cuda-redist/cuda-home
export PATH=$HOME/carla-work/venv-sub/bin:$HOME/carla-work/cuda-redist/gcc14-root/usr/bin:$PATH
export CC=gcc-14 CXX=g++-14
PY=$HOME/carla-work/venv-sub/bin/python
OUTD=/mnt/data/suhlee/g-plan-20261227/out_g_depth1920
mkdir -p "$OUTD"

# ---------- 수집 ----------
RUNS="town10_sunset town12_clear town12_cloudy town10_clear town12_sunset town10_rain_tr town10_cloudy town12_rain_tr town15_clear town10_rain town10_disp big_town10_clear_s20 big_town12_clear_s150 big_town10_cloudy_s40 big_town12_cloudy_s200 more_town10_clear_s80 more_town12_clear_s350 more_town10_cloudy_s100 more_town12_clear_s10 more_town10_clear_s140 more_town12_cloudy_s80 more_town10_cloudy_s20 more_town12_clear_s220"
DATA=/mnt/data/suhlee/g-plan-20261227/b-depth-data-rgb1920-depth1920
need_collect=0
for r in $RUNS; do
  want=$(ls /mnt/data/suhlee/g-plan-20261227/b-depth-data-1080/$r 2>/dev/null | grep -c frame_)
  have=$(ls $DATA/$r 2>/dev/null | grep -c frame_)
  echo "existing_depth1920 $r have=$have want1080=$want"
  [ "$have" -lt "$want" ] && need_collect=1
done

if [ "$need_collect" -eq 1 ]; then
  cd ~/carla-1.0/Carla-1.0-Linux-Shipping || exit 1
  DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low -carla-rpc-port=2000 -nosound '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' > /mnt/data/suhlee/g-plan-20261227/carla_depth1920.log 2>&1 &
  for i in $(seq 1 60); do (echo > /dev/tcp/127.0.0.1/2000) 2>/dev/null && break; sleep 3; done
  sleep 5
  cd ~/carla-work || exit 1
  for r in $RUNS; do
    want=$(ls /mnt/data/suhlee/g-plan-20261227/b-depth-data-1080/$r 2>/dev/null | grep -c frame_)
    have=$(ls $DATA/$r 2>/dev/null | grep -c frame_)
    if [ "$have" -ge "$want" ] && [ "$want" -gt 0 ]; then echo "skip $r $have/$want"; continue; fi
    ARGS=$(python3 - "$r" <<'PYEOF'
import json, sys
r = sys.argv[1]
p = json.load(open(f"/mnt/data/suhlee/g-plan-20261227/b-depth-data/{r}/profile.json"))
m = p["map"].split("/")[-1]
a = [f"--frames {p['frames']}", f"--map {m}", f"--weather {p['weather']}",
     f"--spawn-index {p['spawn_index']}", f"--traffic {p['traffic']}",
     f"--traffic-seed {p['traffic_seed']}"]
if p.get("save_stride"):
    a.append(f"--save-stride {p['save_stride']}")
if p.get("save_skip_first"):
    a.append(f"--save-skip-first {p['save_skip_first']}")
if p.get("save_min_dist"):
    a.append(f"--save-min-dist {p['save_min_dist']}")
print(" ".join(a))
PYEOF
)
    echo "COLLECT_DEPTH1920 $r $ARGS $(date -Is)"
    rm -rf $DATA/$r
    timeout 2400 venv10/bin/python collect.py $ARGS \
      --out $DATA/$r \
      --depth --camera-mode fisheye10 --rig surface \
      --rgb-width 1920 --rgb-height 1080 --face-size 768 \
      --depth-width 1920 --depth-height 1080 --depth-face-size 768
    echo "collect_depth1920 $r exit $? frames=$(ls $DATA/$r 2>/dev/null | grep -c frame_) want=$want $(date -Is)"
  done
  pkill -f CarlaUnreal-Linux; sleep 10
  echo "CARLA_STOPPED $(date -Is)"
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  ps aux | grep -i carla | grep -v grep || echo "no carla process"
fi
cd /mnt/data/suhlee/g-plan-20261227 || exit 1
du -sh $DATA 2>/dev/null; df -h / /mnt/data | tail -2

run_stage(){
  name=$1; shift
  echo "STAGE $name START $(date -Is)"
  timeout 21600 $PY -u code/geo_depth_g_depth1920.py "$@" > "$OUTD/stage_$name.log" 2>&1
  ec=$?
  echo "STAGE $name EXIT $ec $(date -Is)"
  tail -5 "$OUTD/stage_$name.log"
  return $ec
}

run_stage pose --stage pose
run_stage equiv --stage equiv || { echo FAIL equiv; exit 4; }
run_stage needed --stage needed

# 캐시 병렬 구축 (씨앗0 스케줄+평가 프레임만)
echo "STAGE cache START $(date -Is)"
WPIDS=""
for w in 0 1 2 3 4 5; do
  timeout 21600 $PY -u code/geo_depth_g_depth1920.py --stage cache --wid $w --nworkers 6 --seeds 0 > "$OUTD/cache_w$w.log" 2>&1 &
  WPIDS="$WPIDS $!"
done
wait $WPIDS  # watcher까지 기다리는 맨 wait 금지 (2026-12-28 실측 버그)
echo "STAGE cache DONE $(date -Is) files=$(ls ~/d1920-cache/*.npz 2>/dev/null | wc -l)"
du -sh ~/d1920-cache 2>/dev/null; df -h / /mnt/data | tail -2
grep -h "DONE\|pts mean" "$OUTD"/cache_w*.log

run_stage train_s0 --stage train --seed 0 || { echo FAIL train; exit 5; }
run_stage eval --stage eval --seeds 0 || { echo FAIL eval; exit 6; }

# 보조 팔: 기존 1.5M 상한, 같은-장면 깊이960 대조
echo "STAGE cache_cap15 START $(date -Is)"
WPIDS=""
for w in 0 1 2 3 4 5; do
  timeout 21600 $PY -u code/geo_depth_g_depth1920.py --stage cache_cap15 --wid $w --nworkers 6 > "$OUTD/cache_cap15_w$w.log" 2>&1 &
  WPIDS="$WPIDS $!"
done
wait $WPIDS
echo "STAGE cache_cap15 DONE $(date -Is) files=$(ls ~/d1920-cache/cap15/*.npz 2>/dev/null | wc -l)"
run_stage eval_cap15 --stage eval_cap15 --seeds 0

echo "STAGE cache_down960 START $(date -Is)"
WPIDS=""
for w in 0 1 2 3 4 5; do
  timeout 21600 $PY -u code/geo_depth_g_depth1920.py --stage cache_down960 --wid $w --nworkers 6 > "$OUTD/cache_down960_w$w.log" 2>&1 &
  WPIDS="$WPIDS $!"
done
wait $WPIDS
echo "STAGE cache_down960 DONE $(date -Is) files=$(ls ~/d1920-cache/down960/*.npz 2>/dev/null | wc -l)"
run_stage eval_down960 --stage eval_down960 --seeds 0

run_stage timing --stage timing
run_stage media --stage media
echo "ALL_DONE $(date -Is)"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
du -sh $DATA "$OUTD" ~/d1920-cache 2>/dev/null
df -h / /mnt/data | tail -2
ls -lh "$OUTD"
