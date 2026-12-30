#!/bin/bash
# G2 FLUX queue on sub1: wait VRAM used<=48943MiB, guard free<6144MiB kills own only.
ROOT=/mnt/data/suhlee/g2-flux-20261230
mkdir -p $ROOT/logs
exec >> $ROOT/logs/g2_queue.log 2>&1
echo "queue start $(date '+%F %T %Z')"
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  echo "wait_vram used=${used}MiB $(date '+%T')"
  [ "$used" -le 48943 ] && break
  sleep 30
done
/home/suhlee/carla-work/venv-sub/bin/python -c "import sentencepiece" 2>/dev/null || /home/suhlee/carla-work/venv-sub/bin/pip install -q sentencepiece
/home/suhlee/carla-work/venv-sub/bin/python -u $ROOT/code/g2_flux.py &
pid=$!
while kill -0 $pid 2>/dev/null; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
  if [ "$free" -lt 6144 ]; then echo "GUARD free=${free}MiB kill own $pid"; kill $pid; break; fi
  sleep 10
done
wait $pid; echo "g2 exit=$? $(date '+%F %T %Z')"
