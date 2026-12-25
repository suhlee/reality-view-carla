#!/usr/bin/env bash
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
OUT=/mnt/data/suhlee/nurec-expand-3cam/data-raw
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader || true)
if [ "$util" -gt 5 ] || [ -n "$apps" ]; then echo GPU_BUSY; exit 3; fi
rm -rf $OUT/train71 $OUT/train74
cd ~/carla-1.0/Carla-1.0-Linux-Shipping
DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low -carla-rpc-port=2000 -nosound '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' > /mnt/data/suhlee/nurec-expand-3cam/logs/carla_recollect.log 2>&1 &
P=$!; trap 'kill $P 2>/dev/null; sleep 5; pkill -9 -f carla-rpc-port=2000' EXIT
sleep 45
~/carla-work/venv10/bin/python $BASE/scripts/collect_recollect.py --out $OUT --only train71,train74
echo RECOLLECT_EXIT=$?
