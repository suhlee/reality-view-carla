#!/usr/bin/env bash
# 서브2 Instant NuRec 바뀐 카메라 실험: 수집 -> 변환 -> pa-multiview 3대/5대 -> GT 렌더.
# Lee 규칙: GPU 사용률/VRAM 사용 각 50% 이하, footprint 300GB 이내.
set -euo pipefail
cd ~/carla-work
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)
echo "gpu_util=${util}% vram=${used}/${total}MiB"
if [ "$util" -gt 50 ] || [ "$used" -gt $((total/2)) ]; then
  echo "GPU_BUSY: Lee 50% 규칙 초과, 시작하지 않음"; exit 3
fi
cd ~/carla-1.0/Carla-1.0-Linux-Shipping
DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low \
  -carla-rpc-port=2000 -nosound \
  '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' \
  > ~/carla-work/nurec-carla-server.log 2>&1 &
CARLA_PID=$!
cleanup() { kill "$CARLA_PID" 2>/dev/null || true; pkill -f "CarlaUnreal.*carla-rpc-port=2000" 2>/dev/null || true; }
trap cleanup EXIT
sleep 60
ss -ltn | grep :2000 || { echo CARLA_PORT_NOT_UP; tail -30 ~/carla-work/nurec-carla-server.log; exit 4; }
cd ~/carla-work
~/carla-work/venv10/bin/python nurec-prep/collect_nurec.py \
  --out nurec-data/town10_clear --map Town10HD_Opt --weather ClearNoon \
  --traffic 12 --clips 1 --port 2000
cleanup
trap - EXIT
sleep 5
cd ~/carla-work/instant-nurec
export INSTANT_NUREC_FULL_PT=~/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth
.venv/bin/python ~/carla-work/nurec-prep/carla_to_ncore.py \
  --clip ~/carla-work/nurec-data/town10_clear/clip00 \
  --out ~/carla-work/nurec-data/town10_ncore3 \
  --sequence-id carla_town10_clip00_3cam \
  --cameras camera_front_wide_120fov,camera_cross_left_120fov,camera_cross_right_120fov
.venv/bin/python ~/carla-work/nurec-prep/carla_to_ncore.py \
  --clip ~/carla-work/nurec-data/town10_clear/clip00 \
  --out ~/carla-work/nurec-data/town10_ncore5 \
  --sequence-id carla_town10_clip00_5cam
time .venv/bin/python run_inference.py --model pa-multiview \
  --ncore-path ~/carla-work/nurec-data/town10_ncore3/carla_town10_clip00_3cam.json \
  --output-dir ~/carla-work/nurec-out3 --merge
time .venv/bin/python run_inference.py --model pa-multiview \
  --ncore-path ~/carla-work/nurec-data/town10_ncore5/carla_town10_clip00_5cam.json \
  --output-dir ~/carla-work/nurec-out5 --merge \
  --camera-id camera_front_wide_120fov \
  --camera-id camera_cross_left_120fov \
  --camera-id camera_cross_right_120fov \
  --camera-id camera_rear_left_70fov \
  --camera-id camera_rear_right_70fov
.venv/bin/python ~/carla-work/nurec-prep/render_gt.py
echo NUREC_PIPELINE_OK
