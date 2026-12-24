#!/usr/bin/env bash
# 서브1 Instant NuRec 바뀐 카메라 실험: 수집 -> 변환 -> pa-multiview 3대/5대.
# Lee 규칙: jk 우선. GPU 사용률 5% 이하 + 다른 사용자 compute app 없을 때만 시작.
set -euo pipefail
cd ~/carla-work

util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader || true)
echo "gpu_util=${util}% apps: ${apps}"
if [ "$util" -gt 5 ] || [ -n "$apps" ]; then
  echo "GPU_BUSY: 다른 사용자 작업이 있어 시작하지 않음"
  exit 3
fi

# CARLA 1.0 서버 기동 (PoolSize는 측정 조건이라 메인과 동일하게 유지)
cd ~/carla-1.0/Carla-1.0-Linux-Shipping
DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low \
  -carla-rpc-port=2000 -nosound \
  '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' \
  > ~/carla-work/nurec-carla-server.log 2>&1 &
CARLA_PID=$!
cleanup() { kill "$CARLA_PID" 2>/dev/null || true; }
trap cleanup EXIT
sleep 45

cd ~/carla-work
~/carla-work/venv10/bin/python nurec-prep/collect_nurec.py \
  --out nurec-data/town10_clear --map Town10HD_Opt --weather ClearNoon \
  --traffic 12 --clips 1
cleanup
trap - EXIT
sleep 5
pgrep -af CarlaUnreal || echo "CARLA_STOPPED"

cd ~/carla-work/instant-nurec
# 서브1에서 huggingface.co SSL 인증서 검증이 실패해(사내 프록시 추정)
# 가중치는 Mac에서 받아 복사한 로컬 파일을 쓴다.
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

echo "=== pa-multiview 3cam zero-shot ==="
.venv/bin/python run_inference.py --model pa-multiview \
  --ncore-path ~/carla-work/nurec-data/town10_ncore3/carla_town10_clip00_3cam.json \
  --output-dir ~/carla-work/nurec-out3 --merge
echo "=== pa-multiview 5cam zero-shot ==="
.venv/bin/python run_inference.py --model pa-multiview \
  --ncore-path ~/carla-work/nurec-data/town10_ncore5/carla_town10_clip00_5cam.json \
  --output-dir ~/carla-work/nurec-out5 --merge \
  --camera-id camera_front_wide_120fov \
  --camera-id camera_cross_left_120fov \
  --camera-id camera_cross_right_120fov \
  --camera-id camera_rear_left_70fov \
  --camera-id camera_rear_right_70fov
find ~/carla-work/nurec-out3 ~/carla-work/nurec-out5 -type f | head -30
echo NUREC_PIPELINE_OK
