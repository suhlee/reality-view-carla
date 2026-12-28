#!/bin/bash
# (깊이센서) 메인 C안 768 네이티브 파이프라인 (2026-12-28)
set -e
cd ~/carla-work
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=venv-sdxl/bin/python
DS=b-depth-dataset-depth
PREP=/mnt/data/c-direct-prep
CACHE=c-depth-cache
IDS="town15_clear_frame_000010,town15_clear_frame_000082,town15_clear_frame_000124,town15_clear_frame_000163,town15_clear_frame_000205,town15_clear_frame_000247,town10_rain_frame_000010,town10_rain_frame_000037,town10_rain_frame_000064,town10_rain_frame_000094,town10_rain_frame_000121,town10_rain_frame_000154,town10_clear_frame_000010,town12_clear_frame_000034,town12_cloudy_frame_000199"
DISP=$($PY -c "
import json
m=json.load(open('$DS/manifest.json'))['pairs']
ids=[p['id'] for p in m if p['split']=='disp'][30:80]
print(','.join(ids))")
echo "START $(date '+%F %T')"
if [ ! -f c768-train/train_summary.json ]; then
  $PY c768_native.py train --prep $PREP --cache $CACHE \
    --cache768 c768-cache --out c768-train --steps 2424
fi
echo "TRAIN DONE $(date '+%F %T')"
ev() {  # out cond guidance seed cond_hw ids
  if [ ! -f "$1/metrics.json" ]; then
    $PY c768_native.py eval --dataset $DS --prep $PREP --cache $CACHE \
      --train-out c768-train --out "$1" --pair-ids "$6" \
      --cond-scale "$2" --guidance "$3" --seed "$4" --cond-hw "$5"
  fi
}
for cs in 0.0 0.6; do for seed in 0 1; do
  ev "c768-eval15-g3-cond$cs-seed$seed" $cs 3.0 $seed 108x192 "$IDS"
  ev "c768-eval15-g7-cond$cs-seed$seed" $cs 7.0 $seed 108x192 "$IDS"
done; done
# 조건 해상도 분리: 같은 체크포인트, 조건만 72x128 (잔차 확대)
for seed in 0 1; do
  ev "c768-eval15-g3-cond0.6-seed$seed-cond72" 0.6 3.0 $seed 72x128 "$IDS"
done
ev c768-eval-disp50 0.6 3.0 0 108x192 "$DISP"
echo "EVAL DONE $(date '+%F %T')"
$PY c_reverify.py media --out c768-media \
  --cols "c768g3:c768-eval15-g3-cond0.6-seed0,c768g7:c768-eval15-g7-cond0.6-seed0,cond72:c768-eval15-g3-cond0.6-seed0-cond72" \
  --disp c768-eval-disp50 --label "C768native g3"
ffmpeg -y -v error -framerate 10 -i c768-media/frames/f%03d.png \
  -vf scale=1024:288 -c:v libx264 -pix_fmt yuv420p \
  -movflags +faststart c768-media/gt_vs_c768.mp4
ffprobe -v error -select_streams v:0 -show_entries \
  stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames \
  -of default=noprint_wrappers=1 c768-media/gt_vs_c768.mp4
echo "ALL DONE $(date '+%F %T')"
