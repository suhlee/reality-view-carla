#!/usr/bin/env bash
# 대조군: 같은 핀홀 수집 데이터를 FTheta 다항식으로 선언해 같은 레시피 학습.
# 네이티브 핀홀 선언 학습이 붕괴해, 선언 경로 문제인지 분포/레시피 문제인지 분리.
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
SRC=/mnt/data/suhlee/nurec-pinhole-20261226
WORK=/mnt/data/suhlee/nurec-pinhole-ftheta-20261226
source $BASE/scripts/env.sh
export HF_HUB_OFFLINE=1
mkdir -p $WORK/ncore $WORK/manifests $WORK/runs $WORK/eval $WORK/logs $WORK/scripts
PY=$HOME/carla-work/instant-nurec/.venv/bin/python
echo "=== FTHETA CONTROL START ==="; date
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
cd ~/carla-work/instant-nurec
for id in $(python3 -c "
import json
m=json.load(open('$SRC/data-raw/manifest.json'))
print(' '.join(sorted(k for k,v in m.items() if v.get('status')=='ok')))"); do
  if [ ! -f "$WORK/ncore/carla_sub1_${id}_pinftheta.json" ]; then
    $PY $SRC/scripts/carla_to_ncore_pinhole.py \
      --clip $SRC/data-raw/$id/clip00 --out $WORK/ncore \
      --sequence-id carla_sub1_${id}_pinftheta --declare ftheta-poly \
      > $WORK/logs/convert_${id}.log 2>&1 || echo "CONVERT_FAIL $id"
  fi
done
echo CONVERT_DONE; date; ls $WORK/ncore/*.json | wc -l
python3 - <<'PY'
import json
SRC = "/mnt/data/suhlee/nurec-pinhole-20261226"
WORK = "/mnt/data/suhlee/nurec-pinhole-ftheta-20261226"
m = json.load(open(f"{SRC}/data-raw/manifest.json"))
for name, split in (("train100", "train"), ("val", "val")):
    ids = sorted(k for k, v in m.items() if v.get("status") == "ok" and v["split"] == split)
    with open(f"{WORK}/manifests/{name}.lst", "w") as f:
        for i in ids:
            f.write(f"{WORK}/ncore/carla_sub1_{i}_pinftheta.json\n")
    print(name, len(ids))
PY
sed -e "s|$SRC/manifests/train100.lst|$WORK/manifests/train100.lst|" \
    -e "s|$SRC/manifests/val.lst|$WORK/manifests/val.lst|" \
    -e "s|out_dir: $SRC/runs|out_dir: $WORK/runs|" \
    -e "s|run_name: carla-3cam504-context-pinhole800|run_name: carla-3cam504-context-pinftheta800|" \
    $SRC/scripts/carla_3cam504_context_pinhole800.yaml \
    > $WORK/scripts/carla_3cam504_context_pinftheta800.yaml
sed -e "s|$SRC/manifests/train100.lst|$WORK/manifests/train100.lst|" \
    -e "s|$SRC/manifests/val.lst|$WORK/manifests/val.lst|" \
    -e "s|out_dir: $SRC/runs|out_dir: $WORK/runs|" \
    -e "s|run_name: carla-3cam504-render-pinhole-bg05|run_name: carla-3cam504-render-pinftheta-bg05|" \
    -e "s|full: $SRC/runs/phase1-pinhole-20261226/checkpoints/last.ckpt|full: $WORK/runs/phase1-pinftheta-20261226/checkpoints/last.ckpt|" \
    $SRC/scripts/carla_3cam504_render_pinhole_bg05.yaml \
    > $WORK/scripts/carla_3cam504_render_pinftheta_bg05.yaml
diff $SRC/scripts/carla_3cam504_context_pinhole800.yaml \
     $WORK/scripts/carla_3cam504_context_pinftheta800.yaml || true
diff $SRC/scripts/carla_3cam504_render_pinhole_bg05.yaml \
     $WORK/scripts/carla_3cam504_render_pinftheta_bg05.yaml || true

if [ ! -f $WORK/runs/phase1-pinftheta-20261226/checkpoints/last.ckpt ]; then
  echo "=== TRAIN stage1 ftheta ==="; date
  # Lee 규칙: GPU 0%면 타인 VRAM 있어도 가능. run_train.sh의 app 존재
  # 차단 대신 사용률만 확인하고 직접 학습한다.
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
  echo "pre-train gpu_util=${util}%"
  if [ "$util" -gt 5 ]; then echo GPU_BUSY; exit 3; fi
  export INSTANT_NUREC_RUN_ID=phase1-pinftheta-20261226
  (cd ~/carla-work/instant-nurec && .venv/bin/instant-nurec-train --config $WORK/scripts/carla_3cam504_context_pinftheta800.yaml)
  echo "TRAIN_STAGE1_DONE rc=$?"; date
fi
if [ ! -f $WORK/runs/phase2-pinftheta-bg05-20261226/checkpoints/last.ckpt ]; then
  echo "=== TRAIN stage2 ftheta bg0.5 ==="; date
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
  echo "pre-train gpu_util=${util}%"
  if [ "$util" -gt 5 ]; then echo GPU_BUSY; exit 3; fi
  export INSTANT_NUREC_RUN_ID=phase2-pinftheta-bg05-20261226
  (cd ~/carla-work/instant-nurec && .venv/bin/instant-nurec-train --config $WORK/scripts/carla_3cam504_render_pinftheta_bg05.yaml)
  echo "TRAIN_STAGE2_DONE rc=$?"; date
fi
cd ~/carla-work/instant-nurec
for step in 100 200 300 400; do
  ep=$((step/100-1)); printf -v ep2 "%02d" $ep
  ck="$WORK/runs/phase2-pinftheta-bg05-20261226/checkpoints/epoch=epoch=${ep2}-step=step=${step}.ckpt"
  [ "$step" = 400 ] && ck="$WORK/runs/phase2-pinftheta-bg05-20261226/checkpoints/last.ckpt"
  out="$WORK/eval/pinhole_bg05_${step}.pth"
  [ -f "$out" ] || $PY $BASE/scripts/export_ckpt.py --ckpt "$ck" \
    --base $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth \
    --out "$out" || echo "EXPORT_FAIL $step"
done
echo EXPORT_DONE; date
CAMS="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov"
run_eval () {
  local step=$1 tag=pinhole_$1_$2
  export SIZECAP_SCALE_MAX=$3 SIZECAP_SHIFT=$4
  export INSTANT_NUREC_FULL_PT=$WORK/eval/pinhole_bg05_${step}.pth
  for v in val01 val02 val03 val04; do
    if [ ! -f "$WORK/eval/render_${v}/${tag}_${v}_metrics.json" ]; then
      echo "=== $v $tag ==="; date
      $PY $BASE/scripts/run_inference_sizecap.py --model pa-multiview \
        --ncore-path $WORK/ncore/carla_sub1_${v}_pinftheta.json \
        --output-dir $WORK/eval/out_${tag}_${v} \
        --merge --n-gaussians 8000000 $CAMS || { echo "INFER_FAIL $v $tag"; continue; }
      $PY $BASE/scripts/eval_render.py --ply "$WORK/eval/out_${tag}_${v}/*/*/*/*.ply" \
        --clip $SRC/data-raw/${v}/clip00 --out $WORK/eval/render_${v} \
        --tag ${tag}_${v} || echo "RENDER_FAIL $v $tag"
      $PY $BASE/scripts/ply_stats.py --ply "$WORK/eval/out_${tag}_${v}/*/*/*/*.ply" \
        --tag ${tag}_${v} > $WORK/eval/render_${v}/${tag}_${v}_ply.json || true
      rm -rf "$WORK/eval/out_${tag}_${v}"
    else echo "skip $v $tag"; fi
  done
}
for step in 100 200 300 400; do
  run_eval $step cap004 0.006 -0.88509
  run_eval $step cap006 0.009 -1.2901
done
PINHOLE_WORK=$WORK PINHOLE_DATA=$SRC $PY $SRC/scripts/aggregate_pinhole.py
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
du -sh $WORK
echo DRIVER_FTHETA_ALL_DONE; date
