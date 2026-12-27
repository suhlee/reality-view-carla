#!/usr/bin/env bash
# 서브1 핀홀 직접 수집 실험 파이프라인: 변환 -> stage1(깊이만 800) ->
# stage2(bg0.5 400) -> export -> 평가(cap0.04/0.06, step100-400)
# 기존 최고 레시피와 동일, 데이터만 핀홀 직접 수집본으로 교체.
# usage: driver_pipeline.sh [convert|train|eval|all]
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
WORK=/mnt/data/suhlee/nurec-pinhole-20261226
source $BASE/scripts/env.sh
export HF_HUB_OFFLINE=1
mkdir -p $WORK/ncore $WORK/manifests $WORK/runs $WORK/eval $WORK/logs
PY=$HOME/carla-work/instant-nurec/.venv/bin/python
STAGE=${1:-all}
echo "=== PIPELINE $STAGE START ==="; date
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader

if [ "$STAGE" = convert ] || [ "$STAGE" = all ]; then
  cd ~/carla-work/instant-nurec
  for id in $(python3 -c "
import json
m=json.load(open('$WORK/data-raw/manifest.json'))
ok=[k for k,v in m.items() if v.get('status')=='ok']
print(' '.join(sorted(ok)))"); do
    if [ ! -f "$WORK/ncore/carla_sub1_${id}_pinhole.json" ]; then
      echo "=== convert $id ==="; date
      $PY $WORK/scripts/carla_to_ncore_pinhole.py \
        --clip $WORK/data-raw/$id/clip00 --out $WORK/ncore \
        --sequence-id carla_sub1_${id}_pinhole || echo "CONVERT_FAIL $id"
    fi
  done
  python3 - <<'PY'
import json, os
WORK = "/mnt/data/suhlee/nurec-pinhole-20261226"
m = json.load(open(f"{WORK}/data-raw/manifest.json"))
train = sorted(k for k, v in m.items() if v.get("status") == "ok" and v["split"] == "train")
val = sorted(k for k, v in m.items() if v.get("status") == "ok" and v["split"] == "val")
assert len(train) == 100 and len(val) == 4, (len(train), len(val))
for name, ids in (("train100", train), ("val", val)):
    with open(f"{WORK}/manifests/{name}.lst", "w") as f:
        for i in ids:
            f.write(f"{WORK}/ncore/carla_sub1_{i}_pinhole.json\n")
print("manifests train", len(train), "val", len(val))
PY
  echo CONVERT_DONE; date
fi

# 설정: 기존 expand100 yaml에서 경로/이름만 교체 (레시피 동일성 diff로 기록)
sed -e "s|$BASE/manifests-expand/train100.lst|$WORK/manifests/train100.lst|" \
    -e "s|$BASE/manifests-expand/val.lst|$WORK/manifests/val.lst|" \
    -e "s|out_dir: $BASE/runs|out_dir: $WORK/runs|" \
    -e "s|run_name: carla-3cam504-context-expand100-samesteps800|run_name: carla-3cam504-context-pinhole800|" \
    $BASE/scripts/carla_3cam504_context_expand100_samesteps.yaml \
    > $WORK/scripts/carla_3cam504_context_pinhole800.yaml
sed -e "s|$BASE/manifests-expand/train100.lst|$WORK/manifests/train100.lst|" \
    -e "s|$BASE/manifests-expand/val.lst|$WORK/manifests/val.lst|" \
    -e "s|out_dir: $BASE/runs|out_dir: $WORK/runs|" \
    -e "s|run_name: carla-3cam504-render-expand100-bg05|run_name: carla-3cam504-render-pinhole-bg05|" \
    -e "s|full: $BASE/runs/phase1-expand100-20261225/checkpoints/last.ckpt|full: $WORK/runs/phase1-pinhole-20261226/checkpoints/last.ckpt|" \
    $BASE/scripts/carla_3cam504_render_expand100_bg05.yaml \
    > $WORK/scripts/carla_3cam504_render_pinhole_bg05.yaml
echo "--- config diff stage1 (기존 대비) ---"
diff $BASE/scripts/carla_3cam504_context_expand100_samesteps.yaml \
     $WORK/scripts/carla_3cam504_context_pinhole800.yaml || true
echo "--- config diff stage2 (기존 대비) ---"
diff $BASE/scripts/carla_3cam504_render_expand100_bg05.yaml \
     $WORK/scripts/carla_3cam504_render_pinhole_bg05.yaml || true

if [ "$STAGE" = train ] || [ "$STAGE" = all ]; then
  if [ ! -f $WORK/runs/phase1-pinhole-20261226/checkpoints/last.ckpt ]; then
    echo "=== TRAIN stage1 context depth-only 800 ==="; date
    bash $BASE/scripts/run_train.sh $WORK/scripts/carla_3cam504_context_pinhole800.yaml \
      phase1-pinhole-20261226 $WORK/logs/train_stage1.log
    echo "TRAIN_STAGE1_DONE rc=$?"; date
  else echo "skip stage1"; fi
  if [ ! -f $WORK/runs/phase2-pinhole-bg05-20261226/checkpoints/last.ckpt ]; then
    echo "=== TRAIN stage2 render bg0.5 400 ==="; date
    bash $BASE/scripts/run_train.sh $WORK/scripts/carla_3cam504_render_pinhole_bg05.yaml \
      phase2-pinhole-bg05-20261226 $WORK/logs/train_stage2.log
    echo "TRAIN_STAGE2_DONE rc=$?"; date
  else echo "skip stage2"; fi
fi

if [ "$STAGE" = eval ] || [ "$STAGE" = all ]; then
  cd ~/carla-work/instant-nurec
  for step in 100 200 300 400; do
    ep=$((step/100-1)); printf -v ep2 "%02d" $ep
    ck="$WORK/runs/phase2-pinhole-bg05-20261226/checkpoints/epoch=epoch=${ep2}-step=step=${step}.ckpt"
    [ "$step" = 400 ] && ck="$WORK/runs/phase2-pinhole-bg05-20261226/checkpoints/last.ckpt"
    out="$WORK/eval/pinhole_bg05_${step}.pth"
    [ -f "$out" ] || $PY $BASE/scripts/export_ckpt.py --ckpt "$ck" \
      --base $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth \
      --out "$out" || echo "EXPORT_FAIL $step"
  done
  echo EXPORT_DONE; date
  CAMS="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov"
  run_eval () { # step captag scale_max shift
    local step=$1 tag=pinhole_$1_$2
    export SIZECAP_SCALE_MAX=$3 SIZECAP_SHIFT=$4
    export INSTANT_NUREC_FULL_PT=$WORK/eval/pinhole_bg05_${step}.pth
    for v in val01 val02 val03 val04; do
      if [ ! -f "$WORK/eval/render_${v}/${tag}_${v}_metrics.json" ]; then
        echo "=== $v $tag ==="; date
        $PY $BASE/scripts/run_inference_sizecap.py --model pa-multiview \
          --ncore-path $WORK/ncore/carla_sub1_${v}_pinhole.json \
          --output-dir $WORK/eval/out_${tag}_${v} \
          --merge --n-gaussians 8000000 $CAMS || { echo "INFER_FAIL $v $tag"; continue; }
        $PY $BASE/scripts/eval_render.py --ply "$WORK/eval/out_${tag}_${v}/*/*/*/*.ply" \
          --clip $WORK/data-raw/${v}/clip00 --out $WORK/eval/render_${v} \
          --tag ${tag}_${v} || echo "RENDER_FAIL $v $tag"
        $PY $BASE/scripts/ply_stats.py --ply "$WORK/eval/out_${tag}_${v}/*/*/*/*.ply" \
          --tag ${tag}_${v} > $WORK/eval/render_${v}/${tag}_${v}_ply.json
        rm -rf "$WORK/eval/out_${tag}_${v}"
      else echo "skip $v $tag"; fi
    done
  }
  for step in 100 200 300 400; do
    run_eval $step cap004 0.006 -0.88509
    run_eval $step cap006 0.009 -1.2901
  done
  $PY $WORK/scripts/aggregate_pinhole.py
fi

nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
du -sh $WORK
echo DRIVER_PIPELINE_ALL_DONE; date
