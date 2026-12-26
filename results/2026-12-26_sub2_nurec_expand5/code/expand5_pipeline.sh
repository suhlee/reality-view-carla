#!/usr/bin/env bash
# 서브2 NuRec 5대 데이터 확대 A팔 전체 파이프라인 (2026-12-26 Lee 지시)
# 단계별 마커로 재개 가능. nvdiffrast 산출물 연구격리.
set -uo pipefail
WORK=~/carla-work/nurec-expand5
BASE=/mnt/hdd/suhlee/nurec-expand5
DATA=/mnt/hdd/suhlee/nurec-expand5-data
PILOT=/mnt/hdd/suhlee/nurec-20261225/finetune-pilot
mkdir -p "$WORK/logs" "$BASE"/{configs,manifests,runs,eval/render,media} "$BASE/ncore-expand5"
STATUS="$WORK/status.log"
mark(){ echo "$(date '+%F %T %Z') $*" | tee -a "$STATUS"; }
gpu_guard(){
  read -r UTIL USED TOTAL <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | tr ',' ' ')"
  echo "gpu pre-check util=${UTIL}% vram=${USED}/${TOTAL}MiB"
  awk -v u="$UTIL" -v m="$USED" -v t="$TOTAL" 'BEGIN{exit !(u<=50 && m/t<=0.5)}' || { echo "GPU rule exceeded, abort stage"; return 2; }
}
stage_done(){ [ -f "$WORK/done_$1" ]; }
stage_ok(){ touch "$WORK/done_$1"; mark "STAGE_OK $1"; }
fail(){ mark "STAGE_FAIL $1 rc=$2"; exit "$2"; }

mark "PIPELINE_START pid=$$"
df -h / /mnt/hdd | tail -n +2; du -sh ~/carla-work /mnt/hdd/suhlee 2>/dev/null
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv

# ---- 1) collect train21-100 ----
if ! stage_done collect; then
  mark "STAGE collect start"
  bash "$WORK/run_expand_collect.sh" > "$WORK/logs/collect.log" 2>&1; rc=$?
  tail -5 "$WORK/logs/collect.log"
  # retry failed clips once
  FAILED=$(python3 -c "
import json,os
p='$DATA/manifest.json'
m=json.load(open(p)) if os.path.exists(p) else {}
print(','.join(sorted(k for k,v in m.items() if v.get('status')!='ok')))")
  if [ -n "$FAILED" ]; then
    mark "collect retry failed: $FAILED"
    bash "$WORK/run_expand_collect.sh" --only "$FAILED" > "$WORK/logs/collect_retry.log" 2>&1; rc=$?
    tail -5 "$WORK/logs/collect_retry.log"
  fi
  python3 - <<'PY' || fail collect_manifest 6
import json
m=json.load(open("/mnt/hdd/suhlee/nurec-expand5-data/manifest.json"))
ok=[k for k,v in m.items() if v.get("status")=="ok"]
bad=[(k,v.get("error")) for k,v in m.items() if v.get("status")!="ok"]
print(f"collect manifest ok={len(ok)}/80 failed={bad}")
import statistics
print("dist_m median",statistics.median(v["distance_m"] for v in m.values() if v.get("status")=="ok"))
assert len(ok)>=76, "too many failed clips"
PY
  stage_ok collect
fi

# ---- 2) convert + manifests + configs ----
if ! stage_done convert; then
  mark "STAGE convert start"
  cd ~/carla-work/instant-nurec
  for i in $(seq 21 100); do
    clip=$(printf "train%02d" "$i")
    if [ -f "$BASE/ncore-expand5/carla_expand5_${clip}.json" ]; then echo "$clip already converted"; continue; fi
    .venv/bin/python ~/carla-work/nurec-prep/carla_to_ncore.py \
      --clip "$DATA/${clip}/clip00" --out "$BASE/ncore-expand5" \
      --sequence-id "carla_expand5_${clip}" >> "$WORK/logs/convert.log" 2>&1 \
      || fail "convert_$clip" $?
    echo "converted $clip $(date '+%T')"
  done
  ls "$BASE/ncore-expand5"/*.json | wc -l
  # manifests: existing 20 + new 80; val identical to baseline
  cat "$PILOT/manifests/train.lst" > "$BASE/manifests/train100.lst"
  for i in $(seq 21 100); do
    printf "%s/ncore-expand5/carla_expand5_train%02d.json\n" "$BASE" "$i" >> "$BASE/manifests/train100.lst"
  done
  cp "$PILOT/manifests/val.lst" "$BASE/manifests/val.lst"
  wc -l "$BASE/manifests/train100.lst" "$BASE/manifests/val.lst"
  # configs: diff only manifest/epoch/run_name/init/out_dir/profile
  sed -e "s|out_dir: .*|out_dir: $BASE/runs|" \
      -e "s|reference_profile: .*|reference_profile: carla-5cam504-depthonly-expand5-v1|" \
      -e "s|run_name: .*|run_name: carla-5cam504-context-depthonly-expand5-800|" \
      -e "s|ncore_json_list_path: .*/train.lst|ncore_json_list_path: $BASE/manifests/train100.lst|" \
      -e "s|ncore_json_list_path: .*/val.lst|ncore_json_list_path: $BASE/manifests/val.lst|" \
      -e "s|max_epochs: 40|max_epochs: 8  # expand5: 100 clips x 8 epochs = 800 steps (same steps as baseline)|" \
      "$PILOT/configs/carla_5cam504_context_depthonly_pilot800.yaml" \
      > "$BASE/configs/carla_5cam504_context_depthonly_expand5_800.yaml"
  sed -e "s|out_dir: .*|out_dir: $BASE/runs|" \
      -e "s|reference_profile: .*|reference_profile: carla-5cam504-render-stage2-expand5-v1|" \
      -e "s|run_name: .*|run_name: carla-5cam504-render-stage2-expand5|" \
      -e "s|ncore_json_list_path: .*/train.lst|ncore_json_list_path: $BASE/manifests/train100.lst|" \
      -e "s|ncore_json_list_path: .*/val.lst|ncore_json_list_path: $BASE/manifests/val.lst|" \
      -e "s|full: .*/last.ckpt|full: $BASE/runs/expand5-stage1-20261226/checkpoints/last.ckpt|" \
      -e "s|max_epochs: 20.*|max_epochs: 4  # expand5: 100 clips x 4 epochs = 400 steps (same steps as baseline)|" \
      "$PILOT/configs/carla_5cam504_render_stage2.yaml" \
      > "$BASE/configs/carla_5cam504_render_stage2_expand5.yaml"
  { echo "=== stage1 config diff vs baseline ==="; diff "$PILOT/configs/carla_5cam504_context_depthonly_pilot800.yaml" "$BASE/configs/carla_5cam504_context_depthonly_expand5_800.yaml" || true
    echo "=== stage2 config diff vs baseline ==="; diff "$PILOT/configs/carla_5cam504_render_stage2.yaml" "$BASE/configs/carla_5cam504_render_stage2_expand5.yaml" || true
  } | tee "$WORK/logs/config_diff.log"
  du -sh "$DATA" "$BASE/ncore-expand5"
  stage_ok convert
fi

# ---- 3) train stage1 800 steps ----
train_stage(){
  local name="$1" config="$2" run_id="$3"
  if stage_done "$name"; then return 0; fi
  mark "STAGE $name start run_id=$run_id"
  gpu_guard || fail "$name" 2
  export CUDA_HOME=$PILOT/cuda-12.8
  export PATH=$CUDA_HOME/bin:$PATH
  export PYTHONUNBUFFERED=1
  export INSTANT_NUREC_RUN_ID="$run_id"
  cd ~/carla-work/instant-nurec
  .venv/bin/instant-nurec-train --config "$config" > "$WORK/logs/${name}.log" 2>&1; rc=$?
  tail -20 "$WORK/logs/${name}.log"
  [ $rc -eq 0 ] || fail "$name" $rc
  ls -la "$BASE/runs/$run_id/checkpoints/"
  stage_ok "$name"
}
train_stage train_stage1 "$BASE/configs/carla_5cam504_context_depthonly_expand5_800.yaml" expand5-stage1-20261226
train_stage train_stage2 "$BASE/configs/carla_5cam504_render_stage2_expand5.yaml" expand5-stage2-20261226

# ---- 4) export + eval 5 arms x val01-04, cap 8M ----
if ! stage_done eval; then
  mark "STAGE eval start"
  gpu_guard || fail eval 2
  cd ~/carla-work/instant-nurec
  BASE_PTH=$HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth
  export_arm(){
    local arm="$1" ckpt="$2"
    if [ ! -f "$BASE/eval/${arm}.pth" ]; then
      .venv/bin/python "$PILOT/eval/export_ckpt.py" --ckpt "$ckpt" --base "$BASE_PTH" \
        --out "$BASE/eval/${arm}.pth" >> "$WORK/logs/export.log" 2>&1 || fail "export_$arm" $?
    fi
    echo "exported $arm from $ckpt"
  }
  export_arm expand_stage1_800 "$BASE/runs/expand5-stage1-20261226/checkpoints/last.ckpt"
  for s in 100 200 300 400; do
    ck=$(ls "$BASE/runs/expand5-stage2-20261226/checkpoints/"*step=step=${s}.ckpt 2>/dev/null | head -1)
    [ -n "$ck" ] || ck="$BASE/runs/expand5-stage2-20261226/checkpoints/last.ckpt"
    export_arm "expand_stage2_${s}" "$ck"
  done
  CAMS="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov --camera-id camera_rear_left_70fov --camera-id camera_rear_right_70fov"
  for v in val01 val02 val03 val04; do
    for arm in expand_stage1_800 expand_stage2_100 expand_stage2_200 expand_stage2_300 expand_stage2_400; do
      if [ -f "$BASE/eval/render/${v}/${arm}_${v}_metrics.json" ]; then echo "skip $arm $v (done)"; continue; fi
      echo "=== $v $arm infer 8m $(date '+%T') ===" | tee -a "$WORK/logs/eval.log"
      export INSTANT_NUREC_FULL_PT="$BASE/eval/${arm}.pth"
      .venv/bin/python run_inference.py --model pa-multiview \
        --ncore-path "$PILOT/ncore-pilot/carla_pilot_${v}.json" \
        --output-dir "$BASE/eval/out8m_${arm}_${v}" --merge --n-gaussians 8000000 $CAMS \
        >> "$WORK/logs/eval.log" 2>&1 || fail "infer_${arm}_${v}" $?
      .venv/bin/python "$PILOT/eval/eval_render.py" \
        --ply "$BASE/eval/out8m_${arm}_${v}/*/*/*/*.ply" \
        --clip "/mnt/hdd/suhlee/nurec-pilot-data/${v}/clip00" \
        --out "$BASE/eval/render/${v}" --tag "${arm}_${v}" \
        >> "$WORK/logs/eval.log" 2>&1 || fail "render_${arm}_${v}" $?
      grep "EVAL_OK ${arm}_${v}" "$WORK/logs/eval.log" | tail -1
      rm -rf "$BASE/eval/out8m_${arm}_${v}"   # PLY ~557M each; metrics+renders retained
    done
  done
  stage_ok eval
fi

# ---- 5) aggregate + media ----
if ! stage_done media; then
  mark "STAGE media start"
  ~/carla-work/instant-nurec/.venv/bin/python "$WORK/aggregate_media.py" \
    > "$WORK/logs/aggregate_media.log" 2>&1; rc=$?
  tail -40 "$WORK/logs/aggregate_media.log"
  [ $rc -eq 0 ] || fail media $rc
  stage_ok media
fi

mark "PIPELINE_DONE"
du -sh "$DATA" "$BASE" ~/carla-work /mnt/hdd/suhlee
df -h / /mnt/hdd | tail -n +2
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
if pgrep -af "CarlaUnreal.*carla-rpc-port=2000"; then echo CARLA_STILL_RUNNING; else echo CARLA_STOPPED; fi
