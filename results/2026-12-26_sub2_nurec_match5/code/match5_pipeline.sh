#!/usr/bin/env bash
# 서브2 NuRec 5대 서브1 조건 맞추기 순차 누적 사다리 (2026-12-26 Lee 지시)
# A bg0.5+추론상한0.04 -> B +하늘마스크 -> C +자차마스크 -> D +후방pp240
# 공통: train100/val4, stage1=expand5 last(깊이만 800), stage2 400step/arm,
# 병합상한 800만, 검증4x18 후방GT. nvdiffrast 산출물 연구격리.
set -uo pipefail
WORK=~/carla-work/nurec-match5
BASE=${DATA_ROOT}/nurec-match5
EXP=${DATA_ROOT}/nurec-expand5
PILOT=${DATA_ROOT}/nurec-20261225/finetune-pilot
mkdir -p "$WORK/logs" "$BASE"/{configs,manifests,runs,eval/render,media,ncore-ego,ncore-ego-pp240}
STATUS="$WORK/status.log"
mark(){ echo "$(date '+%F %T %Z') $*" | tee -a "$STATUS"; }
gpu_guard(){
  local tries=0
  while true; do
    read -r UTIL USED TOTAL <<< "$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | tr ',' ' ')"
    echo "gpu pre-check util=${UTIL}% vram=${USED}/${TOTAL}MiB"
    if awk -v u="$UTIL" -v m="$USED" -v t="$TOTAL" 'BEGIN{exit !(u<=50 && m/t<=0.5)}'; then return 0; fi
    tries=$((tries+1)); [ $tries -gt 120 ] && { echo "GPU rule exceeded 60min, abort"; return 2; }
    echo "gpu busy, wait 30s ($tries)"; sleep 30
  done
}
stage_done(){ [ -f "$WORK/done_$1" ]; }
stage_ok(){ touch "$WORK/done_$1"; mark "STAGE_OK $1"; }
fail(){ mark "STAGE_FAIL $1 rc=$2"; exit "$2"; }
raw_clip(){ # train01-20/val01-04 pilot, train21-100 expand5
  local name="$1" num="${1#train}"
  if [[ "$name" == val* ]] || [ "$((10#$num))" -le 20 ]; then
    echo "${DATA_ROOT}/nurec-pilot-data/${name}/clip00"
  else
    echo "${DATA_ROOT}/nurec-expand5-data/${name}/clip00"
  fi
}
mark "PIPELINE_START pid=$$"
df -h / ${DATA_MOUNT} | tail -n +2; du -sh ${DATA_ROOT} 2>/dev/null
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv

# ---- configs ----
if ! stage_done configs; then
  mark "STAGE configs start"
  python3 - <<'PY' || fail configs $?
import os
BASE="${DATA_ROOT}/nurec-match5"; EXP="${DATA_ROOT}/nurec-expand5"
src=open(f"{EXP}/configs/carla_5cam504_render_stage2_expand5.yaml").read()
arms={
 "bg05":          dict(train=f"{EXP}/manifests/train100.lst", val=f"{EXP}/manifests/val.lst", semantic="false"),
 "bg05sky":       dict(train=f"{EXP}/manifests/train100.lst", val=f"{EXP}/manifests/val.lst", semantic="true"),
 "bg05skyego":    dict(train=f"{BASE}/manifests/train100_ego.lst", val=f"{BASE}/manifests/val_ego.lst", semantic="true"),
 "bg05skyegopp240":dict(train=f"{BASE}/manifests/train100_ego_pp240.lst", val=f"{BASE}/manifests/val_ego_pp240.lst", semantic="true"),
}
for arm,cfg in arms.items():
    s=src
    s=s.replace(f"out_dir: {EXP}/runs", f"out_dir: {BASE}/runs")
    s=s.replace("reference_profile: carla-5cam504-render-stage2-expand5-v1",
                f"reference_profile: carla-5cam504-render-stage2-match5-{arm}-v1")
    s=s.replace("run_name: carla-5cam504-render-stage2-expand5",
                f"run_name: carla-5cam504-render-stage2-match5-{arm}")
    s=s.replace(f"ncore_json_list_path: {EXP}/manifests/train100.lst",
                f"ncore_json_list_path: {cfg['train']}")
    s=s.replace(f"ncore_json_list_path: {EXP}/manifests/val.lst",
                f"ncore_json_list_path: {cfg['val']}")
    s=s.replace("semantic_segmentation: false", f"semantic_segmentation: {cfg['semantic']}")
    s=s.replace("background: 0.0",
                "background: 0.5  # [MATCH5 2026-12-26] sub1 bg0.5 condition")
    assert "background: 0.5" in s and cfg["train"] in s and cfg["val"] in s, arm
    open(f"{BASE}/configs/carla_5cam504_render_stage2_match5_{arm}.yaml","w").write(s)
    print("config",arm,"semantic",cfg["semantic"])
PY
  for arm in bg05 bg05sky bg05skyego bg05skyegopp240; do
    echo "=== diff $arm vs expand5 ==="
    diff "$EXP/configs/carla_5cam504_render_stage2_expand5.yaml" \
         "$BASE/configs/carla_5cam504_render_stage2_match5_${arm}.yaml" || true
  done | tee "$WORK/logs/config_diff.log"
  stage_ok configs
fi

train_arm(){
  local arm="$1"
  if stage_done "train_$arm"; then return 0; fi
  mark "STAGE train_$arm start"
  gpu_guard || fail "train_$arm" 2
  export CUDA_HOME=$PILOT/cuda-12.8
  export PATH=$CUDA_HOME/bin:$PATH
  export PYTHONUNBUFFERED=1
  export INSTANT_NUREC_RUN_ID="match5-${arm}-20261226"
  cd ~/carla-work/instant-nurec
  .venv/bin/instant-nurec-train --config "$BASE/configs/carla_5cam504_render_stage2_match5_${arm}.yaml" \
    > "$WORK/logs/train_${arm}.log" 2>&1; rc=$?
  tail -20 "$WORK/logs/train_${arm}.log"
  [ $rc -eq 0 ] || fail "train_$arm" $rc
  ls -la "$BASE/runs/match5-${arm}-20261226/checkpoints/"
  stage_ok "train_$arm"
}

eval_arm(){ # arm val_ncore_dir val_prefix
  local arm="$1" valdir="$2" valprefix="$3"
  if stage_done "eval_$arm"; then return 0; fi
  mark "STAGE eval_$arm start"
  gpu_guard || fail "eval_$arm" 2
  cd ~/carla-work/instant-nurec
  local BASE_PTH=$HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth
  for s in 100 200 300 400; do
    if [ ! -f "$BASE/eval/${arm}_${s}.pth" ]; then
      local ck
      ck=$(ls "$BASE/runs/match5-${arm}-20261226/checkpoints/"*step=step=${s}.ckpt 2>/dev/null | head -1)
      [ -n "$ck" ] || ck="$BASE/runs/match5-${arm}-20261226/checkpoints/last.ckpt"
      .venv/bin/python "$PILOT/eval/export_ckpt.py" --ckpt "$ck" --base "$BASE_PTH" \
        --out "$BASE/eval/${arm}_${s}.pth" >> "$WORK/logs/export.log" 2>&1 || fail "export_${arm}_${s}" $?
      echo "exported ${arm}_${s}"
    fi
  done
  local CAMS="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov --camera-id camera_rear_left_70fov --camera-id camera_rear_right_70fov"
  for v in val01 val02 val03 val04; do
    for variant in cap004_100 cap004_200 cap004_300 cap004_400 uncapped_200 uncapped_400; do
      local step="${variant##*_}" tag="${arm}_${variant}"
      if [ -f "$BASE/eval/render/${v}/${tag}_${v}_metrics.json" ]; then echo "skip $tag $v"; continue; fi
      echo "=== $v $tag infer 8m $(date '+%T') ===" | tee -a "$WORK/logs/eval_${arm}.log"
      export INSTANT_NUREC_FULL_PT="$BASE/eval/${arm}_${step}.pth"
      if [[ "$variant" == cap004_* ]]; then
        export SIZECAP_SCALE_MAX=0.006 SIZECAP_SHIFT=-0.88509
        .venv/bin/python "$WORK/run_inference_sizecap.py" --model pa-multiview \
          --ncore-path "${valdir}/${valprefix}_${v}.json" \
          --output-dir "$BASE/eval/out_${tag}_${v}" --merge --n-gaussians 8000000 $CAMS \
          >> "$WORK/logs/eval_${arm}.log" 2>&1 || fail "infer_${tag}_${v}" $?
      else
        .venv/bin/python run_inference.py --model pa-multiview \
          --ncore-path "${valdir}/${valprefix}_${v}.json" \
          --output-dir "$BASE/eval/out_${tag}_${v}" --merge --n-gaussians 8000000 $CAMS \
          >> "$WORK/logs/eval_${arm}.log" 2>&1 || fail "infer_${tag}_${v}" $?
      fi
      .venv/bin/python "$PILOT/eval/eval_render.py" \
        --ply "$BASE/eval/out_${tag}_${v}/*/*/*/*.ply" \
        --clip "${DATA_ROOT}/nurec-pilot-data/${v}/clip00" \
        --out "$BASE/eval/render/${v}" --tag "${tag}_${v}" \
        >> "$WORK/logs/eval_${arm}.log" 2>&1 || fail "render_${tag}_${v}" $?
      grep "EVAL_OK ${tag}_${v}" "$WORK/logs/eval_${arm}.log" | tail -1
      rm -rf "$BASE/eval/out_${tag}_${v}"
    done
  done
  stage_ok "eval_$arm"
}

# ---- A: bg0.5 + cap0.04 ----
train_arm bg05
eval_arm bg05 "$PILOT/ncore-pilot" "carla_pilot"

# ---- B: + sky ----
if ! stage_done prep_sky; then
  mark "STAGE prep_sky start"
  cd ~/carla-work/instant-nurec
  .venv/bin/python "$WORK/make_sky_aux_match5.py" \
    "$EXP/manifests/train100.lst" "$EXP/manifests/val.lst" \
    > "$WORK/logs/prep_sky.log" 2>&1; rc=$?
  tail -5 "$WORK/logs/prep_sky.log"; [ $rc -eq 0 ] || fail prep_sky $rc
  stage_ok prep_sky
fi
train_arm bg05sky
eval_arm bg05sky "$PILOT/ncore-pilot" "carla_pilot"

# ---- C: + egomask (reconvert 104) ----
convert_set(){ # outdir seqprefix extra_args...
  local outdir="$1" prefix="$2"; shift 2
  cd ~/carla-work/instant-nurec
  local names=""
  for i in $(seq 1 100); do names="$names $(printf 'train%02d' $i)"; done
  names="$names val01 val02 val03 val04"
  for name in $names; do
    if [ -f "${outdir}/${prefix}_${name}.json" ]; then echo "$name already converted"; continue; fi
    .venv/bin/python "$WORK/carla_to_ncore.py" --clip "$(raw_clip $name)" \
      --out "$outdir" --sequence-id "${prefix}_${name}" "$@" \
      >> "$WORK/logs/convert_${prefix}.log" 2>&1 || return $?
    echo "converted ${prefix}_${name} $(date '+%T')"
  done
}
if ! stage_done prep_ego; then
  mark "STAGE prep_ego start"
  convert_set "$BASE/ncore-ego" "carla_match5ego" --ego-mask depth || fail prep_ego $?
  : > "$BASE/manifests/train100_ego.lst"; : > "$BASE/manifests/val_ego.lst"
  for i in $(seq 1 100); do printf "%s/ncore-ego/carla_match5ego_train%02d.json\n" "$BASE" $i >> "$BASE/manifests/train100_ego.lst"; done
  for v in val01 val02 val03 val04; do printf "%s/ncore-ego/carla_match5ego_%s.json\n" "$BASE" $v >> "$BASE/manifests/val_ego.lst"; done
  wc -l "$BASE/manifests/train100_ego.lst" "$BASE/manifests/val_ego.lst"
  grep -m5 "ego mask" "$WORK/logs/convert_carla_match5ego.log" || true
  cd ~/carla-work/instant-nurec
  .venv/bin/python "$WORK/make_sky_aux_match5.py" \
    "$BASE/manifests/train100_ego.lst" "$BASE/manifests/val_ego.lst" \
    > "$WORK/logs/prep_sky_ego.log" 2>&1; rc=$?
  tail -3 "$WORK/logs/prep_sky_ego.log"; [ $rc -eq 0 ] || fail prep_sky_ego $rc
  stage_ok prep_ego
fi
train_arm bg05skyego
eval_arm bg05skyego "$BASE/ncore-ego" "carla_match5ego"

# ---- D: + rear pp240 ----
if ! stage_done prep_pp240; then
  mark "STAGE prep_pp240 start"
  convert_set "$BASE/ncore-ego-pp240" "carla_match5pp" --ego-mask depth --rear-pp-y 240 || fail prep_pp240 $?
  : > "$BASE/manifests/train100_ego_pp240.lst"; : > "$BASE/manifests/val_ego_pp240.lst"
  for i in $(seq 1 100); do printf "%s/ncore-ego-pp240/carla_match5pp_train%02d.json\n" "$BASE" $i >> "$BASE/manifests/train100_ego_pp240.lst"; done
  for v in val01 val02 val03 val04; do printf "%s/ncore-ego-pp240/carla_match5pp_%s.json\n" "$BASE" $v >> "$BASE/manifests/val_ego_pp240.lst"; done
  wc -l "$BASE/manifests/train100_ego_pp240.lst" "$BASE/manifests/val_ego_pp240.lst"
  cd ~/carla-work/instant-nurec
  .venv/bin/python "$WORK/make_sky_aux_match5.py" \
    "$BASE/manifests/train100_ego_pp240.lst" "$BASE/manifests/val_ego_pp240.lst" \
    > "$WORK/logs/prep_sky_pp240.log" 2>&1; rc=$?
  tail -3 "$WORK/logs/prep_sky_pp240.log"; [ $rc -eq 0 ] || fail prep_sky_pp240 $rc
  stage_ok prep_pp240
fi
train_arm bg05skyegopp240
eval_arm bg05skyegopp240 "$BASE/ncore-ego-pp240" "carla_match5pp"

# ---- aggregate + media ----
if ! stage_done media; then
  mark "STAGE media start"
  ~/carla-work/instant-nurec/.venv/bin/python "$WORK/aggregate_media_match5.py" \
    > "$WORK/logs/aggregate_media.log" 2>&1; rc=$?
  tail -40 "$WORK/logs/aggregate_media.log"; [ $rc -eq 0 ] || fail media $rc
  stage_ok media
fi

mark "PIPELINE_DONE"
du -sh "$BASE" ${DATA_ROOT}; df -h / ${DATA_MOUNT} | tail -n +2
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
