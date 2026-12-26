#!/usr/bin/env bash
# 서브2 NuRec train200/stage2 800 (2026-12-26 Lee 순서 3)
# 기존 train100/400 대비 데이터 2배+학습 2배, bg0.5+하늘, cap0.06 기본 평가.
set -uo pipefail
WORK=~/carla-work/nurec-expand200
BASE=/mnt/hdd/suhlee/nurec-expand200
DATA=/mnt/hdd/suhlee/nurec-expand200-data
EXP=/mnt/hdd/suhlee/nurec-expand5
MATCH=/mnt/hdd/suhlee/nurec-match5
PILOT=/mnt/hdd/suhlee/nurec-20261225/finetune-pilot
mkdir -p "$WORK/logs" "$BASE"/{configs,manifests,runs,eval/render,media,ncore}
STATUS="$WORK/status.log"
mark(){ echo "$(date '+%F %T %Z') $*" | tee -a "$STATUS"; }
guard(){ # VRAM 여유 기준 (Lee 완화): 시작 시점 m/t<=0.5
  local tries=0
  while true; do
    read -r USED TOTAL <<< "$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | tr ',' ' ')"
    echo "vram pre-check ${USED}/${TOTAL}MiB"
    if awk -v m="$USED" -v t="$TOTAL" 'BEGIN{exit !(m/t<=0.5)}'; then return 0; fi
    tries=$((tries+1)); [ $tries -gt 120 ] && { echo "VRAM guard 60min abort"; return 2; }
    echo "vram busy wait 30s ($tries)"; sleep 30
  done
}
stage_done(){ [ -f "$WORK/done_$1" ]; }
stage_ok(){ touch "$WORK/done_$1"; mark "STAGE_OK $1"; }
fail(){ mark "STAGE_FAIL $1 rc=$2"; exit "$2"; }
mark "PIPELINE_START pid=$$"
du -sh /mnt/hdd/suhlee ~/carla-work 2>/dev/null
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv

# ---- collect train101-200 ----
if ! stage_done collect; then
  mark "STAGE collect start"
  guard || fail collect_guard 2
  if ss -ltn | grep -q ':2000 '; then fail port2000 5; fi
  cd ~/carla-1.0/Carla-1.0-Linux-Shipping
  DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low \
    -carla-rpc-port=2000 -nosound \
    '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' \
    > "$WORK/logs/carla-server.log" 2>&1 &
  CARLA_PID=$!
  cleanup(){ kill "$CARLA_PID" 2>/dev/null || true
    pkill -f "CarlaUnreal.*carla-rpc-port=2000" 2>/dev/null || true; sleep 5
    pkill -9 -f "CarlaUnreal.*carla-rpc-port=2000" 2>/dev/null || true; }
  trap cleanup EXIT
  for i in $(seq 1 36); do ss -ltn | grep -q ':2000 ' && break; sleep 5; done
  ss -ltn | grep ':2000 ' || fail carla_port 4
  sleep 10
  ~/carla-work/venv10/bin/python "$WORK/collect_expand200.py" \
    --out "$DATA" --port 2000 > "$WORK/logs/collect.log" 2>&1; rc=$?
  tail -5 "$WORK/logs/collect.log"
  if [ $rc -ne 0 ]; then
    FAILED=$(python3 -c "
import json,os
p='$DATA/manifest.json'
m=json.load(open(p)) if os.path.exists(p) else {}
print(','.join(sorted(k for k,v in m.items() if v.get('status')!='ok')))")
    if [ -n "$FAILED" ]; then
      mark "collect retry failed: $FAILED"
      ~/carla-work/venv10/bin/python "$WORK/collect_expand200.py" \
        --out "$DATA" --port 2000 --only "$FAILED" > "$WORK/logs/collect_retry.log" 2>&1; rc=$?
      tail -5 "$WORK/logs/collect_retry.log"
    fi
  fi
  cleanup; trap - EXIT; sleep 8
  pgrep -af "CarlaUnreal.*carla-rpc-port=2000" && echo CARLA_STILL_RUNNING || echo CARLA_STOPPED
  python3 - <<'PY' || fail collect_manifest 6
import json, statistics
m = json.load(open("/mnt/hdd/suhlee/nurec-expand200-data/manifest.json"))
ok = [k for k, v in m.items() if v.get("status") == "ok"]
bad = [(k, v.get("error")) for k, v in m.items() if v.get("status") != "ok"]
print(f"collect ok={len(ok)}/100 failed={bad}")
print("dist median", statistics.median(v["distance_m"] for v in m.values() if v.get("status") == "ok"))
assert len(ok) >= 95
PY
  stage_ok collect
fi

# ---- convert + sky aux ----
if ! stage_done convert; then
  mark "STAGE convert start"
  cd ~/carla-work/instant-nurec
  for i in $(seq 101 200); do
    name=$(printf 'train%d' $i)
    [ -f "$BASE/ncore/carla_expand200_${name}.json" ] && continue
    .venv/bin/python ~/carla-work/nurec-match5/carla_to_ncore.py \
      --clip "$DATA/${name}/clip00" --out "$BASE/ncore" \
      --sequence-id "carla_expand200_${name}" \
      >> "$WORK/logs/convert.log" 2>&1 || fail "convert_${name}" $?
    echo "converted ${name} $(date '+%T')"
  done
  cat "$EXP/manifests/train100.lst" > "$BASE/manifests/train200.lst"
  for i in $(seq 101 200); do
    printf "%s/ncore/carla_expand200_train%d.json\n" "$BASE" $i >> "$BASE/manifests/train200.lst"
  done
  cp "$EXP/manifests/val.lst" "$BASE/manifests/val.lst"
  wc -l "$BASE/manifests/train200.lst"
  .venv/bin/python ~/carla-work/nurec-match5/make_sky_aux_match5.py \
    "$BASE/manifests/train200.lst" "$BASE/manifests/val.lst" \
    > "$WORK/logs/sky_aux.log" 2>&1 || fail sky_aux $?
  tail -3 "$WORK/logs/sky_aux.log"
  stage_ok convert
fi

# ---- config ----
if ! stage_done config; then
  python3 - <<'PY' || fail config 7
src = open("/mnt/hdd/suhlee/nurec-match5/configs/carla_5cam504_render_stage2_match5_bg05sky.yaml").read()
s = src.replace("out_dir: /mnt/hdd/suhlee/nurec-match5/runs",
                "out_dir: /mnt/hdd/suhlee/nurec-expand200/runs")
s = s.replace("carla-5cam504-render-stage2-match5-bg05sky-v1",
              "carla-5cam504-render-stage2-expand200-bg05sky-v1")
s = s.replace("run_name: carla-5cam504-render-stage2-match5-bg05sky",
              "run_name: carla-5cam504-render-stage2-expand200-bg05sky")
s = s.replace("/mnt/hdd/suhlee/nurec-expand5/manifests/train100.lst",
              "/mnt/hdd/suhlee/nurec-expand200/manifests/train200.lst")
s = s.replace("/mnt/hdd/suhlee/nurec-expand5/manifests/val.lst",
              "/mnt/hdd/suhlee/nurec-expand200/manifests/val.lst")
# max_epochs 4 x 200 clips = 800 steps (기존 4x100=400의 2배)
open("/mnt/hdd/suhlee/nurec-expand200/configs/expand200.yaml", "w").write(s)
print("config written")
PY
  diff "$MATCH/configs/carla_5cam504_render_stage2_match5_bg05sky.yaml" \
       "$BASE/configs/expand200.yaml" || true
  stage_ok config
fi

# ---- train stage2 800 ----
if ! stage_done train; then
  mark "STAGE train start"
  guard || fail train_guard 2
  export CUDA_HOME=$PILOT/cuda-12.8 PATH=$PILOT/cuda-12.8/bin:$PATH
  export PYTHONUNBUFFERED=1 INSTANT_NUREC_RUN_ID="expand200-bg05sky-20261226"
  cd ~/carla-work/instant-nurec
  .venv/bin/instant-nurec-train --config "$BASE/configs/expand200.yaml" \
    > "$WORK/logs/train.log" 2>&1; rc=$?
  tail -5 "$WORK/logs/train.log"
  [ $rc -eq 0 ] || fail train $rc
  ls "$BASE/runs/expand200-bg05sky-20261226/checkpoints/"
  stage_ok train
fi

# ---- eval cap006 primary + cap008, ckpt 200/400/600/800 ----
if ! stage_done eval; then
  mark "STAGE eval start"
  guard || fail eval_guard 2
  cd ~/carla-work/instant-nurec
  BASE_PTH=$HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth
  CAMS="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov --camera-id camera_rear_left_70fov --camera-id camera_rear_right_70fov"
  for s in 200 400 600 800; do
    if [ ! -f "$BASE/eval/expand200_${s}.pth" ]; then
      ck=$(ls "$BASE/runs/expand200-bg05sky-20261226/checkpoints/"*step=step=${s}.ckpt 2>/dev/null | head -1)
      [ -n "$ck" ] || ck="$BASE/runs/expand200-bg05sky-20261226/checkpoints/last.ckpt"
      .venv/bin/python "$PILOT/eval/export_ckpt.py" --ckpt "$ck" --base "$BASE_PTH" \
        --out "$BASE/eval/expand200_${s}.pth" >> "$WORK/logs/export.log" 2>&1 || fail "export_${s}" $?
    fi
    for spec in "cap006 0.009 -1.29055" "cap008 0.012 -1.57824"; do
      set -- $spec; tag=$1; smax=$2; shiftv=$3
      for v in val01 val02 val03 val04; do
        out_tag="expand200_${tag}_${s}_${v}"
        [ -f "$BASE/eval/render/${v}/${out_tag}_metrics.json" ] && continue
        export INSTANT_NUREC_FULL_PT="$BASE/eval/expand200_${s}.pth"
        export SIZECAP_SCALE_MAX=$smax SIZECAP_SHIFT=$shiftv
        .venv/bin/python ~/carla-work/nurec-match5/run_inference_sizecap.py \
          --model pa-multiview --ncore-path "$PILOT/ncore-pilot/carla_pilot_${v}.json" \
          --output-dir "$BASE/eval/out_${out_tag}" --merge --n-gaussians 8000000 $CAMS \
          >> "$WORK/logs/eval.log" 2>&1 || fail "infer_${out_tag}" $?
        .venv/bin/python "$PILOT/eval/eval_render.py" \
          --ply "$BASE/eval/out_${out_tag}/*/*/*/*.ply" \
          --clip "/mnt/hdd/suhlee/nurec-pilot-data/${v}/clip00" \
          --out "$BASE/eval/render/${v}" --tag "$out_tag" \
          >> "$WORK/logs/eval.log" 2>&1 || fail "render_${out_tag}" $?
        grep "EVAL_OK ${out_tag}" "$WORK/logs/eval.log" | tail -1
        rm -rf "$BASE/eval/out_${out_tag}"
      done
    done
  done
  stage_ok eval
fi
mark "PIPELINE_DONE"
du -sh /mnt/hdd/suhlee ~/carla-work 2>/dev/null
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
