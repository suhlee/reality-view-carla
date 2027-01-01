#!/bin/sh
# 메인 큐 C three-axis (2027-01-02): F2 redo 완료 후 다음 항목 (B redo 취소됨)
# 설계: dedicated encoder + contrastive margin0.01/weight1.0 + hard-scene
# oversampling + extra_scale 0.5/1.0/1.5 sweep, seed0/1+disp50,
# remove/far-shuffle controls, 2424 steps, 층 주입 ON/OFF 각 팔.
# 최신 규칙: 구멍 조건 zeroing(w<0.05, 보간 제거), branch dropout 0.25,
# 본학습 전 진단(cosine>=0.99 본학습 금지 exit44), raw 생성본 평가.
# 한계: 화면 hole mask 없음(구멍 L1 측정 불가, proxy gap만), 관측 고정/
# ego 분리 불가(전체 화면 생성 구조). 상세는 c_three_axis_experiment.py 헤더.
cd "$HOME/carla-work" || exit 1
export CUDA_HOME="$HOME/carla-work/venv-da3/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SSL_CERT_FILE="$HOME/carla-work/ca-bundle-lge.pem"
export REQUESTS_CA_BUNDLE="$HOME/carla-work/ca-bundle-lge.pem"
export HF_HUB_DISABLE_XET=1
OUT=/mnt/data/c-three-axis-20270102
mkdir -p "$OUT/logs" "$OUT/media"
LOG="$OUT/queue_c_three_axis.log"
PY="venv-sdxl/bin/python -u c_three_axis_experiment.py"
exec 9>"$OUT/.lock"
if ! flock -n 9; then
  echo "C_THREE_AXIS_ALREADY_RUNNING $(date -Is) pid=$$" >> "$LOG"
  exit 0
fi
echo "C_THREE_AXIS_START $(date -Is) pid=$$ hole_nointerp=1 branch_dropout=0.25 steps=2424 layer=on,off" >> "$LOG"

run() {
  name="$1"; shift
  echo "ITEM_START $name $(date -Is)" >> "$LOG"
  "$@" > "$OUT/logs/$name.log" 2>&1
  code=$?
  echo "ITEM_EXIT $name $code $(date -Is)" >> "$LOG"
  return $code
}

# smoke: 3스텝 학습(진단 생략) + 2장 평가. 실패 시 본학습 시작 안 함.
run smoke_train $PY c-train --mode dedicated --oversample \
  --layer-inject on --hole-nointerp --steps 3 --skip-diag \
  --out "$OUT/smoke-train" || { echo "SMOKE_FAIL train $(date -Is)" >> "$LOG"; exit 42; }
run smoke_eval $PY c-eval --mode dedicated --layer-inject on \
  --hole-nointerp --train-out "$OUT/smoke-train" \
  --out "$OUT/smoke-eval" --pair-set eval15 --seed 0 --limit 2 \
  || { echo "SMOKE_FAIL eval $(date -Is)" >> "$LOG"; exit 42; }
echo "SMOKE_OK $(date -Is)" >> "$LOG"

arm() {
  layer="$1"
  run "${layer}_train" $PY c-train --mode dedicated --oversample \
    --layer-inject "$layer" --hole-nointerp --steps 2424 \
    --out "$OUT/${layer}-train" || return $?
  run "${layer}_eval15_s0" $PY c-eval --mode dedicated \
    --layer-inject "$layer" --hole-nointerp \
    --train-out "$OUT/${layer}-train" --out "$OUT/${layer}-eval15-s0" \
    --pair-set eval15 --seed 0 || return $?
  run "${layer}_eval15_s1" $PY c-eval --mode dedicated \
    --layer-inject "$layer" --hole-nointerp \
    --train-out "$OUT/${layer}-train" --out "$OUT/${layer}-eval15-s1" \
    --pair-set eval15 --seed 1 || return $?
  run "${layer}_disp50" $PY c-eval --mode dedicated \
    --layer-inject "$layer" --hole-nointerp \
    --train-out "$OUT/${layer}-train" --out "$OUT/${layer}-disp50" \
    --pair-set disp50 --seed 0 || return $?
  if [ "$layer" = "on" ]; then
    for ctrl in zero_extra shuffle_extra zero_base shuffle_base; do
      run "${layer}_${ctrl}15" $PY c-eval --mode dedicated \
        --layer-inject "$layer" --hole-nointerp --control "$ctrl" \
        --train-out "$OUT/${layer}-train" --out "$OUT/${layer}-${ctrl}15" \
        --pair-set eval15 --seed 0 || return $?
    done
    for scale in 0.5 1.5; do
      run "${layer}_fusion$scale" $PY c-eval --mode dedicated \
        --layer-inject "$layer" --hole-nointerp --extra-scale "$scale" \
        --train-out "$OUT/${layer}-train" --out "$OUT/${layer}-fusion$scale" \
        --pair-set eval15 --seed 0 || return $?
    done
  else
    echo "OFF_CONTROLS_SKIPPED structural_identity residuals_zeroed $(date -Is)" >> "$LOG"
  fi
  run "${layer}_media" $PY media-ce \
    --eval15-dir "$OUT/${layer}-eval15-s0" \
    --disp-dir "$OUT/${layer}-disp50" \
    --outdir "$OUT/media" --name "c_three_axis_$layer" \
    --label "c_three_axis_$layer" || return $?
  echo "ARM_DONE c_three_axis_$layer $(date -Is)" >> "$LOG"
}

arm on || { code=$?; echo "C_THREE_AXIS_FAIL on code=$code $(date -Is)" >> "$LOG"; exit $code; }
arm off || { code=$?; echo "C_THREE_AXIS_FAIL off code=$code $(date -Is)" >> "$LOG"; exit $code; }
run summarize $PY summarize --outdir "$OUT"
echo "C_THREE_AXIS_DONE $(date -Is)" >> "$LOG"

