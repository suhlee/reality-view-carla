#!/bin/sh
# 메인 큐 2026-12-31: C/E/F/F2 대조 -> F2/B 재실험 -> C/E 세 축
# 순서/설계: /mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md
cd "$HOME/carla-work" || exit 1
export CUDA_HOME="$HOME/carla-work/venv-da3/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SSL_CERT_FILE="$HOME/carla-work/ca-bundle-lge.pem"
export REQUESTS_CA_BUNDLE="$HOME/carla-work/ca-bundle-lge.pem"
export HF_HUB_DISABLE_XET=1
OUT=/mnt/data/ceff-20261231
mkdir -p "$OUT/logs" "$OUT/media"
LOG="$OUT/queue_ceff.log"
PY="venv-sdxl/bin/python -u ceff_contrastive_experiment.py"
echo "QUEUE_START $(date -Is) pid=$$" >> "$LOG"

run() {
  name="$1"; shift
  echo "ITEM_START $name $(date -Is)" >> "$LOG"
  "$@" > "$OUT/logs/$name.log" 2>&1
  code=$?
  echo "ITEM_EXIT $name $code $(date -Is)" >> "$LOG"
  return $code
}

# C/E 공통 평가: 대표15 seed0/1, 표시50, extra 제거/셔플 seed0, 미디어
c_arm() {
  item="$1"; mode="$2"; extra_train="$3"
  run "${item}_train" $PY c-train --mode "$mode" \
    --out "$OUT/$item-train" --steps 2424 $extra_train
  run "${item}_eval15_s0" $PY c-eval --mode "$mode" \
    --train-out "$OUT/$item-train" --out "$OUT/$item-eval15-s0" \
    --pair-set eval15 --seed 0
  run "${item}_eval15_s1" $PY c-eval --mode "$mode" \
    --train-out "$OUT/$item-train" --out "$OUT/$item-eval15-s1" \
    --pair-set eval15 --seed 1
  run "${item}_disp50" $PY c-eval --mode "$mode" \
    --train-out "$OUT/$item-train" --out "$OUT/$item-disp50" \
    --pair-set disp50 --seed 0
  run "${item}_zero15" $PY c-eval --mode "$mode" \
    --train-out "$OUT/$item-train" --out "$OUT/$item-zero15" \
    --pair-set eval15 --seed 0 --extra-mode zero
  run "${item}_shuffle15" $PY c-eval --mode "$mode" \
    --train-out "$OUT/$item-train" --out "$OUT/$item-shuffle15" \
    --pair-set eval15 --seed 0 --extra-mode shuffle
  run "${item}_media" $PY media-ce \
    --eval15-dir "$OUT/$item-eval15-s0" --disp-dir "$OUT/$item-disp50" \
    --outdir "$OUT/media" --name "$item" --label "$item"
  echo "ARM_DONE $item $(date -Is)" >> "$LOG"
}

e_arm() {
  item="$1"; mode="$2"; train_args="$3"; seeds="$4"
  run "${item}_train" $PY e-train --mode "$mode" --arm-name "$item" \
    --out "$OUT/$item-train" --steps 2424 $train_args
  run "${item}_eval15_s0" $PY e-eval --mode "$mode" \
    --train-out "$OUT/$item-train" --out "$OUT/$item-eval15-s0" \
    --pair-set eval15 --seed 0
  if [ "$seeds" = "2" ]; then
    run "${item}_eval15_s1" $PY e-eval --mode "$mode" \
      --train-out "$OUT/$item-train" --out "$OUT/$item-eval15-s1" \
      --pair-set eval15 --seed 1
  fi
  run "${item}_disp50" $PY e-eval --mode "$mode" \
    --train-out "$OUT/$item-train" --out "$OUT/$item-disp50" \
    --pair-set disp50 --seed 0
  run "${item}_zero15" $PY e-eval --mode "$mode" \
    --train-out "$OUT/$item-train" --out "$OUT/$item-zero15" \
    --pair-set eval15 --seed 0 --extra-mode zero
  run "${item}_shuffle15" $PY e-eval --mode "$mode" \
    --train-out "$OUT/$item-train" --out "$OUT/$item-shuffle15" \
    --pair-set eval15 --seed 0 --extra-mode shuffle
  run "${item}_media" $PY media-ce \
    --eval15-dir "$OUT/$item-eval15-s0/cn0.6-enc0.3" \
    --disp-dir "$OUT/$item-disp50/cn0.6-enc0.3" \
    --outdir "$OUT/media" --name "$item" --label "$item"
  echo "ARM_DONE $item $(date -Is)" >> "$LOG"
}

# 1 C 채널 대조, 2 C 전용 대조
c_arm 01_c_channel channel ""
c_arm 02_c_dedicated dedicated ""
# 3 E 채널 대조, 4 E 전용 대조
e_arm 03_e_channel channel "--contrastive" 2
e_arm 04_e_dedicated dedicated "--contrastive" 2
# 5 F 어댑터 대조, 6 F2 어댑터 대조
run 05_f_adapter_contrastive $PY f-arm --arm f_adapter_contrastive \
  --contrastive --steps 1500 --outdir "$OUT/05_f"
echo "ARM_DONE 05_f_adapter_contrastive $(date -Is)" >> "$LOG"
run 06_f2_adapter_contrastive $PY f-arm --arm f2_adapter_contrastive \
  --contrastive --steps 1500 --outdir "$OUT/06_f2"
echo "ARM_DONE 06_f2_adapter_contrastive $(date -Is)" >> "$LOG"
# 7 F2 재실험 사다리
run 07a_f2r_dedicated $PY f-arm --arm f2r7a_dedicated \
  --steps 1500 --outdir "$OUT/07_f2r"
echo "ARM_DONE 07a_f2r_dedicated $(date -Is)" >> "$LOG"
run 07b_f2r_lane $PY f-arm --arm f2r7b_lane \
  --lane --steps 1500 --outdir "$OUT/07_f2r"
echo "ARM_DONE 07b_f2r_lane $(date -Is)" >> "$LOG"
run 07c_f2r_contrastive $PY f-arm --arm f2r7c_contrastive \
  --lane --contrastive --steps 1500 --outdir "$OUT/07_f2r"
echo "ARM_DONE 07c_f2r_contrastive $(date -Is)" >> "$LOG"
run 07d_f2r_oversample $PY f-arm --arm f2r7d_oversample \
  --lane --contrastive --oversample --steps 1500 --outdir "$OUT/07_f2r"
echo "ARM_DONE 07d_f2r_oversample $(date -Is)" >> "$LOG"
# 8 B 재실험 사다리 (8a~8c seed0, 8d seed0/1)
e_arm 08a_b_dedicated extra_only "" 1
e_arm 08b_b_contrastive extra_only "--contrastive" 1
e_arm 08c_b_lane extra_only "--contrastive --lane" 1
e_arm 08d_b_oversample extra_only "--contrastive --lane --oversample" 2
# 9 C 세 축: 전용+대조+과표집 학습, 융합 강도 스윕 평가
c_arm 09_c_three_axis dedicated "--oversample"
for scale in 0.5 1.5; do
  run "09_c_three_axis_fusion$scale" $PY c-eval --mode dedicated \
    --train-out "$OUT/09_c_three_axis-train" \
    --out "$OUT/09_c_three_axis-fusion$scale" \
    --pair-set eval15 --seed 0 --extra-scale "$scale"
done
echo "ARM_DONE 09_c_three_axis_fusion_sweep $(date -Is)" >> "$LOG"
# 10 E 세 축
e_arm 10_e_three_axis dedicated "--contrastive --oversample" 2
for scale in 0.5 1.5; do
  run "10_e_three_axis_fusion$scale" $PY e-eval --mode dedicated \
    --train-out "$OUT/10_e_three_axis-train" \
    --out "$OUT/10_e_three_axis-fusion$scale" \
    --pair-set eval15 --seed 0 --extra-scale "$scale"
done
echo "ARM_DONE 10_e_three_axis_fusion_sweep $(date -Is)" >> "$LOG"
echo "QUEUE_DONE $(date -Is)" >> "$LOG"
