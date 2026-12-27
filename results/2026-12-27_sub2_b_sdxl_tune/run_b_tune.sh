#!/usr/bin/env bash
# 서브2 B안 SDXL 전체학습 궁합 맞추기 2026-12-27. C안 실행 금지.
set -uo pipefail
cd /mnt/hdd/suhlee/sdxl-full-depth
W=b-tune-20261227; mkdir -p $W
PY=~/carla-work/venv-sdxl/bin/python
export PYTHONPATH=/mnt/hdd/suhlee/sdxl-full-depth
DISP=$(python3 -c "print(','.join(f'town10_disp_frame_{i:06d}' for i in range(30,80)))")
mark(){ echo "$(date '+%F %T %Z') $*" | tee -a $W/status.log; }
guard_wait(){
  local tries=0
  while true; do
    read -r USED TOTAL <<< "$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | tr ',' ' ')"
    # 우리 학습 피크 약 58GiB. 여유 65GiB 이상이면 시작(Lee: VRAM 여유 충분하면 사용률 무관)
    if awk -v m="$USED" -v t="$TOTAL" 'BEGIN{exit !((t-m)>=65000)}'; then
      echo "vram ok used=${USED}/${TOTAL}MiB"; return 0; fi
    tries=$((tries+1)); [ $tries -gt 360 ] && { echo "VRAM guard 6h abort"; return 2; }
    [ $((tries % 10)) -eq 1 ] && mark "VRAM_WAIT used=${USED}/${TOTAL}MiB try=$tries"
    sleep 60
  done
}
eval_one(){ # ckptdir outname extra...
  local ck=$1 out=$2; shift 2
  if [ -f $W/$out/metrics.json ]; then mark "SKIP eval $out"; return 0; fi
  guard_wait || return 2
  mark "STAGE eval $out start"
  $PY $W/sdxl_b_tune.py eval --ckpt "$ck" --out $W/$out "$@" \
    > $W/logs_$out.log 2>&1
  local rc=$?; tail -1 $W/logs_$out.log
  [ $rc -ne 0 ] && { mark "STAGE_FAIL eval $out rc=$rc"; return $rc; }
  mark "STAGE_OK eval $out"
}
train_arm(){ # name extra...
  local name=$1; shift
  if [ -f $W/done_train_$name ]; then mark "SKIP train_$name"; return 0; fi
  guard_wait || return 2
  mark "STAGE train_$name start"
  $PY $W/sdxl_b_tune.py train --out $W/out-$name "$@" \
    > $W/logs_train_$name.log 2>&1
  local rc=$?; tail -2 $W/logs_train_$name.log
  [ $rc -ne 0 ] && { mark "STAGE_FAIL train_$name rc=$rc"; return $rc; }
  touch $W/done_train_$name; mark "STAGE_OK train_$name"
}
eval_arm(){ # name cklabels...
  local name=$1; shift
  for ck in "$@"; do
    eval_one $W/out-$name/ckpt$ck eval-$name-ck$ck-cond0.3 --cond-scale 0.3 || return $?
    eval_one $W/out-$name/ckpt$ck eval-$name-ck$ck-cond0.6 --cond-scale 0.6 || return $?
  done
  # 최고 ckpt만 남기고 나머지 우리 체크포인트 삭제(용량 300GB 한도)
  python3 - "$W" "$name" "$@" <<'PY'
import json, os, shutil, sys
W, name, cks = sys.argv[1], sys.argv[2], sys.argv[3:]
rows = []
for ck in cks:
    for cs in ("0.3", "0.6"):
        p = f"{W}/eval-{name}-ck{ck}-cond{cs}/metrics.json"
        if os.path.exists(p):
            rows.append((json.load(open(p))["mean_all"]["ssim_gt"], ck, cs))
if rows:
    best = max(rows)
    open(f"{W}/best-{name}.txt", "w").write(f"{best[1]} {best[2]} {best[0]}\n")
    for ck in cks:
        if ck != best[1]:
            d = f"{W}/out-{name}/ckpt{ck}"
            if os.path.isdir(d):
                shutil.rmtree(d); print("removed non-best", d)
PY
  mark "STAGE_OK eval_arm $name best=$(cat $W/best-$name.txt 2>/dev/null)"
}

mark "PIPELINE_START pid=$$"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
# 모델 복사 완료 대기(메인에서 rsync)
for i in $(seq 1 120); do [ -f $W/models_done ] && break; sleep 10; done
[ -f $W/models_done ] || { mark "MODELS_NOT_READY"; exit 3; }
mark "MODELS_READY"
$PY -c "import sys; sys.path.insert(0,'.'); import c_cond_encoder; print('IMPORT_OK c_cond_encoder')" \
  && mark "IMPORT_FIX_OK"

# 0. 추론 궁합: 기존 최고 ck800, guidance/steps/seed 스윕 (cond0.3)
eval_one out-bfull/ckpt800 eval-infer-g3 --cond-scale 0.3 --guidance 3
eval_one out-bfull/ckpt800 eval-infer-g5 --cond-scale 0.3 --guidance 5
eval_one out-bfull/ckpt800 eval-infer-g9 --cond-scale 0.3 --guidance 9
eval_one out-bfull/ckpt800 eval-infer-steps30 --cond-scale 0.3 --steps 30
eval_one out-bfull/ckpt800 eval-infer-seed1 --cond-scale 0.3 --seed 1

# 1. 신선 학습, UNet 학습률 절반(드리프트 억제), 1600스텝
train_arm fresh-lowunet --steps 1600 --batch 4 --lr-unet 5e-6 --lr-cond 2e-5 \
  --warmup 50 --seed 0 --ckpts 400,800,1200,1600 && \
  eval_arm fresh-lowunet 400 800 1200 1600

# 2. 신선 학습, UNet 동결+윤곽 조건만 학습(고전 ControlNet 방식)
train_arm fresh-condonly --freeze-unet --steps 1600 --batch 4 --lr-cond 2e-5 \
  --warmup 50 --seed 0 --ckpts 400,800,1200,1600 && \
  eval_arm fresh-condonly 400 800 1200 1600

# 3. ck800 이어학습, 학습률 절반으로 장기 연장
train_arm cont-low --init-ckpt out-bfull/ckpt800 --steps 1200 --batch 4 \
  --lr-unet 5e-6 --lr-cond 1e-5 --warmup 50 --seed 1 --ckpts 400,800,1200 && \
  eval_arm cont-low 400 800 1200

# 4. ck800 이어학습, 조건 강도 무작위(0.1~0.7)+조건 드롭아웃 10%
train_arm cont-condrand --init-ckpt out-bfull/ckpt800 --steps 1200 --batch 4 \
  --lr-unet 5e-6 --lr-cond 1e-5 --warmup 50 --seed 2 --ckpts 400,800,1200 \
  --cond-scale-train rand:0.1:0.7 --cond-dropout 0.1 && \
  eval_arm cont-condrand 400 800 1200

# 5. ck800 이어학습, UNet 동결+윤곽 조건만
train_arm cont-freezeunet --init-ckpt out-bfull/ckpt800 --freeze-unet \
  --steps 1200 --batch 4 --lr-cond 2e-5 --warmup 50 --seed 3 \
  --ckpts 400,800,1200 && \
  eval_arm cont-freezeunet 400 800 1200

# 전체 최고 팔: 조건 스윕 0/1.0 보완 + disp50
python3 $W/summarize_b_tune.py --pick-best > $W/overall_best.txt || true
cat $W/overall_best.txt
read -r BNAME BCK BCS BSS < $W/overall_best.txt
if [ -n "${BNAME:-}" ] && [ "$BNAME" != "none" ]; then
  eval_one $W/out-$BNAME/ckpt$BCK eval-$BNAME-best-cond0 --cond-scale 0
  eval_one $W/out-$BNAME/ckpt$BCK eval-$BNAME-best-cond1.0 --cond-scale 1.0
  eval_one $W/out-$BNAME/ckpt$BCK eval-$BNAME-disp50 --cond-scale $BCS --pair-ids "$DISP"
fi
python3 $W/summarize_b_tune.py
$PY $W/make_media_b_tune.py || mark "MEDIA_FAIL"
mark "PIPELINE_DONE"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
du -sh $W /mnt/hdd/suhlee
