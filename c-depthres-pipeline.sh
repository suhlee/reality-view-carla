#!/bin/bash
# (깊이센서) 메인 C안 깊이 해상도 640/960/1920 검증 v2 (2026-12-28, Lee 지시)
# 데이터: 서브1 RGB1920+깊이1920 수집본의 C 쌍 530프레임 (같은 7런/씨앗,
#   일부 런 궤적 발산이라 RGB/GT/깊이를 한 수집본으로 통일).
#   누락 3프레임은 기존 메인 수집으로 채움 (전 팔 공유).
# 팔: 깊이 640(factor3)/960(factor2)/1920(factor1), 그 외 전부 동일.
#   RGB는 1280으로 축소해 DINO/조건 색 입력 (기존 규격), GT 1280 고정,
#   Model3 에고, 후방8m/상방5m, 시맨틱 GT 없음.
# 학습: C직접 레시피 (303쌍, 2424스텝, 512 생성, 씨앗 고정).
set -u
cd ~/carla-work
exec 9>c-depthres.lock
if ! flock -n 9; then echo "already queued/running"; exit 0; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=venv-sdxl/bin/python
DATA=/mnt/data/c-depth1920-data
DS=b-depth1920-dataset
CACHE=c-depth1920-cache
STATUS=c-depthres-status.json
IDS="town15_clear_frame_000010,town15_clear_frame_000082,town15_clear_frame_000124,town15_clear_frame_000163,town15_clear_frame_000205,town15_clear_frame_000247,town10_rain_frame_000010,town10_rain_frame_000037,town10_rain_frame_000064,town10_rain_frame_000094,town10_rain_frame_000121,town10_rain_frame_000154,town10_clear_frame_000010,town12_clear_frame_000034,town12_cloudy_frame_000199"
DISP=$($PY -c "
import json
m=json.load(open('b-depth-dataset-depth/manifest.json'))['pairs']
print(','.join([p['id'] for p in m if p['split']=='disp'][30:80]))")
st() { echo "{\"stage\":\"$1\",\"time\":\"$(date '+%F %T')\",\"note\":\"$2\"}" > $STATUS; echo "=== $1 $(date '+%F %T') $2 ==="; }

# ---------- 데이터셋 (CPU) ----------
if [ ! -f "$DS/manifest.json" ]; then
  st dataset "GT/BEV/canny 빌드 (CPU)"
  CUDA_VISIBLE_DEVICES="" $PY c_depthres_dataset.py dataset \
    --src-dataset b-depth-dataset-depth --data-root $DATA --out $DS \
    || { st fail dataset; exit 1; }
fi

# ---------- prep 3팔 (CPU, DINO raw 공유) ----------
for arm in 640 960 1920; do
  case $arm in 640) F=3;; 960) F=2;; 1920) F=1;; esac
  PREP=/mnt/data/c-depth$arm-prep2
  if [ ! -f "$PREP/prep_meta.json" ]; then
    st prep$arm "factor$F CPU"
    CUDA_VISIBLE_DEVICES="" $PY c_depthres_prep.py \
      --dataset $DS --depth-root $DATA --rgb-root $DATA \
      --old-prep /mnt/data/c-direct-prep --out $PREP --factor $F \
      --shared-raw /mnt/data/c-depth1920-raw_patch_feat.f16 \
      || { st fail prep$arm; exit 1; }
  fi
done

# ---------- 조건 차이 분석 ----------
st cond_diff "640/960/1920 조건 차이"
$PY - <<'PY' > c-depthres-cond-diff.json
import json, os
import numpy as np
def load(prep):
    meta = json.load(open(os.path.join(prep, "prep_meta.json")))
    n = len(meta["pairs"])
    return {
        "meta": {k: meta[k] for k in meta if k not in ("pairs","feat_mean","feat_std")},
        "feat": np.memmap(os.path.join(prep,"bev_feat.f16"), dtype=np.float16, mode="r", shape=(n,120,120,64)),
        "extra": np.memmap(os.path.join(prep,"bev_extra.f16"), dtype=np.float16, mode="r", shape=(n,120,120,3)),
        "canny": np.memmap(os.path.join(prep,"canny.u8"), dtype=np.uint8, mode="r", shape=(n,432,768)),
        "grid_depth": np.memmap(os.path.join(prep,"grid_depth.f16"), dtype=np.float16, mode="r", shape=(n,4,972)),
    }
A = load("/mnt/data/c-depth640-prep2")
B = load("/mnt/data/c-depth960-prep2")
C = load("/mnt/data/c-depth1920-prep2")
def diff(X, Y):
    idx = list(range(0, 530, 5))
    fd = np.abs(np.asarray(X["feat"][idx],dtype=np.float32) - np.asarray(Y["feat"][idx],dtype=np.float32))
    ex = np.asarray(X["extra"][idx],dtype=np.float32)
    ey = np.asarray(Y["extra"][idx],dtype=np.float32)
    seen = (ex[...,2]>0) & (ey[...,2]>0)
    cx = np.asarray(X["canny"][idx])>0; cy = np.asarray(Y["canny"][idx])>0
    gd = np.abs(np.asarray(X["grid_depth"][idx],dtype=np.float32) - np.asarray(Y["grid_depth"][idx],dtype=np.float32))
    return {
        "feat_mean_abs_diff": round(float(fd.mean()),4),
        "feat_cell_changed_frac": round(float((fd.max(axis=-1)>0.01).mean()),4),
        "height_mean_abs_diff_m": round(float(np.abs(ex[...,0]-ey[...,0])[seen].mean()),4),
        "logrange_mean_abs_diff": round(float(np.abs(ex[...,1]-ey[...,1])[seen].mean()),4),
        "coverage_x": round(float((ex[...,2]>0).mean()),4),
        "coverage_y": round(float((ey[...,2]>0).mean()),4),
        "canny_iou": round(float((cx&cy).sum()/max((cx|cy).sum(),1)),4),
        "grid_depth_median_abs_diff_m": round(float(np.median(gd)),4),
    }
print(json.dumps({"meta640":A["meta"],"meta960":B["meta"],"meta1920":C["meta"],
                  "640_vs_960":diff(A,B), "960_vs_1920":diff(B,C),
                  "640_vs_1920":diff(A,C)}, indent=2))
PY
cat c-depthres-cond-diff.json

# ---------- GPU 대기 (학습/캐시) ----------
st wait_gpu "GPU 점유 해제 + 상대 큐 종료 대기"
while true; do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ "$USED" -lt 1500 ] && ! pgrep -f "c_reverify.py (train|eval)|c768_native.py|c_color_reverify.py (train|eval)" > /dev/null; then break; fi
  echo "wait gpu used=${USED}MiB $(date '+%T')"; sleep 10
done

if [ ! -f "$CACHE/latents.pt" ]; then
  st cache "GT latent 재인코딩"
  $PY c_depthres_dataset.py cache --dataset $DS \
    --old-cache c-depth-cache --model ~/carla-work/sdxl-base-1.0 \
    --out $CACHE || { st fail cache; exit 1; }
fi

ev() {  # out prep train_out cond seed ids
  if [ ! -f "$1/metrics.json" ]; then
    $PY c_reverify.py eval --dataset $DS --prep "$2" --cache $CACHE \
      --train-out "$3" --out "$1" --pair-ids "$6" \
      --cond-scale "$4" --guidance 3.0 --seed "$5" --res 512x288 \
      --cond-mode stretch --inject all || return 1
  fi
}
for arm in 640 960 1920; do
  PREP=/mnt/data/c-depth$arm-prep2
  if [ ! -f "c-depth$arm-train2/train_summary.json" ]; then
    st train$arm "2424스텝 씨앗고정"
    $PY c_reverify.py train --prep $PREP --cache $CACHE \
      --out c-depth$arm-train2 --steps 2424 --lr-lora 2e-4 --lr-enc 5e-4 \
      --warmup 100 --seed 0 --cond-mode stretch --inject all \
      --head-init zero || { st fail train$arm; exit 1; }
  fi
  st eval$arm "대표15 cond0/0.6 seed0/1 + 표시50"
  for cs in 0.0 0.6; do for seed in 0 1; do
    ev "c-depth$arm-eval15-cond$cs-seed$seed" $PREP "c-depth$arm-train2" $cs $seed "$IDS" || { st fail eval$arm; exit 1; }
  done; done
  ev "c-depth$arm-eval-disp50" $PREP "c-depth$arm-train2" 0.6 0 "$DISP" || { st fail disp$arm; exit 1; }
done
st cross "960학습+1920조건 / 1920학습+960조건"
for seed in 0 1; do
  ev "c-depth960x1920-eval15-cond0.6-seed$seed" /mnt/data/c-depth1920-prep2 c-depth960-train2 0.6 $seed "$IDS" || { st fail cross; exit 1; }
  ev "c-depth1920x960-eval15-cond0.6-seed$seed" /mnt/data/c-depth960-prep2 c-depth1920-train2 0.6 $seed "$IDS" || { st fail cross; exit 1; }
done

st summary "집계+미디어"
$PY - <<'PY' > c-depthres-summary.json
import json, statistics as st, sys
sys.path.insert(0, ".")
from c_reverify import agg
def A(path): return agg(json.load(open(path)))
def arm(a):
    e = {(cs,s): A(f"c-depth{a}-eval15-cond{cs}-seed{s}/metrics.json")
         for cs in (0.0,0.6) for s in (0,1)}
    s0 = st.mean(e[(0.0,s)]["ssim"] for s in (0,1))
    s6 = st.mean(e[(0.6,s)]["ssim"] for s in (0,1))
    return {"rep15_cond0": round(s0,4), "rep15_cond0.6": round(s6,4),
            "cond_gain": round(s6-s0,4),
            "edge_cond0.6": round(st.mean(e[(0.6,s)]["edge_f1"] for s in (0,1)),4),
            "disp50": A(f"c-depth{a}-eval-disp50/metrics.json"),
            "evals": {f"cond{cs}_seed{s}": e[(cs,s)] for cs in (0.0,0.6) for s in (0,1)}}
def cross(a):
    return {"rep15_cond0.6": round(st.mean(
        A(f"c-depth{a}-eval15-cond0.6-seed{s}/metrics.json")["ssim"] for s in (0,1)),4),
        "edge": round(st.mean(
        A(f"c-depth{a}-eval15-cond0.6-seed{s}/metrics.json")["edge_f1"] for s in (0,1)),4)}
print(json.dumps({
    "existing_640_reference": {"rep15_cond0.6_g3_512_seed0": 0.4950,
        "cond_gain_seed0": 0.0171, "edge_seed0": 0.2874,
        "note": "old main collection, train init unfixed, seed0 only; diagnostic only"},
    "depth640": arm(640), "depth960": arm(960), "depth1920": arm(1920),
    "cross_960train_1920cond": cross("960x1920"),
    "cross_1920train_960cond": cross("1920x960"),
}, indent=2))
PY
cat c-depthres-summary.json
$PY c_reverify.py media --out c-depthres-media \
  --cols "d640:c-depth640-eval15-cond0.6-seed0,d960:c-depth960-eval15-cond0.6-seed0,d1920:c-depth1920-eval15-cond0.6-seed0" \
  --disp c-depth1920-eval-disp50 --label "C depth1920"
ffmpeg -y -v error -framerate 10 -i c-depthres-media/frames/f%03d.png \
  -vf scale=1024:288 -c:v libx264 -pix_fmt yuv420p -r 10 \
  -movflags +faststart c-depthres-media/gt_vs_c_depth1920.mp4
ffprobe -v error -select_streams v:0 -show_entries \
  stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames \
  -of default=noprint_wrappers=1 c-depthres-media/gt_vs_c_depth1920.mp4
st done "summary/media ready"
echo "ALL DONE $(date '+%F %T')"
