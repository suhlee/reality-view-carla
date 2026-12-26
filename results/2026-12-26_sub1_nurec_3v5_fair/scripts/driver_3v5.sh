#!/usr/bin/env bash
# 서브1 NuRec 3대 vs 5대 공정 쌍비교 (2026-12-26)
# 기준(3대): phase1 깊이만 800step + phase2 bg0.5 400step, 정점 200step,
#   추론 가우시안 크기 상한 0.04m, SSIM 0.4879 (기존 실측 재사용)
# 5대 팔: 같은 원본 클립 100+4에서 후방 좌·우 70° 추가 변환(pp_y=240),
#   같은 1단계 800 + 2단계 bg0.5 400, 같은 상한·같은 정점 선택 규칙.
# 단일 변수 = 카메라 수(학습 입력+감독+추론 입력). 깊이센서는 감독용만,
# 시맨틱 GT 입력 없음, 자차 마스크 전부 0, nvdiffrast 연구 격리.
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
WORK=/mnt/data/suhlee/nurec-3v5-fair-20261226
source $BASE/scripts/env.sh
mkdir -p $WORK/{scripts,manifests,ncore-5cam,runs,eval,media} $BASE/logs
PY=$HOME/carla-work/instant-nurec/.venv/bin/python
echo "=== 3V5 START ==="; date; hostname
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
df -h / /mnt/data | tail -2

# --- 변환기: 기존 3대 변환기와 동일 코드, 후방 pp_y 140->240만 패치 ---
if [ ! -f $WORK/scripts/carla_to_ncore_5cam_pp240.py ]; then
  python3 - <<'PY'
import os
base=os.path.expanduser("~/carla-work/nurec-stage2-3cam")
s=open(f"{base}/scripts/carla_to_ncore.py").read()
assert s.count("(252.0, 140.0)")==2, s.count("(252.0, 140.0)")
s=s.replace("(252.0, 140.0)","(252.0, 240.0)")
open("/mnt/data/suhlee/nurec-3v5-fair-20261226/scripts/carla_to_ncore_5cam_pp240.py","w").write(s)
print("CONVERTER_PP240_OK")
PY
fi

# --- 5대 변환: train01-20+val01-04 로컬 원본, train21-100 HDD 원본 ---
CAMS5="camera_front_wide_120fov,camera_cross_left_120fov,camera_cross_right_120fov,camera_rear_left_70fov,camera_rear_right_70fov"
for i in $(seq 1 100); do
  printf -v clip "train%02d" $i
  seqid="carla_sub1_${clip}_5cam"
  [ -f "$WORK/ncore-5cam/${seqid}.json" ] && continue
  if [ $i -le 20 ]; then src=$BASE/data-raw/$clip/clip00
  else src=/mnt/data/suhlee/nurec-expand-3cam/data-raw/$clip/clip00; fi
  $PY $WORK/scripts/carla_to_ncore_5cam_pp240.py --clip $src \
    --out $WORK/ncore-5cam --sequence-id $seqid --cameras $CAMS5 \
    > $WORK/logs_convert_${clip}.txt 2>&1 || { echo "CONVERT_FAIL $clip"; tail -5 $WORK/logs_convert_${clip}.txt; exit 1; }
  echo "converted $clip"
done
for i in 1 2 3 4; do
  clip="val0$i"; seqid="carla_sub1_${clip}_5cam"
  [ -f "$WORK/ncore-5cam/${seqid}.json" ] && continue
  $PY $WORK/scripts/carla_to_ncore_5cam_pp240.py --clip $BASE/data-raw/$clip/clip00 \
    --out $WORK/ncore-5cam --sequence-id $seqid --cameras $CAMS5 \
    > $WORK/logs_convert_${clip}.txt 2>&1 || { echo "CONVERT_FAIL $clip"; tail -5 $WORK/logs_convert_${clip}.txt; exit 1; }
  echo "converted $clip"
done
rm -f $WORK/logs_convert_*.txt
: > $WORK/manifests/train100_5cam.lst
for i in $(seq 1 100); do printf -v c "train%02d" $i; echo "$WORK/ncore-5cam/carla_sub1_${c}_5cam.json" >> $WORK/manifests/train100_5cam.lst; done
: > $WORK/manifests/val_5cam.lst
for i in 1 2 3 4; do echo "$WORK/ncore-5cam/carla_sub1_val0${i}_5cam.json" >> $WORK/manifests/val_5cam.lst; done
wc -l $WORK/manifests/*.lst; du -sh $WORK/ncore-5cam
echo CONVERT_5CAM_OK; date

# --- 설정 생성: 3대 설정에서 카메라 목록·manifest·run_name·out_dir·init만 ---
python3 - <<'PY'
import os
base=os.path.expanduser("~/carla-work/nurec-stage2-3cam")
work="/mnt/data/suhlee/nurec-3v5-fair-20261226"
rear="      - camera_cross_right_120fov\n      - camera_rear_left_70fov\n      - camera_rear_right_70fov\n"
def make(src,dst,repls):
    s=open(src).read()
    for a,b in repls:
        assert a in s, (dst,a[:80])
        s=s.replace(a,b)
    assert s.count("camera_rear_left_70fov")==2, s.count("camera_rear_left_70fov")
    open(dst,"w").write(s); print("CONFIG_OK",dst)
common=[("out_dir: /home/suhlee/carla-work/nurec-stage2-3cam/runs",f"out_dir: {work}/runs"),
 ("manifests-expand/train100.lst","manifests/train100_5cam.lst"),
 ("manifests-expand/val.lst","manifests/val_5cam.lst"),
 ("/home/suhlee/carla-work/nurec-stage2-3cam/manifests/",f"{work}/manifests/"),
 ("      - camera_cross_right_120fov\n",rear)]
make(f"{base}/scripts/carla_3cam504_context_expand100_samesteps.yaml",
     f"{work}/scripts/carla_5cam504_context_expand100_fair3v5.yaml",
     common+[("run_name: carla-3cam504-context-expand100-samesteps800",
              "run_name: carla-5cam504-context-expand100-fair3v5"),
             ("reference_profile: carla-3cam504-depthonly-pilot-v1",
              "reference_profile: carla-5cam504-depthonly-fair3v5-v1")])
make(f"{base}/scripts/carla_3cam504_render_expand100_bg05.yaml",
     f"{work}/scripts/carla_5cam504_render_expand100_bg05_fair3v5.yaml",
     common+[("run_name: carla-3cam504-render-expand100-bg05",
              "run_name: carla-5cam504-render-expand100-bg05-fair3v5"),
             ("reference_profile: carla-3cam504-render-stage2-v1",
              "reference_profile: carla-5cam504-render-stage2-fair3v5-v1"),
             ("/home/suhlee/carla-work/nurec-stage2-3cam/runs/phase1-expand100-20261225/checkpoints/last.ckpt",
              f"{work}/runs/phase1-5cam-fair-20261226/checkpoints/last.ckpt")])
PY
grep -n "background:\|max_epochs:\|run_name:" $WORK/scripts/*.yaml

# --- 학습 1단계(깊이만 800) -> 2단계(bg0.5 렌더 400) ---
if [ ! -f $WORK/runs/phase1-5cam-fair-20261226/checkpoints/last.ckpt ]; then
  echo "=== TRAIN phase1 5cam ==="; date
  bash $BASE/scripts/run_train.sh $WORK/scripts/carla_5cam504_context_expand100_fair3v5.yaml \
    phase1-5cam-fair-20261226 $BASE/logs/train_3v5_phase1.log \
    > $WORK/train_phase1_stdout.log 2>&1
  echo "TRAIN_PHASE1_DONE rc=$?"; date; tail -3 $WORK/train_phase1_stdout.log
else echo "skip phase1"; fi
[ -f $WORK/runs/phase1-5cam-fair-20261226/checkpoints/last.ckpt ] || { echo PHASE1_MISSING; exit 1; }

if [ ! -f $WORK/runs/phase2-5cam-bg05-fair-20261226/checkpoints/last.ckpt ]; then
  echo "=== TRAIN phase2 5cam bg05 ==="; date
  bash $BASE/scripts/run_train.sh $WORK/scripts/carla_5cam504_render_expand100_bg05_fair3v5.yaml \
    phase2-5cam-bg05-fair-20261226 $BASE/logs/train_3v5_phase2.log \
    > $WORK/train_phase2_stdout.log 2>&1
  echo "TRAIN_PHASE2_DONE rc=$?"; date; tail -3 $WORK/train_phase2_stdout.log
else echo "skip phase2"; fi
[ -f $WORK/runs/phase2-5cam-bg05-fair-20261226/checkpoints/last.ckpt ] || { echo PHASE2_MISSING; exit 1; }
du -sh $WORK/runs/*; df -h / /mnt/data | tail -2

# --- 수출 100/200/300/400 ---
cd ~/carla-work/instant-nurec
for step in 100 200 300 400; do
  ep=$((step/100-1)); printf -v ep2 "%02d" $ep
  ck="$WORK/runs/phase2-5cam-bg05-fair-20261226/checkpoints/epoch=epoch=${ep2}-step=step=${step}.ckpt"
  [ "$step" = 400 ] && ck="$WORK/runs/phase2-5cam-bg05-fair-20261226/checkpoints/last.ckpt"
  out="$WORK/eval/five_bg05_${step}.pth"
  [ -f "$out" ] || $PY $BASE/scripts/export_ckpt.py --ckpt "$ck" \
    --base $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth --out "$out"
done
echo EXPORT_5CAM_OK; date

# --- 평가 공통 함수 ---
CAMS3="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov"
CAMS5ARGS="$CAMS3 --camera-id camera_rear_left_70fov --camera-id camera_rear_right_70fov"
run_eval () { # tag pth scale_max shift ncams(3|5)
  local tag=$1 pth=$2; export SIZECAP_SCALE_MAX=$3 SIZECAP_SHIFT=$4
  export INSTANT_NUREC_FULL_PT=$pth
  local cams ncore
  if [ "$5" = 5 ]; then cams=$CAMS5ARGS; else cams=$CAMS3; fi
  for v in val01 val02 val03 val04; do
    if [ "$5" = 5 ]; then ncore=$WORK/ncore-5cam/carla_sub1_${v}_5cam.json
    else ncore=$BASE/ncore-3cam/carla_sub1_${v}_3cam.json; fi
    if [ ! -f "$WORK/eval/render_${v}/${tag}_${v}_metrics.json" ]; then
      echo "=== $v $tag scale_max=$3 infer${5}cam ==="; date
      $PY $BASE/scripts/run_inference_sizecap.py --model pa-multiview \
        --ncore-path $ncore --output-dir $WORK/eval/out_${tag}_${v} \
        --merge --n-gaussians 8000000 $cams || { echo "INFER_FAIL $v $tag"; continue; }
      $PY $BASE/scripts/eval_render.py --ply "$WORK/eval/out_${tag}_${v}/*/*/*/*.ply" \
        --clip $BASE/data-raw/${v}/clip00 --out $WORK/eval/render_${v} \
        --tag ${tag}_${v} || echo "RENDER_FAIL $v $tag"
      $PY $BASE/scripts/ply_stats.py --ply "$WORK/eval/out_${tag}_${v}/*/*/*/*.ply" \
        --tag ${tag}_${v} > $WORK/eval/render_${v}/${tag}_${v}_ply.json
      rm -rf "$WORK/eval/out_${tag}_${v}"
    else echo "skip $v $tag"; fi
  done
}
for step in 100 200 300 400; do
  run_eval five_${step}_cap004 $WORK/eval/five_bg05_${step}.pth 0.006 -0.88509 5
done

cat > $WORK/scripts/aggregate_3v5.py <<'PY'
import json,os,math
import numpy as np
from PIL import Image
BASE=os.path.expanduser("~/carla-work/nurec-stage2-3cam")
WORK="/mnt/data/suhlee/nurec-3v5-fair-20261226"
vals=["val01","val02","val03","val04"]
def psnr_of(render_path,gt_path):
    a=np.asarray(Image.open(render_path).convert("RGB"),dtype=np.float64)/255.0
    b=np.asarray(Image.open(gt_path).convert("RGB"),dtype=np.float64)/255.0
    mse=float(np.mean((a-b)**2))
    return -10*math.log10(mse) if mse>0 else 99.0
def load(tag,root):
    per={}
    for v in vals:
        d=json.load(open(f"{root}/render_{v}/{tag}_{v}_metrics.json"))
        ply=json.load(open(f"{root}/render_{v}/{tag}_{v}_ply.json"))
        ps=[psnr_of(f"{root}/render_{v}/{tag}_{v}_frame{i:02d}.png",
                    f"{BASE}/data-raw/{v}/clip00/frame{i:02d}/gt.png") for i in range(18)]
        per[v]={**d["mean"],"psnr":float(np.mean(ps)),"n_gaussians":d["n_gaussians"],"ply":ply}
    mean={k:sum(per[v][k] for v in vals)/4 for k in
          ["ssim","ssim_ego_box_filled_gt","edge","coverage","alpha_mean","psnr"]}
    mean["opacity_median"]=sum(per[v]["ply"]["opacity"]["median"] for v in vals)/4
    mean["scale_median"]=sum(per[v]["ply"]["scale"]["median"] for v in vals)/4
    mean["n_gaussians"]=sum(per[v]["n_gaussians"] for v in vals)/4
    return {"mean":mean,"per_clip":per}
res={}
res["three_bg05_200_cap004"]=load("bg05_infercap004",f"{BASE}/eval")
res["zeroshot3"]=load("zeroshot",f"{BASE}/eval")
for step in [100,200,300,400]:
    res[f"five_{step}_cap004"]=load(f"five_{step}_cap004",f"{WORK}/eval")
for tag in ["five_peak_cap005","five_peak_cap006","five_peak_cap007","five_peak_uncap",
            "five_peak_cap004_infer3","three_bg05_200_cap004_infer5",
            "zeroshot5_pp240_uncap","zeroshot5_pp240_cap004"]:
    try: res[tag]=load(tag,f"{WORK}/eval")
    except FileNotFoundError: print(tag,"MISSING")
for k,v in res.items():
    v["mean"]["edge_retention_vs_zeroshot3"]=v["mean"]["edge"]/res["zeroshot3"]["mean"]["edge"]
    print(k,{x:round(y,4) for x,y in v["mean"].items()})
json.dump(res,open(f"{WORK}/eval/aggregate_3v5.json","w"),indent=1)
peak=max([100,200,300,400],key=lambda s:res[f"five_{s}_cap004"]["mean"]["ssim"])
open(f"{WORK}/eval/five_peak_step.txt","w").write(str(peak))
print("PEAK_STEP_CAP004",peak,res[f"five_{peak}_cap004"]["mean"]["ssim"])
print("AGGREGATE_3V5_OK")
PY
$PY $WORK/scripts/aggregate_3v5.py
PEAK=$(cat $WORK/eval/five_peak_step.txt)
echo "=== CAP SWEEP + CROSS peak=$PEAK ==="; date
run_eval five_peak_cap005 $WORK/eval/five_bg05_${PEAK}.pth 0.0075 -1.1077 5
run_eval five_peak_cap006 $WORK/eval/five_bg05_${PEAK}.pth 0.009 -1.2901 5
run_eval five_peak_cap007 $WORK/eval/five_bg05_${PEAK}.pth 0.0105 -1.4443 5
run_eval five_peak_uncap  $WORK/eval/five_bg05_${PEAK}.pth 0.045 -2.9 5
# 교차 팔: 학습 카메라 수 vs 추론 카메라 수 분리
run_eval five_peak_cap004_infer3 $WORK/eval/five_bg05_${PEAK}.pth 0.006 -0.88509 3
run_eval three_bg05_200_cap004_infer5 /mnt/data/suhlee/nurec-archive-eval-pth-20261226/expand_bg05_200.pth 0.006 -0.88509 5
run_eval zeroshot5_pp240_uncap $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth 0.045 -2.9 5
run_eval zeroshot5_pp240_cap004 $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth 0.006 -0.88509 5
$PY $WORK/scripts/aggregate_3v5.py
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
df -h / /mnt/data | tail -2; du -sh $WORK
echo DRIVER_3V5_ALL_DONE; date
