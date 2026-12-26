#!/usr/bin/env bash
# 서브1 NuRec bg3.0+하늘 (2026-12-26)
# 기준 bg0.5 200step+추론상한0.04 SSIM 0.4879와 쌍비교.
# 하늘 팔 단조 증가(bg0.5 0.4622 -> bg1.0 0.4793 -> bg2.0 0.4845 무상한)의 상위 가중치 끝 확인.
# 디스크 여유 18G라 평가 PLY(out_*)는 지표·렌더 추출 후 삭제(재생성 가능).
set -uo pipefail
BASE=$HOME/carla-work/nurec-stage2-3cam
source $BASE/scripts/env.sh
mkdir -p $BASE/logs $BASE/eval
arm=bg30sky
# 디스크 확보: 재생성 가능한 옛 bg 수출 pth를 HDD 아카이브로 이동(삭제 아님)
mkdir -p /mnt/data/suhlee/nurec-archive-eval-pth-20261226
find $BASE/eval -maxdepth 1 -name 'expand_bg*.pth' ! -name 'expand_bg30sky*' -exec mv {} /mnt/data/suhlee/nurec-archive-eval-pth-20261226/ \; 2>/dev/null; df -h / | tail -1
# 설정: bg20sky 설정에서 가중치만 2.0->3.0 (하늘 마스크 semantic_segmentation 유지)
if [ ! -f $BASE/scripts/carla_3cam504_render_expand100_${arm}.yaml ]; then
  sed -e 's/bg20sky/bg30sky/g' -e 's/background: 2.0.*/background: 3.0  # [SKY 2026-12-26] upper weight, depth-derived sky mask/' \
    $BASE/scripts/carla_3cam504_render_expand100_bg20sky.yaml \
    > $BASE/scripts/carla_3cam504_render_expand100_${arm}.yaml
  grep -n "background:\|semantic_segmentation:\|run_name:" $BASE/scripts/carla_3cam504_render_expand100_${arm}.yaml
fi
if [ ! -f $BASE/runs/phase2-expand100-${arm}-20261226/checkpoints/last.ckpt ]; then
  echo "=== TRAIN $arm ==="; date; df -h / | tail -1
  bash $BASE/scripts/run_train.sh $BASE/scripts/carla_3cam504_render_expand100_${arm}.yaml phase2-expand100-${arm}-20261226 $BASE/logs/train_${arm}.log
  echo "TRAIN_${arm}_DONE rc=$?"; date; df -h / | tail -1
else echo "skip train $arm"; fi
cd ~/carla-work/instant-nurec
for step in 100 200 300 400; do
  ep=$((step/100-1)); printf -v ep2 "%02d" $ep
  ck="$BASE/runs/phase2-expand100-${arm}-20261226/checkpoints/epoch=epoch=${ep2}-step=step=${step}.ckpt"
  [ "$step" = 400 ] && ck="$BASE/runs/phase2-expand100-${arm}-20261226/checkpoints/last.ckpt"
  out="$BASE/eval/expand_${arm}_${step}.pth"
  [ -f "$out" ] || .venv/bin/python $BASE/scripts/export_ckpt.py --ckpt "$ck" --base $HOME/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth --out "$out"
done
echo EXPORT_BG30SKY_OK; date
CAMS="--camera-id camera_front_wide_120fov --camera-id camera_cross_left_120fov --camera-id camera_cross_right_120fov"
run_eval () { # $1=tag $2=step $3=scale_max $4=shift
  local tag=$1 step=$2
  export SIZECAP_SCALE_MAX=$3 SIZECAP_SHIFT=$4
  export INSTANT_NUREC_FULL_PT=$BASE/eval/expand_${arm}_${step}.pth
  for v in val01 val02 val03 val04; do
    if [ ! -f "$BASE/eval/render_${v}/${tag}_${v}_metrics.json" ]; then
      echo "=== $v $tag scale_max=$3 shift=$4 ==="; date
      .venv/bin/python $BASE/scripts/run_inference_sizecap.py --model pa-multiview --ncore-path $BASE/ncore-3cam/carla_sub1_${v}_3cam.json --output-dir $BASE/eval/out_${tag}_${v} --merge --n-gaussians 8000000 $CAMS || { echo "INFER_FAIL $v $tag"; continue; }
      .venv/bin/python $BASE/scripts/eval_render.py --ply "$BASE/eval/out_${tag}_${v}/*/*/*/*.ply" --clip $BASE/data-raw/${v}/clip00 --out $BASE/eval/render_${v} --tag ${tag}_${v} || echo "RENDER_FAIL $v $tag"
      .venv/bin/python $BASE/scripts/ply_stats.py --ply "$BASE/eval/out_${tag}_${v}/*/*/*/*.ply" --tag ${tag}_${v} > $BASE/eval/render_${v}/${tag}_${v}_ply.json
      rm -rf "$BASE/eval/out_${tag}_${v}"
    else echo "skip $v $tag"; fi
  done
}
# 1차: 전 체크포인트 상한0.04 (기준과 같은 조건)
for step in 100 200 300 400; do run_eval ${arm}_${step}_cap004 $step 0.006 -0.88509; done
cat > $BASE/scripts/aggregate_bg30sky.py <<'PY'
import json,os,sys
BASE=os.path.expanduser("~/carla-work/nurec-stage2-3cam")
arms=["zeroshot","bg05_infercap004","bg20sky_300_cap004","bg20sky_300_uncap","bg05sky_400_cap004","bg05sky_400_uncap","bg10sky_300_cap004","bg10sky_300_uncap"]+[f"bg30sky_{s}_cap004" for s in [100,200,300,400]]
# 정점 상한 스윕 팔이 있으면 포함
for cap in ["cap005","cap006","cap007","uncap"]:
    for s in [100,200,300,400]:
        t=f"bg30sky_{s}_{cap}"
        if all(os.path.exists(f"{BASE}/eval/render_{v}/{t}_{v}_metrics.json") for v in ["val01","val02","val03","val04"]):
            arms.append(t)
vals=["val01","val02","val03","val04"]; res={}
for arm in arms:
 per={}; ok=True
 for v in vals:
  try:
   d=json.load(open(f"{BASE}/eval/render_{v}/{arm}_{v}_metrics.json")); ply=json.load(open(f"{BASE}/eval/render_{v}/{arm}_{v}_ply.json"))
  except FileNotFoundError: ok=False; break
  per[v]={**d["mean"],"n_gaussians":d["n_gaussians"],"ply":ply}
 if not ok: print(arm,"MISSING"); continue
 mean={k:sum(per[v][k] for v in vals)/4 for k in ["ssim","ssim_ego_box_filled_gt","edge","coverage","alpha_mean"]}
 mean["opacity_median"]=sum(per[v]["ply"]["opacity"]["median"] for v in vals)/4
 mean["scale_median"]=sum(per[v]["ply"]["scale"]["median"] for v in vals)/4
 mean["edge_retention_vs_zeroshot"]=mean["edge"]/0.2602349188592699
 res[arm]={"mean":mean,"per_clip":per}; print(arm,{k:round(x,4) for k,x in mean.items()})
json.dump(res,open(f"{BASE}/eval/aggregate_bg30sky.json","w"),indent=1)
peak=max([100,200,300,400],key=lambda s:res[f"bg30sky_{s}_cap004"]["mean"]["ssim"])
open(f"{BASE}/eval/bg30sky_peak_step.txt","w").write(str(peak))
print("PEAK_STEP_CAP004",peak,res[f"bg30sky_{peak}_cap004"]["mean"]["ssim"])
print("AGGREGATE_BG30SKY_OK")
PY
.venv/bin/python $BASE/scripts/aggregate_bg30sky.py
PEAK=$(cat $BASE/eval/bg30sky_peak_step.txt)
echo "=== CAP SWEEP peak step $PEAK ==="; date
# log(scale_max)+shift=-6.001 유지 (cap004/무상한과 같은 이동점)
run_eval ${arm}_${PEAK}_cap005 $PEAK 0.0075 -1.1077
run_eval ${arm}_${PEAK}_cap006 $PEAK 0.009 -1.2901
run_eval ${arm}_${PEAK}_cap007 $PEAK 0.0105 -1.4443
run_eval ${arm}_${PEAK}_uncap $PEAK 0.045 -2.9
.venv/bin/python $BASE/scripts/aggregate_bg30sky.py
df -h / | tail -1
echo DRIVER_BG30SKY_ALL_DONE; date
