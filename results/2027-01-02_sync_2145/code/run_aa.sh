#!/bin/bash
set -u
DIR=$HOME/suhlee/aa-bev-query-20270102
cd "$DIR"
exec 9>"$DIR/runner.lock"
if ! flock -n 9; then echo "DUPLICATE_RUNNER_ABORT $(date -Is)" >> runner.log; exit 3; fi
echo "RUNNER_START $(date -Is) pid=$$" >> runner.log
echo "DESIGN AA fisheye BEV-query deformable atlas (queue AA common conditions, after X rerun done 2027-01-02 16:35:58): BEV 28x16=448 cell queries x_fwd[-14,18] y_lat[-14,14] z=0 project via camera ray (cam_pose xyz approx m/yaw sin-cos/pitch, fisheye az95 el scale) + learned deformable offsets tanh0.15, grid_sample DINO+RGB+depth per-camera atlas 18x32, validity-masked camera attention; pose branch separate yaw sin/cos+plan, pose/ray perturb control perturb_pose_ray yaw+15deg+pos shift, geometry dense x2+FiLM condsep middle, register over BEV tokens, time branch, prev generator-start only never adapter; arms layer ON then OFF 500steps accum2 seed1 dropout0.25 parts both bev_weight1.0 geom2.0 composite=no_feather observed fixed hole+boundary gen100% ego separate no harmonic/feather; judgement hole L1+remove/far-shuffle gap primary, evidence only fusion>remove AND >far-shuffle, gate eval15 0.6888 edge80 disp50 no-drop; token-collapse diag cosine<=0.95 target >=0.99 abort (pose rig-constant excluded), adapter-output cosine, injection RMS cap0.15 logged; semantic diagnostic-only instance/actor BLOCKED; 768x432 cache NOT native1920; output home NVMe, HDD write queue-append only, VRAM 30pct start rule torch-measured in code, other users untouched" >> runner.log
for layer in on off; do
  out=$DIR/out_$layer
  mkdir -p "$out"
  for f in LATENT_DONE.json PREV_CACHE_DONE.json latent_base.npy latent_gt.npy latent_prevgen.npy latent_prevwarp.npy prev_gen.npy warped_prev.npy prompt_embeds.pt; do
    [ -e "$out/$f" ] || cp "$HOME/suhlee/x-reinforce-rerun-20270102/out_rgblow_on_nofeather/$f" "$out/$f"
  done
  echo "ARM_START aa layer=$layer $(date -Is)" >> runner.log
  ~/carla-work/venv-sdxl/bin/python -u "$DIR/aa_probe.py" --parts both --layer $layer --rgb-weight 1.0 --geom-weight 2.0 --composite no_feather --steps 500 --accum 2 --seed 1 --dropout 0.25 --out "$out" > out_$layer.log 2>&1
  echo "ARM_EXIT aa $layer $? $(date -Is)" >> runner.log
done
echo "RUNNER_DONE $(date -Is)" >> runner.log
