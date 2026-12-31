# E parallel-encoder + Spatial Adapter (main, SDXL) — start report

- Lee orders: 2026-12-31 18:58 KST continue SDXL on main, start E parallel next;
  19:00 KST restart with strengthened position loss, branch dropout,
  hard-negative contrastive, observed-fixed / empty-only generation.
- Recipe: frozen B LoRA + frozen ControlNet canny (cn0.6, CPU-offloaded),
  parallel Spatial Adapter only trained (enc0.3, AdamW lr5e-4, 2424 steps,
  adapter 19,703,936 params), raw/geometry/temporal/diagnostic branches in
  parallel, branch dropout 0.25, hard-negative branch shuffle margin 0.03
  weight 2.0, lane/canny position-weighted MSE (1+18*lane_tag24+9*canny),
  hole-gated adapter residuals, observed-fixed alpha composite at eval
  (generation fills empty areas only).
- Generation 768x432 first; runner records measured OOM/collapse failure and
  only then falls back to 512x288. Supervision/render labelled 768 (main 8GB
  limit, not 1920).
- Limitation: F cache (hole/alpha/sem_tag) exists for 239/530 pairs; missing
  pairs fall back to hole=1, canny-only position weight, no composite.
  Diagnostic branch (semantic/simulated-LiDAR/waypoint) is diagnostic only.
- Verified 2026-12-31 19:06 KST: smoke768 train+eval passed
  (2-step smoke eval SSIM 0.4713, execution check only), main train768
  started 19:06:05 KST, step 0/2424, GPU 43%, VRAM 7,153MiB used.
- Main code ~/carla-work/e_parallel_experiment.py, runner
  ~/carla-work/run_e_parallel_20261231.sh, output /mnt/data/e-parallel-20261231/,
  queue record /mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md.
  Next after E: B parallel. Previous 19:00 partial archived in prev-1900/.
- Runner then evaluates fusion seed0/seed1, display50, branch remove/shuffle,
  and media, reporting each item with score/gate/why/photo/video/opinion.

## sem_tag fallback fix (Lee, 2026-12-31 19:39 KST)
- Main `~/carla-work/e_parallel_experiment.py` `f_masks()`: sem_tag/sem_valid present -> `1+18*lane+9*canny`; missing -> canny-only `1+9*canny`, lane weight dropped, hole mask retained. Backup `e_parallel_experiment.py.bak-20261231-1939-semtag`, py_compile OK.
- Verified 530 pairs: 148 sem_present, 91 sem_missing (pos_w max ~5.78 sampled), 291 no_frame (pre-existing fallback). No KeyError.
- Queue order unchanged: C position-loss re-experiment front, then B, item6, 7-11. E not restarted by this fix. Separate smoke512 geometry-token 576-vs-400 failure untouched.

## Result (main generation512, completed 2026-12-31 22:14 KST)
- Train512 2424 steps done 21:14 KST; fusion seed0/seed1, display50,
  branch remove/shuffle, media all exit 0; E_PARALLEL_DONE 22:14:26 KST.
- Representative15 fusion seed0 SSIM 0.5644 PSNR 18.65 edge_f1 0.2149,
  seed1 0.5648/18.66/0.2183, average 0.5646. Display50 0.5883/19.90/0.1866,
  background motion 54.4% of GT.
- Branch controls representative15: remove_raw 0.5641 shuffle_raw 0.5643,
  remove_geometry 0.5644 shuffle_geometry 0.5644, remove_temporal 0.5646
  shuffle_temporal 0.5643, remove_diagnostic 0.5641
  shuffle_diagnostic 0.5644. Fusion does not beat both remove and shuffle
  per branch; no branch input-use evidence.
- Training correct MSE last100 0.1148, shuffled MSE last100 0.1148,
  gap -0.0, hinge active 1.0. Contrastive margin 0.03 was not filled.
- Gate: numerically above prior E channel 0.4811 / diagnostic 0.4839 by
  about +0.08, but conditions differ (generation512 main-8GB labelled limit,
  hole-gated adapter, observed-fixed composite) and input-use/edge evidence
  fails, so not adoption evidence. Picture converges to average
  highway/guardrail; intersections, crosswalks and parked vehicles disappear.
- Media: media/contact_e_parallel.jpg (1024x1872 JPEG, SHA-256
  9edfae0701a65943783f1a91135ec2c8e5e23d96889adf24c70fc1253ad7056b),
  media/gt_vs_e_parallel.mp4 (H.264 1024x288 yuv420p 10fps 50 frames,
  SHA-256 3d2d9d53bdccae3c2b2d670455ad2a939376495bf89fd1e6c98f519798d65e90);
  both match main originals in /mnt/data/e-parallel-20261231/media/.
