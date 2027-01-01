# C position-loss rerun, ego separate (main, 2027-01-01)

Lee 2027-01-01 07:58 KST: main queue item started; in B/C/E the ego car is
rendered separately and only surroundings are generated. Adapter delivery
principles and raw+geometry branches applied.

- Queue next item: C parallel position-loss rerun (after E/E2), before B parallel.
- Code on main: `~/carla-work/c_posloss_ego_experiment.py`
  (patch: `patch_c_posloss_ego.py` in this folder), runner
  `~/carla-work/run_c_posloss_ego_20270101.sh`, output
  `/mnt/data/c-posloss-ego-20270101/`.
- Design: raw fisheye DINOv2+CNN branch + output-view geometry latent/mask
  branch only (temporal/diagnostic removed); patch xy, camera ray, camera
  offset, yaw sin/cos, ego pose sin/cos embeddings; far-shuffle contrastive
  margin 0.03 weight 2.0; branch dropout 0.25; lane/canny position loss
  1+18*lane+9*canny (sem_tag missing -> canny-only); hole-gated adapter
  residuals; observed-fixed alpha composite where F cache exists;
  pre-train diagnostics (correct vs far-shuffle cosine, branch gradient,
  attention entropy, 8-scene overfit probe); hidden-proxy RMS ratios logged.
- Ego separate: training loss weight 0 inside ego silhouette (latent grid),
  surroundings only generated; eval composites known ego model on top via
  `composite_ego_opaque`. Same rule recorded in main queue for B and E.
- Gate: rep15 >= 0.5095, edge >= 80% of 0.3032, disp50 no decline vs 0.3752;
  fusion > remove and > far-shuffle per branch (raw/geometry/all controls).
- Generation 768 first, measured failure only then 512 fallback labelled
  main-8GB limit, not 1920.

## Start attempt / blocker (2027-01-01 08:00-08:01 KST)

- Runner started twice (pid 3006298, then 3006829 after an empty-cache tweak).
- smoke768 train: CUDA OOM (CUBLAS alloc failed, ~80MiB free).
- smoke512 train: step 0 passed (peak 5398MiB, residual RMS ratios
  0.037-0.083, context ratio 0.0110), step 1 CUDA OOM: tried 2MiB,
  73.94MiB free, our process 5.64GiB.
- Desktop Showtime (`/usr/bin/showtime --gapplication-service`, 5 processes)
  holds about 1.61GiB VRAM; total desktop use 1985MiB / 8192MiB before start.
  These were not killed without Lee approval.
- No training is running. Next: Lee approval to close Showtime video apps
  and restart, or assign C to a sub, or approve a memory-reduced variant
  (e.g. frozen LoRA) which changes the C design.

## Restart after Showtime close (2027-01-01 08:02-08:04 KST)

- Lee approved closing Showtime and restarting on main at 08:02 KST.
- Showtime 5 processes terminated; VRAM used 1985MiB -> 321MiB, free 7518MiB.
- Runner pid 3007680 started 08:02:55 KST. smoke768 train exit 0
  (peak 5658MiB), smoke768 eval exit 0 (n=3, SSIM 0.472, smoke only).
- train768 (2424 steps) started 08:04:00 KST, pid 3008218 at check;
  GPU memory used 6241MiB / free 1598MiB at check.
- Pre-train diagnostics: raw cosine 0.9981, geometry cosine 0.9998,
  all cosine 0.9973 (weak token distinction, same warning as before);
  attention entropy 8.46; branch gradients raw_dino 0.0138, raw_cnn
  0.0063, geometry_lat 0.0102, geometry_map 0.0035; 8-scene overfit
  gap 0.0028 -> 0.1896.
- Design unchanged: ego rendered separately, surroundings only generated,
  raw+geometry two branches, adapter delivery principles. Generation 768,
  main 8GB labelled limit, not 1920.

## Final result (2027-01-01 10:00 KST, verified from queue log + metrics.json)

- Runner finished `C_POSLOSS_EGO_DONE width=768 next=B_parallel` at
  2027-01-01 10:00:00 KST; all items exit 0. Generation 768 (no 512
  fallback), main 8GB labelled limit, not 1920. Media on main:
  `/mnt/data/c-posloss-ego-20270101/media/contact_c_posloss_ego.jpg`,
  `gt_vs_c_posloss_ego.mp4`.
- 대표15 (eval15) fusion SSIM seed0 0.5489 / seed1 0.5498 — above the
  0.5095 gate (previous C best 0.4995 + 0.01). 표시50 (disp50) 0.5797,
  no decline vs 0.3752. Edge F1 0.2222/0.2293 — below the edge gate
  80% of 0.3032 = 0.2426, so the full gate is NOT passed (score bought
  partly with blur; background motion ratio disp50 0.4905).
- Controls (대표15, seed0): remove_raw 0.5486, remove_geometry 0.5484,
  remove_all 0.5404, shuffle_raw/geometry/all all 0.5489 = fusion.
  Fusion does not beat far-shuffle, so there is no input-use evidence
  for either branch; train gap_last100 = 0.0 agrees. The score gain
  cannot be credited to adapter inputs — ego-separate composite and
  observed-alpha composite are confounded contributors.
- Verdict: no adoption. Next in main queue: B parallel (layer injection
  ON/OFF both arms, ego separate). Daily-step run 2027-01-01 09:37
  verified this completion; 서브1 T parallel started 09:51 and 서브2 O2
  FLUX parallel fix/resume were already directed by Lee 09:41-09:42, so
  they were not duplicated.
