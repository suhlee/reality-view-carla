# F2 generation-resolution queue addition (2026-12-31 08:27 KST, Lee approved)

Main track (RTX 3070 Ti 8GB), depth-sensor mode, F2 = warped previous
generated screen hint + SDXL inpainting of hole mask, observed region fixed.

## Current queue recorded 08:28-08:29 KST
Runner `run_ceff_queue_20261231.sh` pid 2474980, started 08:19:39 KST,
item 1 C channel contrastive training running (GPU 19-23%, VRAM 7,544/8,192MiB).
Order: 1 C channel contrastive → 2 C dedicated contrastive → 3 E channel
contrastive → 4 E dedicated contrastive → 5 F adapter contrastive →
6 F2 adapter contrastive → 7 F2 re-experiment ladder 7a-7d →
8 B re-experiment ladder 8a-8d → 9 C three-axis → 10 E three-axis.

## Added behind items 1-10 (item 11)
Waiter `~/carla-work/run_f2_resolution_after_queue.sh` pid 2476322,
verified waiting 08:29:21 KST (`F2RES_WAIT_START`), flock-guarded, starts
after QUEUE_DONE / runner exit. Code `f2_resolution_experiment.py`
(copy of `f2_experiment.py`, env-driven generation size/steps/guidance;
original untouched; py_compile and sh -n passed).
Queue doc appended: `/mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md`.
Outputs: `/mnt/data/f2-resolution-20261231/<arm>/out`, log `queue_f2_resolution.log`.

Resolution axis separated from SDXL native steps/guidance axis; same
warp-hint composite, hole mask, prompt, strength 0.9, seed 0, eval 768x432:
- 11a res768 matched: gen 768x432, steps 4, guidance 1.0
- 11b res1024 matched: gen 1024x576, steps 4, guidance 1.0 (if 8GB feasible)
- 11c native768: gen 768x432, steps 30, guidance 7.5
- 11d native1024: gen 1024x576, steps 30, guidance 7.5 (if feasible)

Baseline 512x288 SDXL: rep15 0.6227, disp50 0.5881. Control rep15 0.6230,
disp50 0.5883. Gate: rep15 >=0.6330, disp50 >=0.5883, edge retention
>=80% of control. Each arm reported one by one with score, gate, reason,
photo, video, opinion, infer ms/frame, OOM if any. No arm has run yet.
