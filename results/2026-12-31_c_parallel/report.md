# C parallel-encoder + Spatial Adapter — start record

- Lee order: 2026-12-31 16:05 KST, start C parallel experiment on main now.
- Queue order recorded on main: C parallel now -> E parallel next -> B parallel after E -> paused F2 item 6 -> older items 7, 8, 9, 10, 11a-d.
- Main queue document: `/mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md`
- Code: `~/carla-work/c_parallel_experiment.py` on main; local copy in this folder.
- Runner: `~/carla-work/run_c_parallel_20261231.sh` on main.
- Output: `/mnt/data/c-parallel-20261231/` on main.
- First runner started 2026-12-31 16:08:48 KST. Prep completed 16:15:16 KST. The first smoke failed from an RGB NHWC/NCHW code bug, not OOM/collapse; this was corrected and logged, then restarted at 768.
- Corrected runner PID (제외) started 16:15:56 KST. Smoke768 train/eval passed; full train768 PID (제외) started 16:16:56 KST.
- Verified 16:19:39 KST: train step 50/2424, elapsed in training log 119s, peak allocated VRAM 5690MiB, GPU memory used 7399MiB / free 440MiB. Measured rate from step 0 to 50 is about 2.18s/step, so remaining training is roughly 86 minutes before evaluation/control arms (estimate, not a promise).

## Architecture

Parallel branches, not sequential condition addition:

1. Raw branch: original fisheye DINOv2 tokens (4 cameras, depth-aware token embedding) plus original fisheye RGB CNN.
2. Geometry branch: projected BEV RGB VAE latent plus observed/height/canny masks, and BEV feature/height/log-range/weight map encoder.
3. Temporal branch: previous-frame DINO tokens plus relative ego pose.
4. Diagnostic branch: semantic, simulated-LiDAR, and waypoint BEV encoders separately. This branch is diagnostic, not mainline adoption evidence.

All branch tokens enter one Spatial Adapter cross-attention fusion. Spatial queries produce multi-scale SDXL UNet down/mid residuals; 96 context queries are appended to the SDXL text context for early/mid/late cross-attention injection.

Training uses branch dropout 0.1, one hard-negative shuffled branch per step with detached shuffled loss, hinge margin 0.01, 2424 steps, SDXL LoRA plus adapter training. Evaluation includes fusion seed0/seed1, display50, and per-branch remove/shuffle controls on representative15. Input-use evidence requires fusion above both remove and shuffle for that branch.

## Resolution condition

Generation 768x432 is tried first. If smoke/train records OOM, collapse, or infeasibility, the runner logs the measured failure and falls back to 512x288. Supervision/render follow the actual generation size and are labelled main-8GB limits, not 1920.

## 최종 결과 (2026-12-31 18:19 KST 완료)

메인 서버 실행이 768 너비로 끝났다. 학습 16:16:56-17:43:08 KST, 평가·대조군·미디어까지 18:19:17 KST 완료, 다음은 E parallel 큐.

| arm | 대표15 SSIM | PSNR | edge F1 |
|---|---:|---:|---:|
| fusion seed0 | 0.4343 | 11.99 | 0.1511 |
| fusion seed1 | 0.4318 | 12.52 | 0.0899 |
| 표시50 fusion seed0 | 0.3752 | 10.99 | 0.1480 |
| remove_raw | 0.4187 | 11.83 | 0.1591 |
| shuffle_raw | 0.4342 | 11.99 | 0.1507 |
| remove_geometry | 0.4340 | 12.13 | 0.1507 |
| shuffle_geometry | 0.4343 | 11.99 | 0.1506 |
| remove_temporal | 0.4351 | 12.00 | 0.1495 |
| shuffle_temporal | 0.4343 | 11.99 | 0.1508 |
| remove_diagnostic | 0.4328 | 11.97 | 0.1532 |
| shuffle_diagnostic | 0.4343 | 11.99 | 0.1504 |

입력 사용 증거는 없다. raw를 제거하면 0.4187로 떨어지지만 다른 장면 raw로 바꾼 shuffle_raw는 0.4342로 정상과 같고, geometry·temporal·diagnostic은 제거·교체 모두 정상과 같거나 높다. fusion이 remove와 shuffle을 모두 이기는 branch가 없다.

왜 미달인가: 표시50 background motion ratio 0.0199로 시간 움직임이 거의 붕괴했고, 대표15 0.433 수준(seed 평균)도 기존 화면 수준에 못 미친다. 병렬 토큰이 위치를 정확히 찍지 못한다는 V probe3·U와 같은 패턴이다.

수치는 메인 서버 metrics.json summary에서 직접 읽었다. 미디어·가중치는 커밋에서 제외했다.
