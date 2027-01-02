# Main queue addition 2026-12-31 08:08 KST
Lee order: add C/E contrastive-loss experiments to main queue.

Current running item recorded 2026-12-31 08:08:42 KST:
0. F2 SDXL rerun (venv-sdxl/bin/python -u f2_experiment.py, PID 2471454 at record time)

Queued behind F2 SDXL rerun:
1. C channel contrastive: semantic+lidar+waypoint extra 8ch channel-added + strengthened contrastive hinge (correct extra vs shuffled extra)
2. C dedicated-encoder contrastive: base condition encoder + extra 8ch dedicated encoder residual fusion + same contrastive loss
3. E channel contrastive: semantic+lidar+waypoint extra 8ch channel-added + strengthened contrastive hinge
4. E dedicated-encoder contrastive: base condition encoder + extra 8ch dedicated encoder residual fusion + same contrastive loss

Each arm: input removal (extra=0) and shuffle evaluation, representative15/display50, edge, background motion, gate delta SSIM +0.01, edge retention >=80%, display50 no decline. Report each item one by one with score, gate, reason, photo, video, opinion.

Addition 2026-12-31 08:09 KST: F/F2 contrastive-loss experiments.
Queued after C/E contrastive arms:
5. F adapter contrastive: strengthened contrastive hinge, shuffled condition must be worse; input removal and shuffle controls.
6. F2 adapter contrastive: previous-screen hint adapter + strengthened contrastive hinge; input removal and shuffle controls.
Each arm: representative15/display50, edge, background motion, gate delta SSIM +0.01, edge retention >=80%, display50 no decline. Report each item one by one with score, gate, reason, photo, video, opinion.

Addition 2026-12-31 08:11 KST: F2/B re-experiments for average-road convergence.
Queued after F/F2 adapter contrastive arms:
7. F2 re-experiment
8. B re-experiment
Both must consider all four improvement axes, separated into attributable arms where feasible:
  1. Strengthened contrastive loss (shuffled condition must be worse)
  2. Semantic/waypoint/instance dedicated encoders fused into middle layers
  3. Lane/crosswalk position loss
  4. Data expansion for curves, intersections, rain, and vehicle-dense scenes
Each arm: input removal and shuffle controls, representative15/display50, edge, background motion, gate delta SSIM +0.01, edge retention >=80%, display50 no decline. Report each item one by one with score, gate, reason, photo, video, opinion.

Addition 2026-12-31 08:11 KST: F2/B re-experiments after item 6.
7. F2 re-experiment ladder (each 1500 steps): 7a semantic/waypoint/instance-proxy dedicated-encoder mid fusion -> 7b +lane/crosswalk position loss (tag24 RoadLine screen mask, L1 x5 extra) -> 7c +strengthened contrastive (margin 0.01, weight 1.0) -> 7d +hard-scene oversampling (rain/vehicle-rich/curve/intersection-proxy flags).
8. B re-experiment ladder (each 2424 steps, B LoRA+ControlNet frozen, encoder only): 8a B+extra8 dedicated encoder -> 8b +strengthened contrastive -> 8c +lane position weighted MSE (w=1+9*tag24 latent mask) -> 8d +hard-scene oversampling.

Pre-declared design (2026-12-31, executor):
- Strengthened contrastive hinge margin 0.01, weight 1.0 (2x previous E contrastive 0.005/0.5). Correct extra vs shuffled extra, base condition identical.
- C: 2424 steps, Adafactor as c-slw, LoRA+encoder, cond0.6 guidance3.0. Channel 76ch vs dedicated 68+8 (encoder params ~2x, recorded). Contrastive arms use 2 U-Net samples/step vs 1 for non-contrastive predecessors; steps equal.
- E: 2424 steps, AdamW encoder only, cn0.6 enc0.3 guidance3.0. Channel 75ch vs dedicated 67+8.
- F/F2 adapter contrastive: 1500 steps, 2 samples/step, correct vs shuffled non-geometry groups.
- Gates: C rep15 >=0.4998 (0.4898+0.01), edge >=80% of item17 edge 0.3032, disp50 >=0.4254; E rep15 >=0.4762 (B 0.4662+0.01), edge >=80% of B edge 0.3226, disp50 >=0.4142 (E slw); F/F2/F2r rep15 >=0.6330 (control 0.6230+0.01), edge >=80% of 0.2071, disp50 >=0.5883; B re-exp rep15 >=0.4762, edge >=80% of 0.3226, disp50 >=0.4065 (B disp50). Deltas vs same-structure non-contrastive predecessor also reported.
- Each arm: extra/input removal (zero) and shuffle controls, rep15/disp50, edge, background motion, contact sheet + GT|result video H.264 1024x288 yuv420p 10fps faststart.
- F2 SDXL rerun finished 2026-12-31 08:09 KST (sdxl_inpaint summary/media updated, GPU idle) before item 1 starts.
- Runner: ~/carla-work/run_ceff_queue_20261231.sh, code ceff_contrastive_experiment.py, outputs /mnt/data/ceff-20261231/, log queue_ceff.log in same dir.

Addition 2026-12-31 08:14 KST: C/E three-axis experiments.
Three axes: contrastive loss, dedicated-encoder fusion strength, data-diversity expansion.
Queued after F2/B re-experiments (items 1-4 already cover C/E channel/dedicated contrastive; do not duplicate those arms):
9. C three-axis: dedicated-encoder fusion-strength sweep + data-diversity expansion (curves, intersections, rain, vehicle-dense scenes), combined with strengthened contrastive loss.
10. E three-axis: dedicated-encoder fusion-strength sweep + data-diversity expansion (curves, intersections, rain, vehicle-dense scenes), combined with strengthened contrastive loss.
Each arm: input removal and shuffle controls, representative15/display50, edge, background motion, gate delta SSIM +0.01, edge retention >=80%, display50 no decline. Report each item one by one with score, gate, reason, photo, video, opinion.

Addition 2026-12-31 08:14 KST: C/E three-axis experiments after item 8 (no duplication of items 1-4).
9. C three-axis: dedicated-encoder contrastive (margin 0.01/weight 1.0) + hard-scene oversampling training (rain/vehicle-rich/curve/intersection-proxy), extra-residual fusion-strength sweep at eval extra_scale 0.5/1.0/1.5 on rep15 seed0, primary extra_scale 1.0 seed0/1 + disp50, zero/shuffle controls.
10. E three-axis: same design on E dedicated encoder.
Note: C contrastive batch-2 forward OOM on 8GB (smoke 2026-12-31); correct/shuffled conditions are forwarded sequentially batch-1 with a joint hinge loss backward. Same FLOPs and steps, lower memory.

Addition 2026-12-31 08:27 KST: F2 generation-resolution experiments (Lee approved).
Queued BEHIND items 1-10 (running runner run_ceff_queue_20261231.sh, item 1 C channel contrastive started 08:19:39 KST). Waiter: ~/carla-work/run_f2_resolution_after_queue.sh waits for QUEUE_DONE / runner exit, flock-guarded. Code: f2_resolution_experiment.py (copy of f2_experiment.py, env-driven gen size/steps/guidance; original untouched). Outputs /mnt/data/f2-resolution-20261231/<arm>/out, log queue_f2_resolution.log.
Resolution axis separated from SDXL native steps/guidance axis; same warp-hint composite, hole mask, prompt, strength 0.9, seed 0, eval 768x432:
11a. F2 SDXL res768 matched: gen 768x432, steps 4, guidance 1.0 (only resolution vs 512x288 baseline rep15 0.6227/disp50 0.5881)
11b. F2 SDXL res1024 matched: gen 1024x576, steps 4, guidance 1.0 (if 8GB feasible; failure recorded, does not block 11c)
11c. F2 SDXL native768: gen 768x432, steps 30, guidance 7.5 (native steps/guidance axis at fixed 768)
11d. F2 SDXL native1024: gen 1024x576, steps 30, guidance 7.5 (if feasible)
Gate: rep15 >=0.6330 (control 0.6230+0.01), disp50 >=0.5883, edge retention >=80% of control. Report each arm one by one with score, gate, reason, photo, video, opinion, infer ms/frame and VRAM/OOM if any.

## Supervision resolution 1920 order (Lee, 2026-12-31 08:36 KST)
- From now on, every new experiment arm uses supervision (training/evaluation target screen) width 1920, i.e. 1920x1080 for 16:9 screen supervision, unless the arm has no screen-supervision target; then record why not applicable and keep its native target (e.g. T atlas-map loss) separate.
- Do NOT interrupt or change the currently running arm. Apply from the next arm onward.
- This is a condition change: do not compare directly with pre-1920-supervision baselines/gates as if matched. Report (a) 1920-supervision score, (b) 768-reduced score for continuity, (c) GT source: native 1920x1080 collection vs upscaled 1280x720 GT (upscaled = diagnostic label, not native detail). Adoption/gate verdict requires a matched 1920-supervision baseline/control rerun or must be labelled diagnostic-only.
- Generation resolution, render resolution, atlas resolution/range, camera/depth resolution are separate axes; record each beside the score. Raising supervision alone does not prove sharper input/generation.
- If 1920 supervision is infeasible on the host (e.g. main 8GB OOM), record the measured failure and use a labelled workaround (crop/sequential/CPU loss) without silently lowering supervision; quality verdict stays diagnostic until matched.

### Main applicability (checked 2026-12-31 08:37 KST)
- Running, unchanged: item 1 C channel contrastive (ceff_contrastive_experiment.py c-train --mode channel, elapsed 17:21 at check, GPU 16%, VRAM 7544/8192MiB).
- Next arms items 2-11 (C dedicated, E channel/dedicated, F/F2 adapter contrastive, F2/B ladders, C/E three-axis, F2 generation-resolution 11a-11d): supervision target 1920x1080 from next arm. F2 item 11 generation axis (768/1024/native) stays separate from supervision 1920; its old gate vs 512 SDXL/control is continuity-only until matched 1920-supervision control exists.
- C/E generation remains its own axis (512 base; 768 collapse history); do not conflate generation raise with supervision raise.

## Render resolution 1920 order (Lee, 2026-12-31 08:37 KST)
- From now on, every new experiment arm renders the final rear8m/above5m screen at width 1920, i.e. 1920x1080, together with supervision 1920x1080 (order 08:36 KST). Apply from the next arm onward; do not interrupt or change the currently running arm.
- Render, supervision, generation, atlas, camera, depth are separate axes; record each beside every score. A 1920 render of a lower-resolution generation/atlas does not prove native 1920 detail.
- Condition change: report 1920x1080 score plus 768-reduced continuity score, GT source native 1920 vs upscaled 1280x720, and label gate/adoption diagnostic-only until a matched 1920 render+supervision baseline/control rerun exists. Old 768-render baselines/gates are continuity only.
- Media: keep GT|result comparison readable; if GT is 1280x720 native, state upscale in caption. Do not silently downscale the 1920 result in the record; a 1024x288 chat video is a delivery copy, original 1920 frames/video retained where feasible.
- If 1920 render is infeasible on host (main 8GB), record measured OOM/time and labelled workaround; do not silently render 768 and call it 1920.

### Main applicability
- Running unchanged at 08:37 KST check: item 1 C channel contrastive. Next arms items 2-11: render 1920x1080 + supervision 1920x1080. Item 11 F2 generation 768/1024/native axis stays separate; render/supervision 1920 on top, old gate continuity-only.
2026-12-31 08:38 KST Lee order: semantic and instance resolution also 1920x1080 from next arm, together with supervision/render/generation 1920. If limited by OOM/time/collapse/sensor bundle, record measured limit and use labelled workaround; do not silently lower and call it 1920. Separate axes in score line: camera/depth/semantic/instance/atlas/generation/supervision/render.

## 인코더 융합 개선 원칙 (Lee 승인 2026-12-31 09:45 KST)

배경: 전용 인코더 융합을 해도 제거/셔플 대조군에서 점수가 거의 안 떨어진 사례가 반복됐다(T stage a/b/c, B SDXL, U SD1.5+LCM). 이는 융합 특징이 생성기 안에서 위치 결정에 쓰이지 않는다는 뜻이다. 앞으로 모든 서버의 다음 팔 설계에 아래를 고려한다. 실행 중인 팔은 중단하지 않고 다음 팔부터 적용한다.

1. Hard negative 대조 손실: 무작위 셔플만이 아니라 비슷한 장면의 다른 지도/시맨틱/웨이포인트를 섞은 hard negative를 포함한다. 맞는 조건이 섞은 조건보다 확실히 잘 맞아야 하며, margin/weight를 기록한다.
2. Cross-attention 정렬: 인코더 출력을 단순 채널 연결/합산하지 않고, 생성기/UNet의 초기·중간층에서 cross-attention 또는 동등한 정렬 기제로 조건 특징을 참조하게 한다. FiLM만 쓰는 경우 그 한계를 기록한다.
3. 인코더 dropout/bottleneck: 조건 그룹 dropout으로 특정 입력 없이는 맞힐 수 없게 강제 의존성을 만들고, 필요하면 bottleneck token으로 압축해 핵심 위치 정보만 통과시킨다. dropout 비율과 bottleneck 크기를 기록한다.
4. 초기·중간층 반복 주입: 마지막 층 한 번이 아니라 초기·중간층에 반복 주입해 평균 도로 prior가 굳기 전에 위치를 정하게 한다. 주입 위치를 팔마다 명시한다.
5. 목표 지도/학습 목표 선명화: 동적 차량·그림자 마스킹 또는 하향 가중, 비·젖은 노면 분리, 신뢰도 높은 관측만 남기기, 차선·횡단보도 정렬, 근거리 가중치를 적용한다. 목표가 뭉개져 있으면 입력을 써도 날카로운 구조를 배울 수 없다.
6. Long-tail 데이터: 곡선, 교차로, 차량 많은 장면, 비, 비정형 도로처럼 평균 도로로는 맞힐 수 없는 장면을 늘린다. 데이터 구성 비율을 기록한다.
7. 인코더 사전학습: 본 학습 전에 인코더가 입력만으로 지도/웨이포인트/시맨틱의 공간 특징을 복원하는 보조 과제로 예열하는 팔을 고려한다.

사용 증거 확인(필수):
- 모든 융합 팔은 채널 연결 대조군, 입력 제거(remove), 입력 셔플(shuffle, 가능하면 hard negative 셔플) 대조군을 함께 둔다.
- 사용 증거는 fusion 점수가 remove와 shuffle보다 모두 높을 때만 인정한다. 제거/셔플에서 안 떨어지면 "입력 사용 증거 없음"으로 보고하고, 게이트 미달 이유에 융합 강도/주입 위치/대조 손실/목표 품질을 분리해 적는다.
- 게이트: 대표15 ΔSSIM >= +0.01, 엣지 유지율 >= 80%, 표시50 하락 없음, 사진 확인. 점수 옆에 입력별 인코더, 융합 위치, 감독/렌더/생성/시맨틱/인스턴스/깊이 해상도를 기록한다.
- 1920 원칙(2026-12-31 08:36-08:39 KST 지시)과 함께 적용한다. 제한이 있으면 OOM/시간/붕괴를 측정해 기록하고 라벨 붙인 우회를 쓰며 조용히 낮추지 않는다.
- 위 7가지를 한 팔에 다 넣을 수 없으면, 무엇을 넣고 무엇을 뺐는지와 이유를 기록한다. 우선순위는 대조 손실 강화, 초기·중간층 주입, 목표 선명화, long-tail 데이터 순이다.

## 입력 사용 강제 실험 (Lee 승인 2026-12-31 13:15 KST)
- 목적: 인코더 입력이 실제로 쓰이게 만든다. fusion이 remove와 shuffle보다 모두 높을 때만 입력 사용 증거로 인정한다.
- 다음 팔 적용: hard negative 대조(비슷한 장면의 틀린 조건), 초기·중간층 반복 주입(cross-attention/FiLM 다층), 인코더 dropout/bottleneck, 목표 지도 선명화, long-tail 데이터(곡선·교차로·차량 많음·비).
- 대조군 필수: channel, fusion, fusion_remove, fusion_shuffle(hard negative 포함). 제거/셔플에서 안 떨어지면 입력 사용 증거 없음으로 보고하고 융합 강도/주입 위치/대조 손실/목표 품질을 분리해 이유를 적는다.
- 실행 중 팔은 중단하지 않는다. 다음 팔 시작 시 조건 줄로 실제 적용 여부를 확인한다.

- V안 ORV 등록·보류 (2026-12-31 13:48 KST Lee 지시): DINO 특징 + 4D 공유 장면 표현 + 4DGS/MeanFlow/Planner 병렬 헤드. 프로젝트 https://openrealityview.github.io/open-reality-view/ GitHub https://github.com/OpenRealityView/open-reality-view 코드 Apache-2.0, 코드·모델·논문 coming soon, 데이터셋 비영리 라이선스 제한. 실행 검증 전이라 실행 큐에 넣지 않음.

## B/C/E parallel-structure generation resolution condition (Lee, 2026-12-31 16:04 KST)
- For main B/C/E parallel-structure experiments, try generation resolution 768 first.
- If 768 fails (OOM, collapse, or infeasible on main 8GB), record the measured failure and return to generation 512.
- Do not interrupt the currently running main item 6.

## Main queue paused - item 6 at front (Lee, 2026-12-31 16:04 KST)
- Stopped the currently running item 6 F2 adapter contrastive and placed it at the FRONT of the main queue. It is the first item to run when the main queue resumes, before items 7, 8, 9, 10 and 11a-d.
- Stop state: item 6 log had reached step 1000/1500 (val_ssim768 0.6651, gap_recent 0.0266); no item-6 output/checkpoint files were found under /mnt/data/ceff-20261231/06_f2, so resume reruns item 6 from the start rather than continuing mid-training.
- Partial log preserved at /mnt/data/ceff-20261231/logs/06_f2_adapter_contrastive.paused-20261231-160546.log. Before rerunning, keep that paused log; the runner redirect would otherwise overwrite logs/06_f2_adapter_contrastive.log.
- Resume order: 6 F2 adapter contrastive -> 7 F2 re-experiment ladder -> 8 B re-experiment ladder -> 9 C three-axis -> 10 E three-axis -> 11a-d F2 generation-resolution.
- Exact item-6 command: cd ~/carla-work && venv-sdxl/bin/python -u ceff_contrastive_experiment.py f-arm --arm f2_adapter_contrastive --contrastive --steps 1500 --outdir /mnt/data/ceff-20261231/06_f2 (with the runner environment from run_ceff_queue_20261231.sh).
- The F2 generation-resolution waiter (PID 2476322 at stop time) was SIGSTOP-paused only to prevent item 11 from auto-starting ahead of the paused queue when the main runner was stopped. After items 6-10 complete, SIGCONT that waiter if the same PID still exists; otherwise restart ~/carla-work/run_f2_resolution_after_queue.sh. Do not start item 11 before items 6-10.

## Parallel-encoder queue order (Lee, 2026-12-31 16:05 KST)
- Start now on main: C parallel-encoder + Spatial Adapter. Raw fisheye DINO+CNN branch, depth/geometry latent+mask branch, temporal branch, and diagnostic semantic/simulated-LiDAR/waypoint branch run in parallel into one Spatial Adapter cross-attention fusion; multi-scale residuals plus 96 context tokens inject into early/mid/late generator layers. Branch dropout 0.1 and per-branch remove/shuffle controls are required; fusion must beat both remove and shuffle for input-use evidence.
- Generation resolution: try 768x432 first; if measured OOM/collapse/infeasible, record the failure in /mnt/data/c-parallel-20261231/logs and fall back to 512x288. Supervision/render follow the actual generation size and are labelled main-8GB limits, not 1920.
- Next after C: E parallel-encoder + Spatial Adapter.
- After E: B parallel-encoder + Spatial Adapter.
- After B: resume paused item 6 F2 adapter contrastive at the front of the older queue, then items 7, 8, 9, 10, 11a-d. This supersedes the earlier F2-front resume order only for the C -> E -> B parallel experiments Lee inserted at 16:05 KST.
- Runner: ~/carla-work/run_c_parallel_20261231.sh; code ~/carla-work/c_parallel_experiment.py; output /mnt/data/c-parallel-20261231/.

## E parallel start (Lee, 2026-12-31 18:58 KST)
- SDXL continues on main. E parallel-encoder + Spatial Adapter started after C parallel.
- Recipe: frozen B LoRA + frozen ControlNet canny (cn0.6), parallel Spatial Adapter only trained (enc0.3, AdamW lr5e-4, 2424 steps), branch dropout 0.1, hard-negative branch contrastive, branch remove/shuffle controls.
- Generation 768 first; measured OOM/collapse/infeasible failure recorded, then 512 fallback.
- Code ~/carla-work/e_parallel_experiment.py, runner ~/carla-work/run_e_parallel_20261231.sh, output /mnt/data/e-parallel-20261231/. Next after E: B parallel.
- E parallel restart 19:00 KST (Lee): lane/canny position-weighted loss, branch dropout 0.25, hard-negative margin 0.03 weight 2.0, hole-gated adapter residuals + observed-fixed (alpha) composite, generation only in empty areas. Previous 19:00 smoke/train partial archived under /mnt/data/e-parallel-20261231/prev-1900/.

## C parallel re-experiment with strengthened position loss (Lee, 2026-12-31 19:37 KST)
- Queue position: after the current E parallel-encoder + Spatial Adapter experiment finishes, and BEFORE B parallel. Do NOT interrupt the current E parallel experiment. This supersedes the earlier "Next after E: B parallel" line only by inserting this C item between E and B. After this C item: B parallel, then paused item 6 F2 adapter contrastive, then items 7, 8, 9, 10, 11a-d.
- Why: C parallel (2026-12-31) scored rep15 avg SSIM 0.4330 (seed0 0.4343 / seed1 0.4318), disp50 0.3752, far below gate 0.5095 (C best item17 0.4995 + 0.01). Correct vs shuffled MSE gap was 0.0 with hinge 100% active, and pictures converged to an average straight road (intersections/crosswalks/parked vehicles disappeared). Lee asked whether redoing C parallel with strengthened position loss would do better than E parallel; assistant judged C redo more likely to improve because E mixes B+C and attribution is harder. Lee ran E first with the added conditions (19:00 KST), and at 19:37 KST ordered this C item added to the main queue considering that judgment.
- Design (SDXL continues on main, Lee 2026-12-31 18:58 KST; FLUX/MeanFlow/LCM not used on main 8GB for this item):
  1. Strengthened position loss (primary change): lane/crosswalk position loss plus canny/edge position-weighted MSE, following the E-parallel restart recipe as the starting point (lane tag24 / canny weighted MSE 1+18*lane+9*canny) adapted to C inputs; record exact weights/masks actually used. Thin structures (lane, crosswalk, vehicle boundaries) must be weighted so the generator cannot ignore their positions.
  2. Branch dropout strengthened (E restart used 0.25; record actual value) so no single branch becomes a shortcut.
  3. Hard-negative contrastive strengthened (E restart used margin 0.03 / weight 2.0; record actual values): correct branch input must beat a similar-scene wrong branch input, not only random shuffle.
  4. Observed area fixed, generate only empty/hole areas: hole-gated adapter residuals and observed-fixed (alpha) composite where masks exist; record fallback where hole/alpha/sem_tag cache is missing, do not silently treat fallback as observed-fixed.
  5. Parallel structure unchanged in principle: raw fisheye RGB (DINOv2 tokens + RGB CNN), depth/geometry latent+mask, temporal, and diagnostic semantic/simulated-LiDAR/waypoint branches in parallel into one Spatial Adapter; multi-scale residuals + context tokens injected repeatedly into early/mid/late SDXL layers. Diagnostic branch remains diagnostic only, not mainline adoption evidence.
  6. Attribution note: position loss is the primary variable vs the failed C parallel; dropout/contrastive/observed-fixed follow the E restart recipe, so if all are changed together, report that the gain cannot be attributed to position loss alone unless an ablation arm is run.
- Generation resolution: try 768x432 first; if measured OOM/collapse/infeasible on main 8GB, record the measured failure and fall back to 512x288 (Lee 2026-12-31 16:04 KST). Supervision/render follow actual generation size and are labelled main-8GB limits, not 1920. Record camera/depth/semantic/instance/generation/supervision/render axes beside every score.
- Controls and gate: fusion seed0/seed1 rep15, disp50, per-branch remove and shuffle (hard-negative shuffle where feasible). Input-use evidence only if fusion > remove AND fusion > shuffle. Gate: rep15 >= 0.5095, edge retention >= 80% of C item17 edge 0.3032, disp50 no decline vs C parallel disp50 0.3752 (and report vs older C disp50 0.4254 separately), picture inspection. Also report delta vs failed C parallel rep15 0.4330 / disp50 0.3752, PSNR, edge, coverage, background motion, correct-vs-shuffled MSE gap and hinge activity.
- Report this item on its own when finished: plain interpretation first, score, gate, why it passed/missed, photo, GT|result video (H.264 1024x288 yuv420p 10fps faststart delivery copy), and opinion. Do not batch it with B or later items.
- Suggested code/output naming (executor to confirm at start): reuse ~/carla-work/c_parallel_experiment.py with position-loss options, output under /mnt/data/c-parallel-posloss-20261231/ or a dated successor folder; record exact code, runner, output and log paths in this queue file when it starts.


## C parallel position-loss re-experiment moved to FRONT of main queue (Lee, 2026-12-31 19:38 KST)
- Lee order: put the C parallel-encoder + Spatial Adapter re-experiment with strengthened position loss (design recorded in the 19:37 KST section above) at the FRONT of the main queue.
- Do NOT interrupt the current E parallel experiment. C is the first waiting item: when the current E slot ends (finish, measured failure, or Lee stops it), C runs first, ahead of B parallel, paused item 6 F2 adapter contrastive, items 7, 8, 9, 10, 11a-d, and ahead of any E retry/restart unless Lee reorders again.
- This supersedes the 19:37 KST queue-position line ("after E, before B") only in priority wording: C is now explicitly queue-front, not merely inserted between E and B. The 19:37 design, controls, gate, generation-768-first/512-fallback, and reporting requirements are unchanged.
- Order after C: B parallel -> paused item 6 F2 adapter contrastive -> 7 F2 re-experiment ladder -> 8 B re-experiment ladder -> 9 C three-axis -> 10 E three-axis -> 11a-d F2 generation-resolution.
- Status note at recording time (2026-12-31 19:38 KST, measured): no E parallel process was visible on main and GPU was 0% (VRAM 1266MiB used / 6573MiB free). E queue log shows train768 failed 19:06:33 KST (KeyError: 'sem_tag' in f_masks) and smoke512 fallback failed 19:06:47 KST. Do not wait indefinitely for a non-running E; whether to start queue-front C now or fix/restart E first is a Lee/parent decision. This entry changes queue order only and does not by itself start C.


## E parallel sem_tag fallback fix (Lee, 2026-12-31 19:39 KST)
- Lee approved: when sem_tag is missing, use canny position weight only and drop the lane weight.
- Fix applied to ~/carla-work/e_parallel_experiment.py f_masks(): if sem_tag/sem_valid present, pos_w=1+18*lane+9*canny as before; else pos_w=1+9*canny (lane weight dropped, hole mask still from F cache when present). Backup: e_parallel_experiment.py.bak-20261231-1939-semtag. py_compile OK.
- Verified on main 2026-12-31 19:40 KST over 530 pairs: 148 sem_present, 91 sem_missing (now canny-only, pos_w max ~5.78 on sampled missing frames vs ~23.2 with lane), 291 no_frame (pre-existing canny-only fallback). f_masks() returned hole/pos_w (54,96) at width768 without KeyError for both missing and present frames.
- Queue order UNCHANGED: C parallel position-loss re-experiment remains FRONT of main queue (19:38 KST), then B parallel, item6, 7, 8, 9, 10, 11a-d. This fix does not restart E and does not move E ahead of C; E restart timing remains a Lee/parent decision. Note the separate smoke512 failure (geometry token size 576 vs 400) was not part of this fix.

## E2 added to main queue (Lee, 2026-12-31 19:41 KST)

- E2: E parallel experiment plus previous generated output screen mixed with noise and fed into the generator, with ego-motion warp alignment added.
- Design: warp previous output by ego motion to current viewpoint, mix partial noise so generator only partly trusts it, inject into SDXL generator / Spatial Adapter path; first frame condition off.
- Controls required: prev remove, prev shuffle, noise alpha sweep, warp on/off; input-use evidence only if fusion > remove and fusion > shuffle.
- Keep existing E conditions unless changed by Lee: SDXL, generation 768x432 first, measured OOM/collapse only then 512 fallback, position-loss strengthening, branch dropout, hard-negative contrastive, observed-region fixed / hole-only generation, sem_tag fallback to canny-only position weight when sem_tag absent.
- Queue order unchanged at front: 1. C parallel position-loss re-experiment (front). E2 is added after C, before B parallel and items 6-11, unless Lee reorders.

## E2 moved to FRONT of main queue (Lee, 2026-12-31 19:41 KST)

- Lee order: put E2 at the FRONT of the main queue.
- This supersedes the E2 queue-position line in the section above (after C) and the C-front priority from 19:38 KST.
- New order: 1. E2 (E + previous generated output screen noise-mixed into generator + ego-motion warp) -> 2. C parallel position-loss re-experiment -> 3. B parallel -> 4. paused item 6 F2 adapter contrastive -> 5. item 7 F2 re-experiment ladder -> 6. item 8 B re-experiment ladder -> 7. item 9 C three-axis -> 8. item 10 E three-axis -> 9. item 11a-d F2 generation-resolution.
- E2 design/controls unchanged: warp previous output by ego motion, partial noise mix, first frame condition off, prev remove/shuffle, noise alpha sweep, warp on/off, fusion > remove and fusion > shuffle required for input-use evidence; SDXL generation 768x432 first, measured failure only then 512 fallback, sem_tag canny-only fallback.

## E parallel start correction (Lee, 2026-12-31 19:55 KST)
- Lee corrected: start E, not E2. E parallel experiment started on main with sem_tag canny-only fallback. E2 remains queued after E unless Lee reorders.

## E parallel generation 512 restart (Lee, 2026-12-31 20:17 KST)
- Lee ordered lowering E parallel generation to 512x288 after 768 OOM on main 8GB.
- Fixed 512 geometry position-embedding interpolation bug in e_parallel_experiment.py; merged frozen B LoRA into UNet to fit memory; sem_tag missing fallback remains canny-only position weight.
- Runner: ~/carla-work/run_e_parallel_512_20261231.sh, pid 2786051, started 2026-12-31 20:22:51 KST.
- Smoke512 train/eval passed; train512 2424 steps started 2026-12-31 20:24:08 KST. Then fusion seed0/seed1 eval15, disp50, branch remove/shuffle, media.

## E2 queue update: 8-frame segment + latest-layer injection, 3-way comparison (Lee, 2026-12-31 21:10 KST)

- Lee instruction: when E2 is run, also do 8-frame segment input/generation and latest-feature layer injection, and compare three results.
- E2 base definition remains: E parallel experiment plus previous generated screen ego-motion warp alignment, noise mixing, and generator input.
- Required 3-way comparison arms:
  1. E2 1-frame: generate 1 frame, feed back 1 previous generated frame (warp + noise mix).
  2. E2 8-frame segment: generate an 8-frame segment, feed back the previous 8-frame segment (warp + noise mix).
  3. E2 8-frame segment + latest-layer injection: same as arm 2, plus inject latest camera/adapter features into generator layers during generation (early/mid/late layer injection points recorded explicitly).
- Controls/evidence: prev remove, prev shuffle, warp on/off, noise-ratio sweep, latest-layer injection on/off; input-use evidence only if fusion > remove AND fusion > shuffle.
- Report each arm separately with representative15/display50 SSIM, gate verdict, why passed/missed, edge/coverage/motion where available, photo/video, and opinion. Do not batch away individual arm verdicts.
- Main-server limits: SDXL generation 768x432 first only if feasible; if measured OOM/collapse, record failure and fall back to 512x288 with explicit label. sem_tag absent fallback remains canny-only position weighting.
- Queue order note: this update records E2 design/comparison requirements only; it does not interrupt the currently running main E experiment and does not by itself reorder the queue unless Lee/parent explicitly changes priority.


## F2 queue update: 8-frame segment + latest-layer injection, 3-way comparison (Lee, 2026-12-31 21:12 KST)

- Lee instruction: change the queued F2 experiment so that, when F2 is run, it also does 8-frame segment input/generation and latest-feature layer injection, and compares three results.
- Scope: applies to the queued F2 work (paused item 6 F2 adapter contrastive and item 7 F2 re-experiment ladder). Item 11a-d F2 generation-resolution remains a separate resolution axis; do not silently merge the 8-frame/latest-layer comparison into item 11 unless Lee/parent explicitly orders it, and record which F2 item each arm belongs to.
- F2 base definition remains: previous generated screen hint, ego-motion warp alignment, noise mixing / partial trust, combined with current geometry/condition input into the generator. Previous screen is fed as generator starting point / hint, not as a substitute for camera-feature adapter condition; adapter carries camera/geometry features.
- Required 3-way comparison arms:
  1. F2 1-frame: generate 1 frame, feed back 1 previous generated frame (ego-motion warp + noise mix), existing F2 conditions otherwise.
  2. F2 8-frame segment: generate an 8-frame segment at once, feed back the previous 8-frame segment (each frame ego-motion warp aligned + noise mix).
  3. F2 8-frame segment + latest-layer injection: same as arm 2, plus inject latest camera/adapter features into generator layers during generation; record early/mid/late injection points and feature timestamps explicitly.
- Variable separation: segment length 1 -> 8 and latest-layer injection on/off must be separable from the three arms above; do not change generation resolution, steps/guidance, position loss, contrastive strength, or data at the same time unless recorded as a separate axis with its own control.
- Controls/evidence: prev remove, prev shuffle (hard-negative where feasible), warp on/off, noise-ratio sweep, latest-layer injection on/off, branch/adapter remove and shuffle where applicable. Input-use evidence only if fusion > remove AND fusion > shuffle.
- Gate/reporting: keep existing F2 gate unless Lee changes it (rep15 >= 0.6330 = control 0.6230 + 0.01, edge retention >= 80% of 0.2071, disp50 >= 0.5883), plus picture inspection. Report each of the three arms separately: plain interpretation first, representative15/display50 SSIM, PSNR/edge/coverage/background motion where available, gate verdict, why it passed/missed, photo, GT|result video, and opinion. Do not batch away individual arm verdicts; report each finished item/arm as it finishes.
- Main-server limits: generation 768x432 first only if feasible on main 8GB; if measured OOM/collapse/infeasible, record the measured failure and fall back to 512x288 with explicit label (never call a lowered run 768/1920). Record camera/depth/semantic/instance/generation/supervision/render axes beside every score; supervision/render 1920 orders remain separate axes and old-gate comparisons are continuity-only until a matched baseline exists.
- Queue order note: this update records F2 design/comparison requirements only; it does not interrupt the currently running main E experiment and does not by itself reorder the queue unless Lee/parent explicitly changes priority. Existing order context at recording: E running -> E2 (with its own 21:10 KST 3-way update) -> C parallel position-loss re-experiment -> B parallel -> paused item 6 F2 adapter contrastive -> item 7 F2 re-experiment ladder -> item 8 B re-experiment ladder -> item 9 C three-axis -> item 10 E three-axis -> item 11a-d F2 generation-resolution.

## W안 UVE식 시각 특징 대안 등록 (Lee, 2026-12-31 21:54 KST)
- W안: DINO+CNN 시각 특징을 이전 생성 구간+노이즈 생성기에 조건으로 넣는 생성안. atlas 미사용.
- 토큰 xy/ray/카메라/시간 임베딩, far-shuffle 대조, fusion>remove 이고 fusion>shuffle일 때만 입력 사용 증거.
- 제안 서버 서브1, U 재실험 직후 탐침 후보. 메인 실행 순서 변경 없음, 실행 중 작업 중단 없음.
## 어댑터 전달 문제 해결 원칙 (Lee, 2026-12-31 21:57 KST)
- 적용 범위: 어댑터를 쓰는 모든 실험. 실행 중 작업은 중단하지 않고 다음 팔부터 적용한다.
- 토큰마다 patch xy, camera ray, 카메라 위치/자세, 시간, modality 임베딩을 붙인다. rear yaw는 sin/cos로 표현한다.
- 기하 투영으로 출력 화면에 정렬한다. atlas top-down 조건을 cross-attention이 알아서 변환하게 두지 않는다.
- branch dropout과 far-shuffle 대조를 적용한다. fusion이 remove보다 높고 shuffle보다도 높을 때만 입력 사용 증거로 인정한다.
- hidden 대비 주입 RMS 비율을 기록한다.
- 본학습 전 진단: correct vs far-shuffle cosine, branch gradient, attention entropy, 8장면 overfit probe.

## Adapter branch 축소 실험: raw+geometry 두 개만 (Lee 승인 2026-12-31 22:27 KST)

- 목적: 어댑터로 들어가는 branch가 너무 많아 중복·평균화로 입력 사용 증거가 흐려지는지 확인한다.
- 조건: 어댑터 branch는 **raw**와 **geometry** 두 개만 남긴다.
  - raw: 원본 어안 RGB DINOv2 토큰 + RGB CNN 특징.
  - geometry: 출력 화면에 맞춘 깊이 투영 RGB latent + 관측/구멍 마스크 + 깊이/거리 특징.
  - diagnostic branch(camera semantic/map/waypoint/instance/actor box)는 이 실험에서는 제거한다. 진단 입력 기여도는 별도 diagnostic 팔로만 분리한다.
  - temporal branch는 이 실험에서는 제거한다. 이전 생성 화면이 필요한 안(E2/F2/U/V2/W)에서는 이전 화면을 어댑터로 보내지 않고 ego-motion warp 정렬 후 노이즈를 섞어 생성기 시작점/힌트로만 넣는다.
- 비교 팔:
  1. raw+geometry fusion
  2. raw only
  3. geometry only
  4. raw remove / raw shuffle(far-shuffle)
  5. geometry remove / geometry shuffle(far-shuffle)
  6. all remove / all shuffle(far-shuffle)
  7. 기존 4-branch(raw+geometry+temporal+diagnostic) 대조가 가능하면 같은 조건으로 병기한다.
- 입력 사용 증거 기준: fusion이 remove보다 높고 shuffle보다도 높아야 한다. raw/geometry 각각도 remove/shuffle보다 높아야 해당 branch 사용 증거로 인정한다. 제거·셔플해도 점수가 같거나 높으면 입력 사용 증거 없음으로 보고한다.
- 어댑터 전달 원칙 적용:
  - 토큰마다 patch xy, camera ray, 카메라 위치/자세, 시간, modality 임베딩을 붙인다. rear yaw는 sin/cos로 표현한다.
  - geometry 조건은 atlas top-down 변환을 cross-attention에 맡기지 말고, 기하 투영으로 출력 화면 위치에 맞춘다.
  - branch dropout과 far-shuffle 대조를 적용한다. 인접 프레임 shuffle만으로 대조하지 않는다.
  - hidden 대비 주입 RMS 비율을 층별로 기록한다. hook RMS 절대값만 기록하지 않는다.
  - 본학습 전 진단: correct vs far-shuffle 어댑터 출력 cosine, branch별 gradient norm, attention entropy, 8장면 overfit probe.
- 게이트/보고: 대표15 ΔSSIM ≥ +0.01, 엣지 유지율 ≥ 80%, 표시50 하락 없음, 사진 확인. 팔마다 점수·게이트·미달 이유·사진·동영상·의견을 따로 보고한다.
- 해상도: supervision/render/generation/semantic/instance/depth 1920 원칙을 적용하되, 제한 시 측정 후 라벨 우회로 기록한다. 생성 해상도를 줄여야 하는 안은 메인에서 하지 않고 서브에 배정한다.
- 운영: 실행 중 작업은 중단하지 않는다. 다음 어댑터 실험 팔부터 적용한다. 서브1/서브2는 VRAM 30% 이상 사용 가능할 때 시작하고, free<6GiB guard는 우리 작업만 대기/중단하며 다른 사용자 작업은 건드리지 않는다.

## E2 started (Lee, 2026-12-31 22:27 KST)
- Main queue next experiment E2 started after E parallel finished. Code ~/carla-work/e2_experiment.py (sha256 ecd977eac56ceb8c0b3205f6653870e509e399ad555c9c05e0340b45b06ed3aa), runner ~/carla-work/run_e2_20261231.sh, output /mnt/data/e2-20261231/.
- Applied from this arm: adapter-delivery principles (patch xy/camera ray/camera offset/yaw sin-cos/ego pose sin-cos embeddings, output-view geometry latent, far-shuffle contrastive, hidden-proxy RMS ratio logging, pre-train correct-vs-far-shuffle cosine/branch gradient/attention entropy/8-scene overfit diagnostics) and raw+geometry two adapter branches only (temporal/diagnostic adapter branches removed).
- Previous generated screen: ego-motion warp + noise mix into generator start/hint only, never through adapter. Training prev hint uses previous GT latent proxy; eval disp50 uses own generated previous/segment latents.
- 3-way comparison: 1-frame prev vs 8-frame segment vs seg8+latest-layer injection; controls raw/geometry/all remove+far-shuffle and prev remove/shuffle/nowarp. Generation 768 first, measured failure only then 512 fallback labelled main-8GB limit, not 1920.
- E2 start correction: first train512 attempt failed in pre-train diagnostics OOM (UNet/ControlNet already loaded); diagnostics moved before UNet load and memory reduced. Final code sha256 cb2a7f44f6541ae0cefac23a243a45570d86b53cbbfc87f6dd177e2766a68c7a. Generation768 smoke OOM measured twice, 512 fallback smoke passed, train512 2424 steps started 2026-12-31 22:33:22 KST. Diagnostics: correct-vs-far-shuffle cosine raw 0.9980 geometry 0.9999 all 0.9973, attention entropy 8.2976, overfit probe gap 0.001384 -> 0.137676.

## B/C/E ego separate, surroundings only (Lee, 2027-01-01 07:58 KST)
- In B, C and E experiments the ego car is rendered separately (known Model3 model, composite_ego_opaque on top at eval) and only the surroundings are generated. Training loss weight is zero inside the ego silhouette where the pipeline allows it; do not ask the generator to draw the ego car.
- Adapter delivery principles and raw+geometry two branches apply (Lee 2026-12-31 21:57 / 22:27 KST).
- C position-loss rerun started 2027-01-01 with this design: code ~/carla-work/c_posloss_ego_experiment.py sha256 8e52ad23a2a5c1d9163b337e8647f29c62a239cfd893cf5d9836c763f16a1dc4, runner ~/carla-work/run_c_posloss_ego_20270101.sh, output /mnt/data/c-posloss-ego-20270101/. Generation 768 first, measured failure only then 512 fallback labelled main-8GB limit, not 1920. Gate rep15 >=0.5095, edge >=80% of 0.3032, disp50 no decline vs 0.3752; fusion>remove and >far-shuffle required per branch. Next after C: B parallel (same ego-separate + raw+geometry + adapter-delivery design).

## 층 주입 on/off 비교 원칙 (Lee 2027-01-01 08:10 KST)
- 생성 실험마다 층 주입(layer injection)을 한 팔과 하지 않은 팔을 모두 실험한다.
- 실행 중인 팔은 중단하지 않고 다음 팔부터 적용한다.
- 같은 조건에서 층 주입 on/off만 바꿔 비교하고, 대표15/표시50, 게이트, remove/far-shuffle 입력 사용 증거, 사진/동영상을 함께 보고한다.

## F2 부품 재실험 큐 뒤 (Lee 지시 2027-01-01 10:33 KST)
- F2 기존하려던 실험(F2 adapter/redo, 층 주입 ON/OFF 둘 다)을 먼저 한다.
- 그 다음 register token(DriveWeave: 카메라×시간 register 동기화) + 조건 분리 주입(WanDrive: 조건별 전용 인코더, 구조화 제어는 중간 블록 주입) 두 부품을 고려해서 F2 실험을 한 번 다시 돌린다.
- 대조: 부품 없음 vs register만 vs 조건분리만 vs 둘 다, 층 주입 ON/OFF 둘 다, register/조건별 remove/far-shuffle, fusion>remove이고 fusion>far-shuffle일 때만 입력 사용 증거.
- 이전 생성 화면은 ego warp+노이즈로 생성기 시작점에만, 어댑터 아님. raw+geometry 두 branch, geometry 진단 통과 조합, ego 따로 합성.

## 심층 리서치 보강·추가 대안 큐 맨 뒤 추가 (Lee 지시 2027-01-01 10:46 KST)
기존 큐 항목을 먼저 끝낸 뒤 아래 순서로 하나씩 실행한다. 전체 우선순위 번호를 함께 적는다.
공통 조건: pose branch를 raw/geometry와 별도로 추가(ego·카메라 자세, yaw sin/cos, ego-motion 변화, 전역 token, pose remove/far-shuffle/자세 교란 대조), 관측 영역 고정, 구멍·경계만 생성, 조건별 통로 분리(geometry dense residual / raw local·register / pose global / 이전 화면은 생성기 시작점만 / 진단 semantic·map·waypoint·instance·actor box는 진단 arm 전용), 층 주입 ON/OFF 둘 다, branch별 remove/far-shuffle, fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거, 게이트 ΔSSIM ≥ +0.01·edge retention ≥ 80%·표시50 하락 없음, 대표15/표시50·구멍/경계 영역 지표·사진/동영상 보고, 해상도 축별 표기(native 1920 아니면 명시), 서브는 VRAM 30% 규칙·free<6GiB guard, 다른 사용자 작업 금지.
메인 규칙: B/C/E ego Model3 따로 렌더링·주변만 생성. 생성 해상도를 줄여야 하는 항목은 메인에서 하지 않고 서브로 넘긴다. B/C/E는 생성 768 먼저, 측정된 실패 시에만 512 fallback 표기.

### [우선순위 4-F2] F2 보강
- prev dropout 강화, 이전 화면은 ego warp+노이즈로 생성기 시작점만, hole loss weight, Self-Forcing 자기 생성 rollout 학습, register token+조건 분리 부품 재실험과 연결하되 팔 분리.
- 대조: prev remove/far-shuffle/nowarp, 부품 없음/register만/조건분리만/둘 다, 층 주입 ON/OFF.

### [우선순위 9] Z안 Spatial FiLM/adaLN
- 위치별 scale/shift/gate로 정렬 조건을 건다. 같은 인코더로 cross-attention vs additive(Y) vs FiLM(Z) 비교가 목적이라 인코더·데이터·스텝을 맞춘다.
- 메인 8GB에서 생성 해상도 축소가 필요해지면 중단하고 서브로 재배정한다(축소한 채 메인 실행 금지).

### [우선순위 14] B/C/E 보강
- B: ControlNet식 additive + Q LoRA. C: hard negative / tau sweep. E/E2: asymmetric branch dropout + gate/RMS logging + 작은 양수 gate init arm.
- ego 따로 합성 유지, geometry 진단 통과 조합(base RGB+xy+LayerNorm+centering+far-scene InfoNCE 0.5만, aux 복원 손실 없음) 적용 여부와 본학습 전 진단(cosine/gradient/entropy/overfit)을 기록.


## B 병렬 재실험 시작 (2027-01-01 KST, C 위치손실 완료 후 메인 큐 다음)
- 설계: raw(어안 RGB DINOv2+CNN)+geometry(출력 정렬 base RGB latent+관측/구멍 마스크)+pose branch 별도(전역 token, ego/카메라 yaw sin/cos, ego-motion, pose remove/far-shuffle/자세교란+30deg 대조), Spatial Adapter, patch xy/camera ray/카메라 위치·yaw sin/cos/시간/modality, geometry 진단 통과 조합(base RGB+xy+LayerNorm+centering+far-scene InfoNCE0.5만, aux 없음), 관측 고정·구멍/경계만 생성, 조건별 통로 분리(pose 임베딩을 raw/geometry 토큰에 섞지 않음), ego Model3 따로 합성 주변만 생성, 층 주입 ON/OFF 둘 다, branch dropout 0.25, far-shuffle, hidden 대비 주입 RMS 기록, 본학습 전 cosine/branch gradient/attention entropy/8장면 overfit 진단.
- 생성 768 먼저, 측정 OOM/실패 시에만 512 fallback 라벨, 1920 아님 명시(main 8GB labelled limit). 게이트 대표15 ΔSSIM>=+0.01(기준 0.4995→0.5095), edge>=80%(0.3032의 80%=0.2426), 표시50 하락 없음(>=0.3752), fusion>remove이고 fusion>far-shuffle일 때만 입력 증거.
- 코드 ~/carla-work/b_parallel_experiment.py sha256 bd8598df6736c38fd9b61bae0893e7941aaa0294e7dafd6e784a3af887adab09 (C c_posloss_ego_experiment.py 최소 수정), 러너 ~/carla-work/run_b_parallel_20270101.sh sha256 40528295c2843520648851d493a47d0ca37cefb85da382b6c360feba03680c63, 출력 /mnt/data/b-parallel-20270101/.

## F3안 추가 (Lee 지시 2027-01-01 11:04 KST)
### F3안 — F2 + 미관측 분리 · 정보 많이 입력 (T2/O3/G3와 같은 기반)
- 바탕은 F2: 이전 생성 화면 ego-motion warp + 현재 geometry. 여기에 미관측 분리를 적용한다 — 관측/구멍 마스크로 나눠 관측 영역은 고정 복사, 미관측 구멍+경계 띠만 생성기가 채운다. ego Model3 따로 합성.
- 정보 많이 입력, 조건별 전용 통로: geometry branch(출력 정렬 깊이 투영 RGB+관측/구멍 마스크+거리, xy·LayerNorm·centering, geometry 진단 통과 조합: base RGB+far-scene InfoNCE 0.5만, aux 복원 손실 없음) → dense residual; raw 어안 RGB → 전용 인코더(DINOv2+RGB CNN) local/register; 시맨틱 진단(어디에 무엇이 있나) → 전용 인코더 dense, ★ 진단 arm 전용이라 본선 채택 근거 아님; 시간(프레임 시각·Δt·ego-motion)·pose(카메라 자세·yaw sin/cos·ray) → 전역 token 별도 branch.
- 이전 생성 화면은 ego warp+노이즈로 생성기 시작점만, adapter로 넣지 않는다. 층 주입 ON/OFF 둘 다 비교.
- 대조: geometry만 / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란, prev remove/shuffle/nowarp, 층 주입 ON vs OFF.
- 판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 게이트 F2 대표15 0.6227+0.01, edge retention ≥ 80%, 표시50 하락 없음. 구멍·경계 영역 SSIM/edge 따로 보고, 대표15/표시50·사진/동영상 보고.
- 메인 규칙: 생성 768 먼저, 측정된 실패(OOM 등) 시에만 512 fallback 표기, native 1920 아니면 명시. 생성 해상도를 줄여야만 가능해지면 서브 재배정 검토.
- 위치: 메인 큐 맨 뒤 (기존 F2 adapter/redo/부품 재실험·F2 보강·Z·B/C/E 보강 뒤). 기존 항목 중단·순서 변경 없음.
- 설계 그림/보고서: workspace/projects/reality-view-carla/results/2027-01-01_f3_alternative/


## B2·C2·E3안 추가 (Lee 지시 2027-01-01 11:08 KST)
### B2안 — B + 미관측 분리 · 정보 많이 입력
- 바탕은 B: 어안 4장+깊이 센서를 BEV/윤곽으로 렌더해 ControlNet이 읽고 SDXL이 생성. 여기에 미관측 분리 적용 — 관측/구멍 마스크로 나눠 관측 영역은 고정 복사, 미관측 구멍+경계 띠만 생성. ego Model3 따로 합성, 주변만 생성.
- 게이트: B 최고 대표15 0.4676+0.01, edge retention ≥ 80%, 표시50 하락 없음.
### C2안 — C + 미관측 분리 · 정보 많이 입력
- 바탕은 C 위치손실 구조(SDXL, ego 따로 합성, 주변만 생성, 대표15 0.5489). 미관측 분리 적용 — 관측 고정 복사, 구멍+경계 띠만 생성.
- 게이트: C 대표15 0.5489+0.01, edge retention ≥ 80%, 표시50 하락 없음.
### E3안 — E/E2 + 미관측 분리 · 정보 많이 입력 (E2 이름 충돌 회피)
- E2는 이미 이전 생성 화면 재투입 안(대표15 0.5662)으로 존재하므로, 미관측 분리판은 E3로 구분한다. 바탕은 E 병렬+이전 화면 warp+노이즈(생성기 시작점만, adapter 아님). 미관측 분리 적용 — 관측 고정 복사, 구멍+경계 띠만 생성, ego Model3 따로 합성.
- 게이트: E2 대표15 0.5662+0.01, edge retention ≥ 80%, 표시50 하락 없음.
### B2·C2·E3 공통 조건
- 정보 많이 입력, 조건별 전용 통로: geometry branch(출력 정렬 깊이 투영 RGB+관측/구멍 마스크+거리, xy·LayerNorm·centering, geometry 진단 통과 조합: base RGB+far-scene InfoNCE 0.5만, aux 복원 손실 없음) → dense residual; raw 어안 RGB → 전용 인코더(DINOv2+RGB CNN) local/register; 시맨틱 진단(어디에 무엇이 있나) → 전용 인코더 dense, ★ 진단 arm 전용이라 본선 채택 근거 아님; 시간(프레임 시각·Δt·ego-motion)·pose(카메라 자세·yaw sin/cos·ray) → 전역 token 별도 branch.
- 층 주입 ON/OFF 둘 다 비교. 대조: geometry만 / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란, 관측 고정 ON/OFF, E3는 prev remove/shuffle/nowarp 추가.
- 판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 구멍·경계 영역 SSIM/edge 따로 보고, 대표15/표시50·사진/동영상 보고.
- 메인 규칙: 생성 768 먼저, 측정된 실패(OOM 등) 시에만 512 fallback 표기, native 1920 아니면 명시. 생성 해상도를 줄여야만 가능해지면 서브 재배정 검토.
- 위치: 메인 큐 맨 뒤 (기존 항목들 뒤, F3 뒤). 순서 B2 → C2 → E3. 기존 항목 중단·순서 변경 없음.
- 설계 그림/보고서: workspace/projects/reality-view-carla/results/2027-01-01_b2_c2_e3_alternative/


## B·C·E 공통 규칙 재확인 (Lee 지시 2027-01-01 11:15 KST)
- B, C, E 관련 실험(B/C/E, B2/C2/E3, B 병렬·redo, C/E three-axis, E2 등)은 ego 차를 따로 렌더링해 합성하고, 생성기는 주변만 만든다. ego 영역은 생성·학습 대상에서 제외한다.
- 관측 영역(카메라+깊이로 실제로 본 영역)은 고정 합성한다. 생성기는 관측 영역을 다시 만들지 않고, 미관측 구멍+경계 띠만 채운다. 관측 고정 ON/OFF 대조와 구멍·경계 지표 분리 보고를 유지한다.
- 근거: 마지막 C 위치손실 재실험(대표15 0.5489)이 좋아진 사유로 ego 따로 합성과 관측 영역 고정 합성이 지목됨. 단, 입력 사용 증거는 fusion > remove 이고 fusion > far-shuffle일 때만 인정한다.


## C2안 메인 큐 맨 앞 이동 (Lee 지시 2027-01-01 11:18 KST)
- 실행 중인 B 병렬 재실험은 중단하지 않는다. B 병렬이 끝나면(완료·측정된 실패·Lee 중단) 대기 큐에서 C2안(C + 미관측 분리 · 정보 많이 입력)이 가장 먼저 실행된다.
- 이 항목은 위 B2·C2·E3 추가 절의 "위치: 메인 큐 맨 뒤, 순서 B2 → C2 → E3"를 C2에 대해서만 대체한다. C2 설계·공통 조건(관측 고정 복사, 구멍+경계 띠만 생성, ego Model3 따로 합성·주변만 생성, geometry dense residual, raw 어안 전용 인코더, 시맨틱 진단 전용 인코더는 진단 arm 전용, 시간·pose 전역 token 별도 branch, 층 주입 ON/OFF 둘 다, branch별 remove·far-shuffle, fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거, 게이트 C 대표15 0.5489+0.01·edge retention ≥ 80%·표시50 하락 없음, 생성 768 먼저·측정 실패 시에만 512 fallback 표기)은 그대로 유지한다.
- C2 이후 순서: F2 adapter → F2 redo → B redo → C three-axis → E three-axis → F2 generation resolution → F2 부품 재실험 → F2 보강 → Z안 → B/C/E 보강 → F3안 → B2안 → E3안. 기존 항목 삭제 없음.


## 조건 토큰 붕괴 방지 공통 규칙 (Lee 지시 2027-01-01 11:53 KST)

Lee 지시: 조건 토큰 붕괴 방지를 고려해서 앞으로 모든 실험을 한다. 실행 중인 팔은 중단하지 않고 다음 팔부터 적용한다.

배경: O2 FLUX 병렬(geometry cosine 1.0)과 V2 raw+geometry(geometry cosine 0.99917, pose cosine 0.99985, geometry/pose gradient가 raw의 약 1/17)에서 조건 토큰 구분이 붕괴해, 맞는 조건과 먼 장면 조건이 거의 같아졌고 remove/far-shuffle = fusion으로 입력 사용 증거가 없었다. 고치기로 한 보강이 반영된 실험에서도 발생했으므로, 구현이 실제로 토큰 구분을 살리는지 본학습 전에 반드시 확인한다.

필수 적용:
1. geometry 진단 통과 조합을 그대로 적용한다: base RGB 포함 + xy embedding + LayerNorm + token centering + far-scene InfoNCE 0.5만, geometry aux 재구성 손실 제외.
2. centering 적용 순서·범위를 구현에서 직접 확인한다. V2 중복 구현에서 geometry cosine 0.79176이 나온 사례가 있어, centering/LayerNorm/xy embedding 순서 차이가 붕괴 원인이 될 수 있다. 순서가 다르면 통과 조합 순서로 맞추고 재측정한다.
3. 본학습 전 진단을 모든 branch(raw/geometry/pose/시간/진단)에 대해 측정·기록한다: correct vs far-shuffle cosine, branch gradient 비율(주손실 기준), attention entropy, 8장면 overfit probe, far-shuffle gap.
   - 통과 기준(진단 기준, Lee 게이트 아님): cosine ≤ 0.95, branch gradient 비율 0.2~5.0, attention entropy 정규화 ≤ 0.95, overfit 손실 감소 ≥ 30%, far-shuffle gap ≥ 0.005 L1.
   - cosine이 0.99 이상이거나 gradient 비율이 기준 밖이면 그대로 본학습에 들어가지 않는다. centering 순서, xy embedding 위치, token 정규화, InfoNCE 적용 범위를 고쳐 토큰 구분을 살린 뒤 재측정하고, 그래도 안 되면 그 사실을 결과에 명시하고 진행 여부를 판단한다.
4. 모든 토큰에 위치 정보를 넣는다: patch xy, camera ray, 카메라 위치·자세, yaw sin/cos, 시간, modality embedding. geometry는 출력 화면(또는 아틀라스)에 정렬해 투영한다.
5. branch dropout과 far-shuffle hard-negative 대조를 유지하고, 주입 RMS/hidden RMS 비율을 층별로 기록한다. InfoNCE 가중치를 올릴 때는 장면 정체성만 배우지 않도록 branch gradient를 계속 기록한다.
6. 최종 판정은 변하지 않는다: fusion이 remove와 far-shuffle을 모두 이길 때만 입력 사용 증거로 인정한다. 게이트는 대표15 ΔSSIM ≥ +0.01, 엣지 유지 80%, 표시50 하락 없음.
7. base RGB가 없거나 비중이 낮은 안(X/X2 등)과 출력 정렬 조건이 바뀌는 안은 진단 통과 조합을 그대로 가정하지 말고 본학습 전 진단을 그 조건에서 재측정한다.


## 공통 보고 규칙: 결과가 안 좋으면 무엇이 필요한지 함께 알려주기 (Lee 지시 2027-01-01 12:10 KST)
- 결과가 안 좋으면(게이트 미달, 입력 사용 증거 없음, 점수 하락, 붕괴 등) 점수·사진·영상만 보고하지 않는다.
- 반드시 함께 보고한다: (1) 왜 안 되었는지와 그 증거(진단값, remove/far-shuffle 대조, 층 주입 ON/OFF 차이 등), (2) 무엇이 필요한지 - 부족한 정보/입력, 구조 수정, 토큰 붕괴 방지·centering 확인, 데이터·해상도·학습량, 진단 추가 중 무엇이 병목인지 구분해서 명시, (3) 다음 조치 후보를 기대 효과 순으로, (4) 내 최종 의견(계속/보강/보류/종료 중 무엇이 맞는지와 이유).
- 각 큐 항목이 끝날 때마다 그 항목 단위로 즉시 보고하며, 전체 큐가 끝날 때까지 모아두지 않는다.
- 실행 중인 팔은 중단하지 않고, 다음 항목 보고부터 적용한다.

## 공통 규칙: 시맨틱·인스턴스·actor box 3종 동시 포함 (Lee 지시 2027-01-01 12:16 KST)
- 앞으로 실험에는 시맨틱, 인스턴스, actor box 세 가지를 모두 포함한다. 하나만 넣고 나머지를 빠뜨린 팔은 3종 포함 판정으로 쓰지 않는다.
- 세 입력은 한 채널로 섞어 붙이지 않고 각각 전용 인코더/branch로 분리한다: 시맨틱=픽셀 종류·위치, 인스턴스=개별 물체 ID·경계, actor box=개체 3D 상자 위치·크기·방향·속도.
- 조건별 remove/far-shuffle/perturbation 대조를 두고, fusion이 remove와 far-shuffle을 모두 이길 때만 해당 입력 사용 증거로 인정한다. 세 조건 동시 제거/섞기 대조도 함께 둔다.
- 세 입력은 CARLA 진단 정보이므로 진단 arm 전용이며 본선 채택 근거로 쓰지 않는다. 본선 RGB+깊이 판정은 진단 제외 팔과 분리해 보고한다.
- 실행 중인 팔은 중단하지 않고 다음 팔/다음 항목부터 적용한다. 캐시가 없으면 부분·대체 데이터로 실행하지 말고 막힘으로 기록한다.
- 기존 공통 원칙 유지: 관측 고정·구멍/경계만 생성, pose branch 분리, 조건 채널 분리, 생성 있으면 층 주입 ON/OFF, 토큰 붕괴 방지 진단, 게이트 ΔSSIM ≥ +0.01·엣지 유지 ≥80%·표시50 하락 없음, 결과가 안 좋으면 왜 안 됐는지와 무엇이 필요한지 함께 보고.

---
## 단기 목표: 관측/미관측 분리 + 미관측은 시맨틱·인스턴스·actor box로 생성 (Lee 지시 2027-01-01 12:18 KST)

- 단기 목표는 보이는 곳(관측 영역)과 안 보이는 곳(미관측 영역)을 분리하는 것이다.
- 보이는 곳은 카메라+깊이로 실제로 본 영역이므로 고정 복사하고, 생성기가 건드리지 않는다. ego Model3는 따로 렌더링해 합성한다.
- 안 보이는 곳(hole+boundary 띠)만 생성한다. 미관측 생성에는 진단 입력 중 필수 3종을 모두 쓴다: ① 시맨틱(픽셀마다 종류·위치: 도로/차선/차량/보행자/구조물/식생/하늘 등), ② 인스턴스(개별 물체 ID·경계, 붙은 물체 구분), ③ actor box(개체별 3D 상자 위치·크기·방향·속도).
- 세 입력은 한 채널로 섞어 붙이지 않고 각각 전용 인코더/branch로 분리해 조건 채널을 나눈다. raw/geometry/pose 등 기존 branch와도 채널을 분리한다.
- 판정: 조건별 remove/far-shuffle/perturbation 대조와 세 조건 동시 제거/섞기 대조를 두고, fusion이 remove와 far-shuffle을 모두 이길 때만 해당 입력 사용 증거로 인정한다. 전체 대표15/표시50과 별도로 hole/boundary SSIM·엣지를 보고한다.
- 경계: 시맨틱·인스턴스·actor box는 CARLA 진단 정보이므로 진단 arm 전용이며 본선 채택 근거로 쓰지 않는다. 본선 RGB+깊이 판정은 진단 제외 팔과 분리해 보고한다. 캐시가 없으면 부분·대체 데이터로 실행하지 말고 막힘으로 기록한다.
- 기존 공통 원칙 유지: 생성 있으면 층 주입 ON/OFF 둘 다, 토큰 붕괴 방지 본학습 전 진단(cosine/gradient/entropy/overfit/far-shuffle gap), 게이트 ΔSSIM ≥ +0.01·엣지 유지 ≥80%·표시50 하락 없음, 결과가 안 좋으면 왜 안 됐는지와 무엇이 필요한지(예: 시맨틱·진단 입력을 어디에 추가하면 좋아질 수 있는지) 함께 보고.
- 실행 중인 팔은 중단하지 않고, 다음 팔/다음 항목부터 적용한다.

## 실험 교훈 점검 체크리스트 적용 (Lee 지시 2027-01-01 13:50 KST)
- 실행 중인 팔은 중단하지 않고 다음 실험/다음 팔부터 적용한다. 전체 체크리스트: workspace/projects/reality-view-carla/results/2027-01-01_experiment_lessons_checklist/checklist.md
- 본학습 전 진단: branch별 correct vs far-shuffle cosine, gradient 비율, attention entropy, 8장면 overfit, far-shuffle gap 측정. cosine>=0.99 또는 gradient 기준(0.2~5.0) 밖이면 본학습 금지하고 원인 수정 후 재측정. 기준 미달 진행 시 기록.
- centering 순서: 내용 토큰만 LayerNorm->centering->xy, 임베딩 재추가 금지, cosine 임베딩 전/후 기록. dense FiLM centering과 혼동 금지(Q15 centered 하락).
- geometry 인코더: base RGB 채널 zero-init/무시 점검, 학습된 인코더 재사용 시 cosine 먼저 측정, 붕괴 시 geometry/depth만 재초기화(V 재실험 cosine 0.99913->0.68902).
- 입력 사용 증거: fusion>remove 이고 fusion>far-shuffle일 때만 인정. branch별/전체 remove·far-shuffle·perturbation + counterfactual(correct/remove/hardshuffle/farshuffle) 보고.
- 관측 고정 복사, 미관측 hole+boundary만 생성, ego Model3 따로 합성, hole/boundary 지표 별도 보고.
- 층 주입 ON/OFF 둘 다, branch dropout 기록, 주입 RMS/hidden RMS 층별 기록.
- 대조 손실: nocontrast 기준 팔 분리(Q14 nocontrast 최고), 가중 증가 시 branch gradient 기록.
- attention entropy 정규화 >0.95면 균일 점검, 국소 attention/온도/FiLM 단순화 ablation 팔.
- 시맨틱 구멍 안쪽 비어 있음 전제, semantic_completed+불확실성 마스크를 원본과 비교.
- 진단 3종(시맨틱·인스턴스·actor box) 전용 branch 분리, 캐시 정렬(ego pose/timestamp) 검증 전 부분·대체 실행 금지, 진단 arm 전용·본선 분리.
- 해상도 축별 표기, native 1920 여부 명시, 제한 시 측정 후 라벨 우회.
- 게이트 대표15 +0.01·edge 80%·표시50 하락 없음·사진 확인. 나쁜 결과는 왜 미달인지, 무엇이 필요한지, 다음 후보 기대 효과 순, 최종 의견 함께 보고.
- 사진/동영상 육안 확인, GT|결과, H.264 1024x288 yuv420p 10fps, 파일 서로 다른지 검증.
- 중복 실행 방지: 시작 전 프로세스·큐 기록 직접 확인, VRAM 30% 규칙, 다른 사용자 무간섭.

## 메인 actor box 전용 수집 (Lee 지시 2027-01-01 15:11 KST)
- B OFF 완료(15:04) 후 메인 idle 구간에 actor box 메타데이터만 수집, C2안은 수집 뒤 순서 유지. 인스턴스 센서 없음, READY_3DIAG_ALIGNED 표식 금지.
- spec 8런 1221프레임, synchronous fixed_delta 0.05, TM8000 seed, traffic_radius150, pedestrians0, ego model3 기본 autopilot, 더미+warmup 42 tick 센서 없이 재현. 카메라 조건 provenance 기록.
- 정렬 검증 거리 max<=0.05m/yaw<=0.1도/누락0 통과 시에만 서브2 q15_3diag_aligned/actor_box_data 복사.

## C2안 실행 시작 (2027-01-01 15:37 KST, 메인 큐 맨 앞)
- 전제 정정: 지시 시점 idle/GPU free 7519MiB였으나 시작 전 직접 확인(15:34~15:37) 시 actor-box semantic probe(run_actor_probe_semantic.sh, collect_semantic_actor.py 110프레임)가 CARLA를 재기동해 GPU를 점유 중이었다. 중복·충돌 방지를 위해 C2 러너는 idle(CARLA 없음+실험 python 없음+GPU free>=7000MiB) 확인 전까지 대기 후 자동 시작하도록 띄웠고, 수집 프로세스는 건드리지 않았다. 러너 PID 3158541, 로그 /mnt/data/c2-20270101/queue_c2.log, 출력 /mnt/data/c2-20270101/.
- 설계: C 위치손실 구조(SDXL, 대표15 0.5489) 바탕 + 미관측 분리. 관측 고정 복사·구멍+경계 띠만 생성(residual hole/boundary gating+alpha 합성), ego Model3 따로 합성·주변만 생성(ego latent 손실 0), 위치손실 (1+18*lane+9*canny, sem_tag 없으면 canny만) x hole/boundary 가중.
- 조건별 전용 통로: geometry dense residual(출력 정렬 깊이 투영 RGB latent+관측/구멍 마스크+높이+거리 logrange+canny, 내용 토큰 LayerNorm->centering->xy, base RGB+far-scene InfoNCE 0.5만, aux 없음), raw 어안 전용 인코더(DINOv2+RGB CNN), 시간(Δt·ego-motion)·pose(카메라 yaw sin/cos·위치) 전역 token 별도 branch, 전 branch 토큰 centering+LayerNorm(토큰 붕괴 방지).
- 시맨틱·인스턴스·actor box 진단 arm 전용: 이 데이터셋 정렬 캐시(semantic/instance/actor_box) 없어 진단 arm은 BLOCKED로 기록하고 부분·대체 실행하지 않음. 본선 C2 판정과 분리.
- 층 주입 ON/OFF 둘 다(각 2424스텝), 대조 branch별(raw/geometry/pose/all) remove·far-shuffle, pose 교란(+30deg), 관측 고정 ON/OFF(nofix), fusion seed0/1, 표시50, hole/boundary/observed MAE·raw 생성본 SSIM 분리 보고.
- 토큰 붕괴 본학습 전 진단: branch 토큰 correct vs far-shuffle cosine(centering 전/후), adapter 출력 cosine, branch gradient·비율, attention entropy(정규화), 8장면 overfit probe, far-shuffle gap. branch 토큰 cosine(centering 후)>=0.99면 본학습 금지(exit44, fallback 없음). 교훈 체크리스트 적용.
- 게이트: 대표15 >=0.5589(C 0.5489+0.01), edge retention>=80%, 표시50 하락 없음. 입력 사용 증거는 fusion>remove 이고 fusion>far-shuffle일 때만.
- 생성 768 먼저, smoke 측정 실패(code42) 시에만 512 fallback 표기, native 1920 아님(메인 8GB 제한 명시).
- 코드 ~/carla-work/c2_experiment.py sha256 1bcf03bc9bee546337f796de83d3ad1e9474232b37e6b90c13dc48b058e8d239 (b_parallel_experiment.py에서 patch_c2.py로 생성), 러너 ~/carla-work/run_c2_20270101.sh sha256 c8b20ecc1afdd1d12bce1fb1cca778297c7a38198fdf14c1d5fb6e48bbf0a668, 중복 방지 flock.

## B2안 게이트 갱신 (2027-01-01 15:40 KST)
- B 병렬 OFF 대표15 0.5598/표시50 0.5854가 B 새 최고이므로, B2안 게이트를 옛 B 최고 0.4676+0.01에서 0.5598+0.01=0.5698로 갱신한다. edge retention ≥ 80%, 표시50 하락 없음 조건은 유지한다.
- B2 조건에 raw 생성본 기준 평가를 명시한다: feather 합성본 점수만이 아니라 합성 전 raw 생성본 대표15/표시50과 hole/boundary 지표를 함께 보고해, 합성이 adapter 효과를 희석하는지 분리 판정한다.

## 실험 교훈 원장 누적 규칙 (Lee 지시 2027-01-01 15:42 KST)
- 각 실험 종료 시 교훈 원장(workspace/projects/reality-view-carla/results/2027-01-01_experiment_lessons_checklist/lessons_ledger.md)에 누적 기록한다. 항목: 실험/서버/조건, 점수·게이트, 입력 사용 증거(remove/far-shuffle), 토큰 진단(cosine/gradient/entropy/overfit/gap), 왜 미달/통과인지 증거, 무엇이 필요한지, 다음 실험에 적용한 조치와 그 결과(해결/미해결), 남은 구멍 후보 순위.
- 다음 실험 시작 전 원장에서 관련 구멍을 점검 체크포인트로 적용하고, 종료 시 조치 효과를 원장에 되먹임한다.
- 같은 구멍이 반복되면 구조 문제로 승격해 보고한다. 실행 중인 팔은 중단하지 않는다.

## B 재실험 취소 (Lee 지시 2027-01-01 15:45 KST)
- 메인 큐의 B 재실험(B redo) 항목을 취소한다. 실행하지 않는다.
- 이유: B 병렬 ON/OFF 판정 완료(ON 대표15 0.5521/표시50 0.5823, OFF 0.5598/0.5854, edge 게이트 미달, 입력 사용 증거 없음). 같은 구조 반복 시 토큰 붕괴(cosine raw 0.9989/geometry 0.9993/pose 1.0)와 adapter 미반영 재현 가능성이 크다.
- 구멍을 메운 B2안(미관측 분리, geometry dense residual, 토큰 붕괴 진단, raw 생성본 평가, 게이트 0.5698)이 큐에 있으므로 B 계열은 B2로 이어간다.
- B2안과 B/C/E 보강 항목은 유지한다. C2 실행을 방해하지 않는다.
- 정정/진행 (2027-01-01 15:59 KST): 러너 최종 PID 3164781(15:51:45 재시작), 코드 sha256 84e0761fb01e330c4dbb41fa2c3eb15e92038c27e833d5450536cf31ee37dc2b, 러너 sha256 ad48d6b52eab2bddfdccea52a7979c34bc89dfef107497fb4daec424413b4de6. 본학습 전 진단 통과(15:51:17, 15:54:30 재확인): branch 토큰 cosine centering 후 raw 0.9257/geometry 0.2681(전 0.8638)/pose 0.9548, 전부 <0.99. 기록 미달: pose gradient 비율 0.0039, attention entropy 정규화 0.9963, far-shuffle gap 0.004191. 시맨틱 진단 arm BLOCKED(exit3) 기록 완료.
- smoke768 OOM(15:51:26)은 768 자체 실패가 아니라 idle 확인 직후 CARLA 수집이 재기동(PID 3164304, 3.97GiB)해 충돌한 것. 512 fallback 판정으로 쓰지 않으며, 러너는 arm 시작 전 idle 재확인 후 768부터 다시 시도한다. 15:59 현재 수집 probe가 계속 GPU 점유 중이라 C2 러너는 idle 대기 중(자동 시작), 본학습 첫 스텝 미확인. 수집과 C2 우선순위 충돌은 부모 에이전트 조정 필요.
- 2027-01-01 16:00 Lee 지시로 actor box 수집 probe/전체 수집과 CARLA 중단, C2 시작. 센서 없음 수집 1221프레임 정렬 검증 실패(거리 max 469.7265m, yaw max 179.249도, 누락0), 서브2 복사 안 함, READY 표식 없음. 원본 센서 부착 probe는 정렬 통과(town10_disp max 7.45e-9m, town15_clear on-demand max 0.00084m)했으나 전체 수집은 C2 우선으로 중단. 부분 데이터 /mnt/data/actor-box-main-20270101/actor_box_data_v2 보존.

## actor box 정렬 수집 — 메인 큐 맨 마지막 (Lee 지시 2027-01-01 16:02 KST)
- 위치: 메인 큐 맨 마지막. C2 등 기존 큐 항목 뒤에 실행한다. 실행 중 C2를 방해하지 않는다.
- 방식: 원본 센서 부착 + sensor-on-demand + 이미지 미저장. 센서 없이 수집하면 ego 궤적이 어긋나 정렬 실패했으므로(거리 max 469.7m, yaw max 179.2도) 센서 부착 필수.
- 조건: 서브2 O2 캐시와 같은 8런 1221프레임, synchronous, fixed_delta 0.05, spawn/traffic seed/weather spec 그대로, 카메라 조건 fisheye10 surface 190도·RGB/GT 1920x1080 face768·인스턴스/시맨틱/깊이 960x540 provenance 기록.
- 검증: 전 프레임 ego 거리 max<=0.05m, yaw max<=0.1도, 누락 0 통과 시에만 서브2 q15_3diag_aligned/actor_box_data로 복사하고 파일 수·크기·체크섬 검증. READY_3DIAG_ALIGNED 표식은 인스턴스까지 있어야 하므로 두지 않는다.
- 예상 시간: 약 90분. 부분 데이터는 /mnt/data/actor-box-main-20270101/actor_box_data_v2에 보존됨.

## T 집중 방침 기록 (Lee 지시 2027-01-01 18:16 KST)
- 방침: T안(관측 아틀라스 고정, 대표15 0.7285)에 집중한다. 서브1에서 atlas range 완료 직후 T 보강 → T2를 앞당기고 G2/U/W/Y/AA/AD/G-T-G/G3/W2/U2/Y2는 뒤로 미룬다.
- 메인 큐 순서는 유지한다. 실행 중 C2와 기존 큐를 방해하지 않는다. actor box 정렬 수집은 맨 마지막 유지(진단 3종 캐시가 T 구멍 생성에 필요하므로 취소하지 않는다).

## 구멍 보간 제거 (Lee 지시 2027-01-01 19:58 KST)
- 다음 생성 실험부터 구멍 harmonic 보간 제거 팔을 따로 둔다: 구멍을 비워두고 생성만으로 채운다.
- 판정은 전체 SSIM이 아니라 구멍 L1과 remove/far-shuffle gap으로 한다. shortcut(관측 고정+보간) 지배를 줄인다.
- 실행 중 실험은 중단하지 않는다.

## C2 재실험 구멍 보간 제거 (Lee 지시 2027-01-01 20:01 KST, 맨 마지막 큐)
- 메인 맨 마지막 항목으로 C2 재실험을 등록한다. 단 actor box 정렬 수집이 맨 마지막 유지이므로 C2 재실험은 그 바로 앞에 둔다.
- 조건: 구멍 harmonic/feather shortcut 제거, 구멍 비움+생성만, 구멍 L1과 remove/far-shuffle gap으로 판정, dense residual, 토큰 붕괴 진단, 층 주입 ON/OFF, branch remove/far-shuffle/counterfactual, 관측 고정·ego 따로, raw 생성본 평가.

## C2 완료 + F2 adapter 시작 (2027-01-01 20:16 완료, 시작 기록)
- C2 ON 대표15 seed0 0.5529/seed1 0.5540, 표시50 0.5835; OFF seed0 0.5561/seed1 0.5560, 표시50 0.5846. 게이트 0.5589 미달, 입력 사용 증거 없음(shuffle_all ON 0.5528/OFF 0.5561).
- 다음 큐 F2 adapter contrastive를 구멍 보간 제거 조건으로 시작: geometry/base 입력의 구멍 픽셀 0으로 비움, 생성만으로 채움, 층 주입 ON/OFF 각 1500스텝, contrastive, prev_hint remove/shuffle 대조. 출력 /mnt/data/f2-adapter-nointerp-20270101, flock 중복 방지.
- F2 generation-resolution waiter(PID 2476322)는 SIGSTOP 상태 유지, 큐 건너뛰기 방지.

## F2 adapter 완료 + F2 redo 시작 (2027-01-01 21:00 완료, 2027-01-02 04:36 시작 기록)
- F2 adapter(구멍 보간 제거, 층 주입 ON/OFF 각 1500스텝) 완료: ON 대표15 0.6209/표시50 0.5868/edge 0.2126, OFF 0.6225/0.5864/0.2093. 게이트 대표15 0.6330·표시50 0.5883 미달(edge 유지율만 통과), control 0.6230보다 낮음, 채택 없음.
- 입력 사용 증거 없음: ON 표시50 fusion 0.5868 < remove 0.5873 < shuffle(+25프레임) 0.5877. OFF fusion=remove=shuffle 0.5864(구조상 어댑터 무효). 구멍 L1·토큰/adapter cosine·raw 평가 미측정. 보고 workspace/projects/reality-view-carla/results/2027-01-01_f2_adapter/report.md, 교훈 원장 누적 완료.
- 다음 큐 F2 redo 시작 2027-01-02 04:36:22 KST: 구멍 보간 제거 유지, 구멍 L1/gap 판정, dense residual(e1+e2)/공간 강제(xy+LayerNorm->centering->xy), 토큰 진단+adapter 출력 cosine 게이트(>=0.99 본학습 금지), 층 주입 ON/OFF 각 1500스텝, branch별(geometry/prev_hint/all) remove/far-shuffle/counterfactual, raw 생성본 평가 분리, branch dropout 0.25. 코드 ~/carla-work/f2_redo_experiment.py sha256 f4d9c6e2697b933b7ce829f325628017a30eed2e553a897e09038cc8587fdecf, 러너 ~/carla-work/run_f2_redo_20270102.sh sha256 a9c329d017930d98d4018450e918ce2bb9e1a50cb0f50e8bb23f174ca8ac67d8, 출력 /mnt/data/f2-redo-20270102, flock 중복 방지, 러너 PID 3409141.
- F2 redo ON 본학습 전 진단 통과: cosine post geometry 0.89814/prev_hint 0.62686, adapter fused 0.77217, branch gradient 비율 0.5241/0.96401, far-shuffle 구멍 gap 0.03717, 8장면 overfit 감소 80.94%, entropy proxy 0.99899(attention 모듈 없음, proxy 표기).
- F2 generation-resolution waiter(PID 2476322)는 SIGSTOP(T) 상태 유지 확인, 큐 건너뛰기 방지. 이후 순서 기존 큐 유지(F2 부품 재실험·F2 보강·Z·B/C/E 보강·F3·B2·E3 등), 항목 삭제 없음.

## F2 redo 완료 + C three-axis 시작 (2027-01-02 05:11 KST 시작 기록)
- F2 redo 완료 2027-01-02 04:57:28 KST (ON 04:36:22~04:47:20, OFF 04:47:20~04:57:28, 둘 다 exit0). 출력 /mnt/data/f2-redo-20270102, 큐 로그 queue_f2_redo.log. 이후 GPU idle(320MiB, 0%) 직접 확인.
- 메인 큐 순서 유지: C2→F2 adapter→F2 redo(완료)→B redo(취소, 실행 안 함)→C three-axis(시작)→E three-axis→F2 generation resolution→F2 parts→F2 보강→Z→B/C/E 보강→F3→B2→E3, actor box 수집 맨 마지막. F2 generation-resolution waiter PID 2476322 SIGSTOP(T) 유지 확인, 건너뛰기 방지.
- C three-axis 시작 2027-01-02 05:11:24 KST, 러너 PID 3422575 (~/carla-work/run_c_three_axis_20270102.sh sha256 122347beae1846081d4cac3c47fb60eedb32ae93278b4279bdd88f7869e6d815), ON 본학습 PID 3423029, 출력 /mnt/data/c-three-axis-20270102, 큐 로그 queue_c_three_axis.log, flock 중복 방지. 코드 ~/carla-work/c_three_axis_experiment.py sha256 4c0aace6bbef2de171cfd31e0b4fcc0f0c7eaa7d5c88e8a31d0fcb57d3b1018d (ceff_contrastive_experiment.py 원본 무변경 복사 패치).
- 설계: dedicated encoder(base68/extra8 분리) + contrastive margin0.01 weight1.0(far-shuffle=다른 run 장면) + hard-scene oversampling + extra_scale 0.5/1.0/1.5 sweep(ON eval15 seed0) + seed0/1·disp50 + remove(zero_extra/zero_base)·far-shuffle(shuffle_extra/shuffle_base) controls + 층 주입 ON/OFF 각 2424스텝(OFF는 잔차 전부 0이라 controls/sweep 구조상 동일해 생략 기록). smoke(3스텝+2장 평가) 통과 후 본학습.
- 최신 규칙 적용: 구멍 보간 제거 팔(관측가중치 w<0.05 구멍 안 특징/높이/거리/canny/시맨틱0-3/라이다 조건 zeroing, 가중치·시맨틱유효·웨이포인트 유지), branch dropout base/extra 각 0.25(대조 쌍 동일 마스크), 본학습 전 진단+cosine>=0.99 본학습 금지(exit44), raw 생성본 평가(합성/feather 없음), 교훈 원장 체크포인트(측정 오류 감사 포함).
- ON 사전 진단 통과: cosine post-centering base -0.08157/extra -0.30677/fused -0.17858(pre 0.45838/0.52408/0.4885), branch gradient extra/base 1.129, entropy proxy 0.95155(기준 0.95 소폭 미달 기록), 8장면 overfit drop 6.36%(기준 30% 미달 기록, t/noise 고정 20스텝), far gap probe 0.00001(zero-head 초기화 구조상 당연, 미사용 증거 아님). 첫 스텝 증거: step 0/2424 corr100 0.3962 peak 5857MiB, train_log.jsonl step0 correct_mse 0.39617 hole_proxy_mse 0.38967.
- 미적용/한계 명시: C 구조에 화면 공간 hole mask·투영 캐시가 없어 화면 구멍 L1 측정 불가(대체값 금지), 판정은 remove/far-shuffle gap+조건 격자 구멍 proxy gap(w<0.05 가중 MSE)으로 분리 기록. 관측 고정 복사·ego Model3 분리 불가(전체 화면 생성 구조, ego는 생성 안에 포함). 해상도 생성 512x288/지표 768x432 기존 C 동일(native 1920 아님, 메인 8GB 제한). 진단 3종(시맨틱·인스턴스·actor box) 전용 branch 없음: extra8 시맨틱 BEV5+모의라이다2+웨이포인트1은 원래 C three-axis 설계 그대로이며 진단 arm 판정으로 쓰지 않는다.
- 시작 과정 정정 기록: 1차 시도(05:04:19, PID 3418949)는 진단 far 장면이 학습셋 밖 인덱스를 골라 KeyError로 실패, 2차(05:07:27, PID 3420809)는 진단에서 base 입력을 고정해 base cosine이 구조상 1.0이 되는 측정 오류로 cosine 게이트 exit44. 둘 다 본학습 전 중단이었고 측정 수정 후 3차 시작이 위 PID다. 토큰 붕괴로 기록하지 않는다.

## F2 injection RMS sweep/cap + prev_hint 분리 + geometry-only dense residual (Lee 지시 2027-01-02 05:16 KST, 메인 큐 맨 끝)
- 위치: 메인 큐 맨 끝 실험 항목. actor box 정렬 수집이 맨 마지막 유지이므로 이 항목은 그 바로 앞에 두고, 기존 맨 끝 실험인 C2 재실험(구멍 보간 제거) 뒤에 실행한다. 실행 중 C three-axis와 기존 큐를 방해하지 않는다.
- 배경: F2 redo 완료 2027-01-02 04:57 KST, ON 대표15 0.6207/표시50 0.5864, OFF 0.6222/0.5856, 게이트 대표15 0.6330·표시50 0.5883 미달, 입력 사용 증거 없음. dense residual injection RMS/hidden RMS e1 평균 2.22258로 주입이 너무 강했고 ON 구멍 L1이 OFF보다 나빴다. prev_hint는 remove/far-shuffle이 fusion보다 높아 오히려 해로웠고, geometry만 표시50·구멍 L1에서 작은 증거가 있었다. F2 대표 점수는 기존 control 0.6230 유지, 같은 구조 반복 보류.
- 조건 1 injection RMS sweep/cap: dense residual 주입 강도를 injection RMS/hidden RMS 비율 축으로 sweep하고 상한(cap)을 둔다. 팔마다 e1/e2 비율을 기록해 과주입(2.22 수준)이 재현되지 않게 하며, 비율별 구멍 L1·gap을 분리 보고한다.
- 조건 2 prev_hint 제거와 자기 롤아웃 학습 분리: prev_hint 제거 팔을 따로 두고, prev_hint를 쓰는 팔은 학습 힌트와 평가 롤아웃 힌트 분포 차이를 없애도록 자기 롤아웃(자기 생성 화면) 학습으로 분리한다. 두 팔을 섞어 판정하지 않는다.
- 조건 3 geometry-only dense residual: dense residual은 geometry branch만으로 확정하는 팔을 두고, prev_hint dense 주입과 분리해 geometry 증거만으로 판정한다.
- 공통 조건: 구멍 harmonic/feather 보간 제거, 구멍 비움+생성만, 관측 고정·ego 따로, 구멍 L1과 remove/far-shuffle gap으로 판정(전체 SSIM만으로 판정 금지), 층 주입 ON/OFF, branch별 remove/far-shuffle/counterfactual, raw 생성본 평가 분리, 토큰 진단+adapter 출력 cosine 게이트(>=0.99 본학습 금지), branch dropout, 교훈 원장 체크포인트 적용·종료 시 누적.
- 게이트: 대표15 0.6330(F2 대표 0.6230+0.01), 표시50 0.5883 하락 없음, edge retention >=80%. 입력 증거는 fusion이 remove와 far-shuffle 둘 다를 이길 때만 인정한다.

## C three-axis 다음 팔부터 base shortcut 제거 (Lee 지시 2027-01-02 05:47 KST)
- 실행 중 ON 팔은 중단하지 않음. 다음 팔을 shortcut 제거 팔로 교체: layer ON, base_scale 0.25(base 잔차 약화), hole_loss_weight 9.0(구멍 중심 손실, w=1+9*hole), 구멍 보간 제거 유지, remove/far-shuffle 대조 포함.
- OFF 팔은 잔차 0 구조라 base 약화가 무의미하므로 shortcut 팔 뒤에 그대로 유지해 층 주입 ON/OFF 대조 보존.
- 구현: c_three_axis_experiment.py --base-scale/--hole-loss-weight (기본값 1.0/0.0이라 ON 팔 무영향), watcher run_c_three_axis_shortcut_followup.sh가 ARM_DONE on 후 원래 러너를 멈추고 shortcut→off→summarize 실행.
- 판정: shortcut 팔 fusion이 remove/far-shuffle을 모두 이길 때만 입력 증거. 화면 구멍 L1은 C 구조상 측정 불가, 구멍 proxy gap 병기.

## 입력 통로 우선순위 조절 (Lee 지시 2027-01-02 11:04 KST, 메인)
- 실행 중 C three-axis(shortcut 제거 팔→OFF→summarize)는 중단하지 않는다. 새 실험을 시작하지 않는다.
- 남은 항목 새 순서(입력 통로 검증 우선): 1) F2 injection RMS sweep/cap + prev_hint 분리 + geometry-only dense residual 후속(진단 게이트·dense injection sweep·토큰 붕괴 방지 직접 검증) 2) E three-axis(전용 인코더·대조 손실 분리) 3) C2 재실험 구멍 보간 제거(dense residual·토큰 진단) 4) F2 부품(register token·조건 분리 주입) 5) F2 generation resolution(waiter SIGSTOP 유지, 재개 시 이 순서 확인 후 처리, 큐 건너뛰기 금지) 6) F2 보강 7) Z 8) B/C/E 보강 9) F3 10) B2 11) E3 12) actor-box 정렬 수집(맨 마지막 유지).
- 판정 공통: fusion>remove 이고 fusion>far-shuffle일 때만 입력 증거, 구멍 L1/gap 우선, 토큰·adapter 출력 cosine 게이트, injection RMS 기록.

## 큐 목록·히스토리 규칙 (2027-01-02 Lee 지시)
- 완료했거나 큐에서 뺀 항목은 실제 작업 큐에서는 빼서 실행하되, 목록에서 삭제하지 않는다.
- 목록/히스토리 큐에는 체크 표시(- [x])로 남기고 완료/제거 사유와 날짜를 적는다.
- 서버 상태 보드도 같은 방식이다: 완료/뺀 항목은 체크 표시로 히스토리에 남기고 목록에서 지우지 않는다.

### 히스토리 큐 (체크 표시로 보존)
- [x] (이후 완료/제거 항목을 여기에 체크 표시로 누적한다)
- [x] E three-axis done 2027-01-02 19:52 KST ON 0.4871/0.4875 disp50 0.4171 OFF 0.4823/0.4842 disp50 0.4125; C2 rerun started 19:59 runner 3748838 hole-zeroed nointerp

## 공간 채널 원칙 (2027-01-02 20:14 KST Lee 지시, 모든 실험 적용)

- 어댑터를 거쳐도 되나, 어댑터가 위치를 뭉개면 안 된다. 조건 입력은 생성기 층에 위치 지도 형태(공간 채널)로 직접 주입한다. 한 줄 요약/전역 토큰만으로 넣지 않는다.
- 진단3종(시맨틱=위치 지도, 인스턴스=객체 구분, actor box=객체 위치 상자)은 각각 전용 인코더를 거쳐 공간 채널로 주입한다. 채널 concat은 대조군으로만.
- FLUX/SDXL/MeanFlow 등 생성기는 지름길이 있으면 조건을 무시하므로, 관측 고정·구멍+경계만 생성·자차 분리·보간/feather 제거와 함께 적용한다.
- 입력 사용 증거는 fusion > remove AND fusion > far-shuffle 일 때만 인정한다. 진단3종은 각각 remove/far-shuffle/perturbation + 3종 동시 대조군 필수.
- 실행 전 진단 게이트: 토큰 cosine ≤0.95(≥0.99 본학습 금지), centering 순서 LayerNorm→centering→xy, branch gradient 비율 0.2–5.0, attention entropy ≤0.95, 8장면 overfit ≥30%, far gap ≥0.005, 주입 RMS/숨은 RMS 기록.

## 진단3종 실차 가정 (2027-01-02 20:36 KST Lee 지시)
- 진단3종(시맨틱·인스턴스·actor box)은 실차에서 얻을 수 있다고 가정해도 된다. 단 가정 표시는 유지한다.
- 진단 팔에서 좋아지면 실차 가정 하에 본선 후보로 올려볼 수 있으나 가정 기반 결과임을 명시한다.

## 모든 실험 진단3종 실차 가정 실험 추가 (2027-01-02 20:37 KST Lee 지시)
- 모든 실험에 본선(어안 RGB+깊이) 팔과 별도로, 진단3종(시맨틱·인스턴스·actor box)을 실차에서 얻을 수 있다고 가정하는 실험 팔을 추가한다. 가정 기반 결과임을 항상 명시한다.
- 진단3종은 각각 전용 인코더를 거쳐 공간 채널(위치 지도 형태)로 생성기 층에 직접 주입한다. 어댑터가 위치를 뭉개면 안 되며, 채널 concat은 대조군으로만 쓴다.
- 각 진단 입력마다 remove/far-shuffle/perturbation 대조군과 3종 동시 대조군을 둔다. 입력 사용 증거는 fusion > remove AND fusion > far-shuffle일 때만 인정한다.
- 층 주입 ON/OFF, 관측 고정·구멍+경계만 생성·자차 분리·보간/feather 제거, 진단 게이트(cosine≤0.95, centering 순서, gradient 0.2–5.0, entropy≤0.95, overfit≥30%, far gap≥0.005, 주입 RMS 기록)를 함께 적용한다.
- 정렬된 진단3종 캐시가 없으면 BLOCKED로 기록하고 부분 데이터로 대체하지 않는다. 서브1은 정렬 부분집합(30 runs·2,400프레임, 실행 전 ego 거리≤0.05m·actor_boxes 재검증)만 쓰고, 서버 간 캐시를 섞지 않는다.
- 진단3종 가정 팔에서 좋아지면 실차 가정 하에 본선 후보로 올려볼 수 있으나, 가정 표시를 유지한다.
- 실행 중인 실험은 중단하지 않고 다음 팔/항목부터 적용한다.

## 핀홀 실험 이름 규칙 (2027-01-02 20:54 KST Lee 지시)
- 핀홀 카메라로 하는 실험은 실험 이름 마지막에 p를 붙인다. 예: Azz안의 핀홀 재실험은 Azzp안.
- 큐·순위표·보고·결과 폴더 이름에도 p를 유지해 어안 본선 실험과 구분한다. 핀홀 결과와 어안 결과를 섞어 판정하지 않고, 센서 조건(핀홀/어안, 카메라 수·위치·시야각·해상도, 깊이 센서 유무)을 항상 명시한다.
- 기존 어안 실험 이름은 소급 변경하지 않는다. 같은 구조라도 센서가 다르면 별도 실험으로 취급한다.

## Azzp안 — Azz 핀홀 재실험 (Lee 지시 2027-01-02 20:54 KST 등록, 21:39 KST 서브2 큐에서 메인 큐 맨 뒤로 이동, 21:44 KST Lee 지시로 메인 큐 맨 앞으로 이동)
- 위치: 메인 대기 큐 맨 앞. 이동 이력: 2027-01-02 21:39 KST 서브2 큐에서 메인 큐 맨 뒤(actor-box 정렬 수집 뒤)로 이동했고, 21:44 KST Lee 지시로 메인 큐 맨 앞으로 다시 이동했다. 새 메인 순서: C2 재실험 실행 중 → Azzp안 → F2 부품 → F2 생성 해상도 → F2 보강 → Z → B/C/E 보강 → F3 → B2 → E3 → actor-box 정렬 수집(맨 마지막 복귀). 실행 중 C2 재실험은 중단하지 않으며, Azzp는 C2 종료 후 첫 대기 항목으로 실행한다. 중복 실행 금지.
- 배경: Azz안(AF 구멍 Gaussian + AB 깊이 앵커·시간 + AE 이전 Gaussian 결합) 어안 최고 cap05_on 대표15 0.6457/표시50 0.6113, 게이트 0.7385 미달, 이전 Gaussian 입력 증거 없음. 어안은 넓게 보지만 원거리가 작고 뭉개지므로, 원거리 정보 부족이 병목인지 핀홀 입력으로 분리 검증한다.
- 이름 규칙: 핀홀 실험은 이름 마지막에 p를 붙인다(Azz→Azzp). 큐·순위표·보고·결과 폴더에도 p를 유지하고, 어안 Azz 결과와 섞어 판정하지 않으며 센서 조건을 항상 명시한다.
- 센서 세팅: 테슬라식 핀홀 8대(전방 협각 약 35°/메인 약 50°/광각 120°, 좌우 B필러 90°, 좌우 리피터 약 90°, 후방 약 130°) 전 카메라 1920 + 깊이 센서. GT 관전 뒤 8m·높이 5m, 자차 Model3 분리 유지.
- 전제/BLOCKED: 핀홀 캐시가 준비된 뒤 실행한다. 준비 전에는 BLOCKED로 기록하고 어안 캐시로 대체 금지. 실행 전 카메라 수·위치·시야각(FOV)·해상도·깊이 센서 유무·프레임 정렬을 명시·검증한다.
- 캐시 수집 전제(맨 앞이라 첫 단계 명시): Azzp 첫 단계는 C2 종료 후 GPU 단독으로 하는 테슬라식 8대·전 카메라 1920 핀홀 캐시 수집이며, 그 전에 Vulkan 렌더링 직접 검증부터 한다. 핀홀 캐시는 메인에서 수집 가능 가능성이 크다(CARLA와 pin8 스크립트/데이터 존재). 다만 기존 pin8 데이터는 8×120° 1280×720이라 위 테슬라식 세팅·전 카메라 1920 조건과 달라 대체 금지·그대로 쓰지 않는다. 수집은 실행 중 실험과 GPU 경합 없이 한다. 캐시 수집이 막히면 Azzp를 BLOCKED로 기록하고 사유를 명시하며, 큐가 멈추지 않도록 다음 항목(F2 부품) 진행 여부를 Lee에게 보고해 결정받는다. 캐시 없이 어안 캐시로 대체해 실행하지 않는다.
- 메인 VRAM 한계: 메인 RTX 3070 Ti 8GiB 한계로 생성 해상도를 줄여야 하면, Lee 규칙(2026-12-31)에 따라 메인에서 줄여 돌리지 않고 서브 배정을 검토한다. 줄인 해상도를 native 1920으로 보고하지 않고, OOM/시간 초과/붕괴는 측정값으로 기록한다.
- 구조: Azz와 동일하게 유지해 센서 차이만 비교한다. 관측 아틀라스 고정 복사, 구멍+경계만 Gaussian 파라미터 생성, ego Model3 따로 합성, harmonic/feather 제거, AB 깊이 앵커 중심 고정+Δxyz 잔차+시간 정보, AE 이전 Gaussian 상태 전용 인코더+lifespan 상한 0.85 감쇠, injection cap sweep. 입력만 핀홀 RGB+깊이로 바꾸고, 바꿀 수밖에 없는 조건은 명시한다.
- 공간 채널 원칙(2027-01-02 20:14): 조건 입력은 전역 토큰/한 줄 요약이 아니라 위치 지도 형태(공간 채널)로 생성기 층에 직접 주입하고, 어댑터가 위치를 뭉개면 안 된다. 채널 concat은 대조군으로만.
- 대조: 층 주입 ON/OFF 둘 다 동일 조건, branch별 remove(zero)/far-shuffle, 이전 Gaussian remove/far-shuffle 별도 판정, branch dropout, injection RMS/숨은 RMS 기록.
- 진단3종 실차 가정 팔(2027-01-02 20:37 모든 실험 규칙): 본선(핀홀 RGB+깊이) 팔과 별도로 시맨틱·인스턴스·actor box를 실차에서 얻을 수 있다고 가정하는 팔을 추가하고 가정 기반임을 명시한다. 각각 전용 인코더 공간 채널 주입, 각각 remove/far-shuffle/perturbation+3종 동시 대조군. 메인 정렬 캐시가 없으면 BLOCKED로 기록하고, 시맨틱만으로 대체하거나 서버 간 캐시를 섞지 않는다.
- 진단 게이트: 본학습 전 cosine≤0.95(≥0.99 본학습 금지), centering 순서 LayerNorm→centering→xy, branch gradient 0.2~5.0, attention entropy≤0.95, 8장면 overfit≥30%, far gap≥0.005.
- 판정: 입력 baseline은 핀홀 조건에서 재측정한다. 게이트 ΔSSIM≥+0.01·edge≥80%·표시50 하락 없음, 입력 증거는 fusion>remove AND fusion>far-shuffle일 때만, 구멍 L1/gap 우선·hole/boundary 분리. 핀홀 목적이 원거리이므로 원거리 sharpness를 따로 보고하고, 날씨별 점수도 분리한다. 어안 Azz 0.6457과의 비교는 센서가 다름을 명시한 참고 비교로만 쓴다.
- 보고: 사진/동영상(GT | 결과), 왜 미달/통과인지, 필요한 것, 의견 포함.

## Azzp안 메인 큐 맨 앞 이동 (Lee 지시 2027-01-02 21:44 KST)
- 어안 Azz가 아니라 핀홀 Azzp안이다. 이동 이력: 2027-01-02 21:39 KST 서브2 큐에서 메인 큐 맨 뒤로 이동, 21:44 KST Lee 지시로 메인 대기 큐 맨 앞으로 이동.
- 새 메인 순서: C2 재실험 실행 중 → Azzp안 → F2 부품 → F2 생성 해상도 → F2 보강 → Z → B/C/E 보강 → F3 → B2 → E3 → actor-box 정렬 수집(맨 마지막 복귀).
- 실행 중 C2 재실험은 중단하지 않는다. Azzp는 C2 종료 후 첫 대기 항목이다. 중복 실행 금지, 히스토리 체크 규칙 유지.
- 첫 단계: C2 종료 후 GPU 단독으로 Vulkan 렌더링 직접 검증 → 테슬라식 핀홀 8대(전방 협각 약 35°/메인 약 50°/광각 120°, 좌우 B필러 90°, 좌우 리피터 약 90°, 후방 약 130°) 전 카메라 1920 + 깊이 캐시 수집 → Azzp 본실험. 기존 pin8(8×120° 1280)은 조건이 달라 대체 금지, 어안 캐시 대체 금지.
- 캐시 수집이 막히면 BLOCKED 사유를 기록하고, 큐가 멈추지 않도록 다음 항목(F2 부품) 진행 여부를 Lee에게 보고해 결정받는다.
- 조건은 위 Azzp안 절 전부 유지: 어안 결과와 섞어 판정 금지·센서 조건 명시, 공간 채널 강제, 관측 고정·구멍+경계만·자차 분리·harmonic/feather 제거, 층 주입 ON/OFF, branch remove/far-shuffle(이전 Gaussian 별도 판정), 진단 게이트, 진단3종 실차 가정 팔(가정 표시, 메인 정렬 캐시 없으면 BLOCKED), 핀홀 baseline 재측정 후 ΔSSIM≥+0.01·edge≥80%·표시50 하락 없음, 원거리 sharpness·날씨별 분리, 어안 Azz 0.6457은 참고 비교만.
- 메인 VRAM 8GiB 한계로 생성 해상도를 줄여야 하면 서브 배정 규칙(Lee 2026-12-31)을 적용하고, 줄인 해상도를 native 1920으로 보고하지 않는다.

## 공통 규칙 — 조건이 장면 구조를 실어 나르게 하는 네 가지 강제 방법 (Lee 지시 2027-01-02 23:22 KST, 모든 실험 적용)
- 배경: T2 재설계에 반영한 네 가지 강제 방법을 Lee 지시로 모든 실험 공통 규칙으로 승격한다. 실행 중인 실험은 중단하지 않고 다음 팔/항목부터 적용한다. 큐 순서는 바꾸지 않는다.
1. 공간 채널: 조건을 전역 요약 토큰/한 줄 요약으로 주지 말고, 위치 지도로 화면 좌표에 정렬해 생성기 층에 직접 주입한다. 시맨틱=위치 지도, 인스턴스=객체 구분 지도, actor box=객체 위치 상자 지도, 기하=출력 정렬 투영 지도. 어댑터를 거쳐도 위치를 뭉개면 안 된다. 채널 concat은 대조군으로만 쓴다. injection cap sweep과 층 주입 ON/OFF 팔을 둔다.
2. 지름길 제거: 관측 고정 복사, 구멍+경계만 생성, 자차 분리, harmonic 보간·feather·base fallback 점수 지탱 금지. fallback 합성 점수(예: rainfb)와 strict(fallback 없음) 점수를 둘 다 보고하되, 판정은 strict·구멍 지표 중심으로 한다.
3. 편집 검증 perturbation: 조건에서 객체 위치·배치·경로·시점을 바꾸면 출력도 따라 바뀌는지 측정한다. 안 바뀌면 입력 증거 없음으로 판정한다. 진단3종 각각 remove/far-shuffle/perturbation 대조군과 3종 동시 대조군을 둔다.
4. 학습 압력: far-shuffle 대조를 학습에 반영하고, 본학습 전 진단 게이트를 통과해야 한다 — cosine≤0.95, centering 순서 LayerNorm→centering→xy(content 토큰만, 임베딩 전후 cosine 기록), branch gradient 비율 0.2–5.0, attention entropy≤0.95, 8장면 overfit≥30%, far-shuffle gap≥0.005 L1, injection RMS를 hidden RMS 비율로 층별·branch별 기록. cosine≥0.99이면 본학습 금지.
- 진단3종 규칙과 함께 적용: 시맨틱·인스턴스·actor box 실차 가정 팔을 모든 실험에 추가하고 가정 표시를 유지한다. 각각 전용 인코더 공간 채널로 주입한다. 정렬 캐시가 없으면 BLOCKED로 기록하고, 시맨틱만으로 대체하거나 서버 간 캐시를 섞지 않는다.
- 증거 기준 강화: 입력 사용 증거는 fusion>remove AND fusion>far-shuffle AND perturbation 반응이 모두 성립할 때만 인정한다.

## 공통 규칙 — 생성 학습 전체 crop (Lee 지시 2027-01-02 23:24 KST, 모든 실험 적용)
- 배경: T2 재실험 아틀라스 1536×1536 ±15m, 생성 학습 crop1024 무작위 위치 20m 구간, crop768 비교 팔, 렌더 1920×1080, native 1920 생성 아님. 앞쪽 15m 밖은 셀 자체가 없고, 무작위 crop이라 앞쪽 먼 영역이 매 스텝 학습에 포함되지 않았다. Lee 지적: "생성학습을 왜 1024만 잘라서 했어 전체 다 해야지". 실행 중인 실험은 중단하지 않고 다음 팔/항목부터 적용한다. 큐 순서는 바꾸지 않는다.
1. 생성 학습은 아틀라스/작업 범위 전체를 한 번에 학습하는 것을 기본으로 한다. 무작위 crop으로 먼 영역·앞쪽 영역을 학습에서 빼는 방식은 금지한다.
2. crop 축 실험을 할 때는 전체 crop 팔을 반드시 기준 팔로 포함하고, crop 팔은 비교용으로만 둔다.
3. 메모리/시간 한계로 전체가 불가능하면 한계를 실측 기록하고 라벨링하며, 조용히 해상도/범위를 낮추지 않는다. 메인 8GB에서 불가능하면 서브 배정 규칙을 적용한다.
4. 범위 자체가 부족한 경우(예: ±15m 밖 셀 없음)는 범위 확장 축(±20m 등)을 별도로 기록하고, 범위 밖은 측정 없음으로 명시한다.
5. 원거리/앞쪽 영역 지표(반경 구간별 구멍 L1, 앞쪽 각도 구간)를 분리 보고한다.
