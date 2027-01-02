# O2 이전 생성 화면 재투입 결과 재료 (raw+geometry+pose)
## 쉬운 설명
- 병렬 인코더: 어안 RGB, 깊이·기하, 시간, 진단용 카메라 semantic을 각각 따로 읽는 4개 branch가 동시에 동작한다. 어느 branch도 다른 branch 입력을 받지 않는다.
- Spatial Adapter: branch 토큰을 FLUX 내부 블록 6곳(double early/mid/late + single early/mid/late)에 cross-attention으로 반복 주입하는 작은 학습 모듈이다. FLUX 본체는 frozen(학습 안 함)이다.
- remove 대조군: branch 토큰을 학습된 빈 토큰으로 교체. shuffle 대조군: 다른 장면의 branch 토큰으로 교체. fusion이 둘 다 이겨야 그 입력을 실제로 쓴다는 증거다.
- diag branch의 camera semantic은 실차 입력이 아닌 진단용 추가 입력이다. map/instance/actor-box는 캐시에 없어 포함하지 않았다.
## 조건
- server: sub2
- vram_free_start_mib: 96658
- vram_total_mib: 97238
- vram_rule: start free>=30% total and >=min_free_gb; guard pause free<6GiB
- min_free_gb: 36.0
- model: unsloth/FLUX.1-schnell (mirror, hash-verified 2026-12-29)
- flux_frozen: True
- inference_recipe: 768x432 cache (not native 1920), repair mask hole dilate9, init inside mask = ECC ego-warped prev generated screen, observed = base fixed, strength=sigma 0.3/0.5, steps4, guidance0, seed0/frame, feather48_a30 + Model3 ego separate
- prev_reinsertion: prev only generator start/hint (inpaint init), never adapter, no temporal branch; train prev = frozen prev-O2 fusion screens (self-generated), 70% warp/10% remove/10% far-shuffle/10% nowarp, sigma 0.3/0.5 jitter; eval15 prev = cached prev frame screen (gap labelled), disp50 sequential own prev, seg8 = own screen 8 frames ago; GT prev oracle diagnostic only
- prev_cache_info: {'lookback': 8, 'coverage': {'hole_filled_frac_mean': 0.3983, 'hole_filled_frac_min': 0.0, 'hole_filled_frac_max': 0.694}, 'source': 'past same-run observed base renders ECC-warped, warped-observed validity only; no GT, no generated screen', 'never_seen': 'hole & ~memory_valid; generation mask = dilate9(never_seen)'}
- prev_o2_baseline_reused: prev O2 FLUX parallel eval15 fusion 0.6855 input 0.6788, disp50 fusion 0.6892 input 0.6891 (2027-01-01); prev_none arm rerun here
- ego_applied: True
- branches: {'memory': 'AD past-observed memory: lookback8 same-run observed base ECC-warped, validity-gated fill + dedicated memory encoder tokens (RGB/valid/never-seen/hole)', 'geometry': 'fisheye depth CNN + output-aligned geometry/base RGB CNN (mask/hole/lod/dist/prev_hole + base render); patch xy/camera ray/ego cam pose yaw sin-cos/time/modality', 'pose': 'separate pose branch: cam_pose6 x4 (pos+yaw sin/cos+pitch) + plan -> 16 global tokens, modality/time; pose remove/far-shuffle controls'}
- pretrain_diagnostics: {'geometry_cosine_attempts': [{'attempt': 0, 'cosine_geometry': 0.9716322422027588, 'base_rgb_channel_scale_cum': 1.0}, {'attempt': 1, 'cosine_geometry': 0.9597281813621521, 'base_rgb_channel_scale_cum': 2.0}, {'attempt': 2, 'cosine_geometry': 0.941148042678833, 'base_rgb_channel_scale_cum': 4.0}], 'geometry_cosine_target_le_0.95': True, 'diagnostic_arm': 'BLOCKED: aligned 3-diagnostic cache absent (no READY_3DIAG_ALIGNED); diagnostic arm not run, no partial/substitute data', 'rgb_weight': 1.0, 'geom_weight': 2.0, 'cosine_memory': 0.8027975559234619, 'far_gap_memory': 0.2608273923397064, 'cosine_geometry': 0.941148042678833, 'far_gap_geometry': 0.17346151173114777, 'cosine_pose': 0.999863862991333, 'far_gap_pose': 0.010927722789347172, 'cosine_register': 0.9201122522354126, 'far_gap_register': 0.23156972229480743, 'cosine_time': 0.8220885396003723, 'far_gap_time': 0.27896130084991455, 'grad_memory': 0.0003596904965280501, 'grad_raw': 0.0003596904965280501, 'grad_geometry': 0.0011785024511762948, 'grad_register': 5.461983164105418e-08, 'grad_pose': 3.323338055503128e-05, 'grad_time': 0.00019441867427168156, 'grad_ratio_geometry_over_raw': 3.276434775319093, 'grad_note': 'rgb_weight=0 arm: raw/register gradient 0 by design (channel closed), not a collapse', 'attention_entropy': None, 'overfit8_loss_first': 0.23716294765472412, 'overfit8_loss_last': 0.11947330832481384, 'overfit8_reduction_frac': 0.49623957069908675, 'attention_entropy_proxy': 2.4886701107025146, 'attention_entropy_proxy_normalised': 0.34042172705664453, 'adapter_output_cosine': 0.9079445600509644, 'memory_stats': {'memory_valid_mean': 0.4964818060398102, 'never_seen_mean': -0.5091251134872437}, 'memory_far_gap': 0.2608273923397064}
- adapter_delivery: bev(BEV-query deformable atlas)+geometry+pose separate channels; pose/ray perturb control perturb_pose_ray yaw+15deg; temporal/diagnostic removed; prev never adapter; branch dropout 0.25; far-shuffle eval controls; hidden-relative injection RMS cap 0.15 logged per site; layer injection ON=prev_warp_s03 vs OFF=prev_warp_no_adapter in eval15+disp50
- geometry_diagnostic_combo: base RGB included (weak+base_small) + xy embedding + LayerNorm + token centering + far-scene InfoNCE 0.5 only; no geometry aux reconstruction loss (sub1 diagnostic 2027-01-01, Lee resume order 09:41 KST); hook tuple-output fix for single blocks
- token_counts: {'memory': 448, 'geometry': 736, 'pose': 16, 'register': 8, 'time': 288}
- adapter: Spatial Adapter cross-attention, double early/mid/late + single early/mid/late hooks, zero-init output, gate init 0.5
- sites: {'double_blocks': [2, 9, 15], 'single_blocks': [4, 18, 31], 'n_double': 19, 'n_single': 38}
- params_branch: 1827753
- params_adapter: 47074822
- training: flow-matching velocity, mask-composite latent (prev hint inside mask / GT outside observed), target noise-GT, sigma 0.3/0.5 jitter, mask token weight 1+3*frac, branch dropout 0.25, partial init from prev O2 checkpoint (pose new), GT/base/prev latent caches, text encoders deleted
- steps: 500
- accum: 2
- lr_branch: 0.0002
- lr_adapter: 0.0001
- dropout: 0.25
- seed: 1
- train_frames: 600
- latent_cache_sec: 12.8
- train_sec: 0.0
- infer_sec_per_frame: {'eval15_prev_none': 0.109, 'eval15_prev_warp_no_adapter': 0.122, 'eval15_prev_warp_s03': 0.115, 'eval15_all_remove': 0.117, 'eval15_all_shuffle': 0.117, 'eval15_remove_register': 0.12, 'eval15_shuffle_register': 0.116, 'eval15_remove_geometry': 0.119, 'eval15_shuffle_geometry': 0.116, 'eval15_prev_shuffle': 0.118, 'eval15_remove_memory': 0.113, 'eval15_perturb_pose_ray': 0.118, 'eval15_shuffle_memory': 0.118, 'eval15_remove_pose': 0.116, 'eval15_shuffle_pose': 0.116, 'eval15_remove_time': 0.117, 'eval15_shuffle_time': 0.12, 'disp50_prev_warp_s03': 0.146, 'disp50_all_remove': 0.14, 'disp50_all_shuffle': 0.188}
- pcache: /mnt/hdd/suhlee/v-orv-probe-20261231/probe3_parallel/pcache
- supervision_render: 768x432 cache continuity, not native 1920

## eval15 지표 (768x432, feather48_a30 + ego)
| arm | SSIM | PSNR | edge F1 | hole PSNR | motion ratio |
|---|---|---|---|---|---|
| input | 0.6788 | 20.013 | 0.5237 | 18.51 | - |
| prev_none | 0.6343 | 18.276 | 0.5638 | 16.3354 | - |
| prev_warp_no_adapter | 0.6239 | 18.2623 | 0.5763 | 16.3166 | - |
| prev_warp_s03 | 0.6239 | 18.2623 | 0.5763 | 16.3166 | - |
| all_remove | 0.6343 | 18.276 | 0.5638 | 16.3354 | - |
| all_shuffle | 0.6264 | 18.2453 | 0.5745 | 16.2985 | - |
| remove_register | 0.6239 | 18.2623 | 0.5763 | 16.3166 | - |
| shuffle_register | 0.6239 | 18.2623 | 0.5763 | 16.3166 | - |
| remove_geometry | 0.6239 | 18.2623 | 0.5763 | 16.3166 | - |
| shuffle_geometry | 0.6239 | 18.2623 | 0.5763 | 16.3166 | - |
| prev_shuffle | 0.6239 | 18.2623 | 0.5763 | 16.3166 | - |
| remove_memory | 0.6343 | 18.276 | 0.5638 | 16.3354 | - |
| perturb_pose_ray | 0.6239 | 18.2623 | 0.5763 | 16.3166 | - |
| shuffle_memory | 0.6264 | 18.2453 | 0.5745 | 16.2985 | - |
| remove_pose | 0.6239 | 18.2623 | 0.5763 | 16.3166 | - |
| shuffle_pose | 0.6239 | 18.2623 | 0.5763 | 16.3166 | - |
| remove_time | 0.6239 | 18.2623 | 0.5763 | 16.3166 | - |
| shuffle_time | 0.6239 | 18.2623 | 0.5763 | 16.3166 | - |

## disp50 지표 (768x432, feather48_a30 + ego)
| arm | SSIM | PSNR | edge F1 | hole PSNR | motion ratio |
|---|---|---|---|---|---|
| input | 0.6891 | 20.1511 | 0.6123 | 17.5291 | 0.863 |
| prev_warp_s03 | 0.6115 | 19.6614 | 0.6146 | 16.6048 | 0.9039 |
| all_remove | 0.5857 | 19.438 | 0.5899 | 16.2184 | 0.9678 |
| all_shuffle | 0.602 | 19.5682 | 0.6174 | 16.4469 | 1.0364 |

## 대조군 차이 (eval15 SSIM, fusion - 대조군)
- prev_warp_s03-input: -0.0549
- prev_warp_s03-prev_none: -0.0104
- prev_warp_s03-prev_warp_no_adapter: +0.0000
- prev_warp_s03-all_remove: -0.0104
- prev_warp_s03-all_shuffle: -0.0025
- prev_warp_s03-remove_register: +0.0000
- prev_warp_s03-shuffle_register: +0.0000
- prev_warp_s03-remove_geometry: +0.0000
- prev_warp_s03-shuffle_geometry: +0.0000
- prev_warp_s03-prev_shuffle: +0.0000
- prev_warp_s03-remove_memory: -0.0104
- prev_warp_s03-perturb_pose_ray: +0.0000
- prev_warp_s03-shuffle_memory: -0.0025
- prev_warp_s03-remove_pose: +0.0000
- prev_warp_s03-shuffle_pose: +0.0000
- prev_warp_s03-remove_time: +0.0000
- prev_warp_s03-shuffle_time: +0.0000

## 게이트 점검 (기존 O2 게이트)
- eval15_delta_ssim_vs_input_ge_0.01: False
- eval15_delta_ssim_vs_prev_none_ge_0.01: False
- eval15_edge_retention_vs_input_ge_0.80: True
- disp50_ssim_not_below_input: False
- prev_beats_remove_and_far_shuffle_eval15: False
- prev_beats_remove_and_far_shuffle_disp50: False
- fusion_beats_all_remove_and_all_shuffle_eval15: False

## 해석 시 주의
- 점수 이득이 흐림(blur)으로 산 것인지 edge F1과 영상의 배경 움직임(motion ratio)을 같이 봐야 한다.
- strength 0.3 + feather48_a30 합성은 생성본을 30%까지만 섞으므로, adapter 효과가 점수에 작게 나타날 수 있다. raw 생성본은 fusion arm PNG와 별도로 저장했다.
- 학습 sigma 분포는 추론 구간(낮은 sigma)에 70%를 둔 설계 선택이다. 균일 sigma와의 비교는 별도 팔이 필요하다.

## 파일
- /home/suhlee/suhlee/ad-redo-20270102/out_memory_only_off/media/contact_o2_prev_reinsert.jpg
- /home/suhlee/suhlee/ad-redo-20270102/out_memory_only_off/media/gt_vs_prev_warp_s03.mp4
- /home/suhlee/suhlee/ad-redo-20270102/out_memory_only_off/media/gt_vs_all_remove.mp4
- /home/suhlee/suhlee/ad-redo-20270102/out_memory_only_off/media/gt_vs_all_shuffle.mp4
- /home/suhlee/suhlee/ad-redo-20270102/out_memory_only_off/adapter_final.pt
- /home/suhlee/suhlee/ad-redo-20270102/out_memory_only_off/summary.json
- /home/suhlee/suhlee/ad-redo-20270102/out_memory_only_off/report.md
- /home/suhlee/suhlee/ad-redo-20270102/out_memory_only_off/finals
- /home/suhlee/suhlee/ad-redo-20270102/out_memory_only_off/raw_cand
