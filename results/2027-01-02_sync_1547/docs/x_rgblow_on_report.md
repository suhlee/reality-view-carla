# O2 이전 생성 화면 재투입 결과 재료 (raw+geometry+pose)
## 쉬운 설명
- 병렬 인코더: 어안 RGB, 깊이·기하, 시간, 진단용 카메라 semantic을 각각 따로 읽는 4개 branch가 동시에 동작한다. 어느 branch도 다른 branch 입력을 받지 않는다.
- Spatial Adapter: branch 토큰을 FLUX 내부 블록 6곳(double early/mid/late + single early/mid/late)에 cross-attention으로 반복 주입하는 작은 학습 모듈이다. FLUX 본체는 frozen(학습 안 함)이다.
- remove 대조군: branch 토큰을 학습된 빈 토큰으로 교체. shuffle 대조군: 다른 장면의 branch 토큰으로 교체. fusion이 둘 다 이겨야 그 입력을 실제로 쓴다는 증거다.
- diag branch의 camera semantic은 실차 입력이 아닌 진단용 추가 입력이다. map/instance/actor-box는 캐시에 없어 포함하지 않았다.
## 조건
- server: sub2
- vram_free_start_mib: 96152
- vram_total_mib: 97238
- vram_rule: start free>=30% total and >=min_free_gb; guard pause free<6GiB
- min_free_gb: 36.0
- model: unsloth/FLUX.1-schnell (mirror, hash-verified 2026-12-29)
- flux_frozen: True
- inference_recipe: 768x432 cache (not native 1920), repair mask hole dilate9, init inside mask = ECC ego-warped prev generated screen, observed = base fixed, strength=sigma 0.3/0.5, steps4, guidance0, seed0/frame, feather48_a30 + Model3 ego separate
- prev_reinsertion: prev only generator start/hint (inpaint init), never adapter, no temporal branch; train prev = frozen prev-O2 fusion screens (self-generated), 70% warp/10% remove/10% far-shuffle/10% nowarp, sigma 0.3/0.5 jitter; eval15 prev = cached prev frame screen (gap labelled), disp50 sequential own prev, seg8 = own screen 8 frames ago; GT prev oracle diagnostic only
- prev_cache_info: {'prev_available': {'train': 598, 'eval15': 10, 'disp50': 49}, 'warp_ok': 591, 'warp_total_with_prev': 657, 'warp_ok_frac': 0.8995, 'warp_dx_mean': 3.283, 'warp_dy_mean': -0.243, 'warp_scale_mean': 0.9893, 'source': 'frozen previous O2 FLUX parallel fusion screens (self-generated distribution), feather composite, no ego; ECC affine warp from base renders, identity fallback cc<0.6'}
- prev_o2_baseline_reused: prev O2 FLUX parallel eval15 fusion 0.6855 input 0.6788, disp50 fusion 0.6892 input 0.6891 (2027-01-01); prev_none arm rerun here
- ego_applied: True
- branches: {'raw': 'fisheye DINOv2 cached tokens + shared CNN 256x144 RGB; patch xy/camera ray/ego cam pose yaw sin-cos/time/modality', 'geometry': 'fisheye depth CNN + output-aligned geometry/base RGB CNN (mask/hole/lod/dist/prev_hole + base render); patch xy/camera ray/ego cam pose yaw sin-cos/time/modality', 'pose': 'separate pose branch: cam_pose6 x4 (pos+yaw sin/cos+pitch) + plan -> 16 global tokens, modality/time; pose remove/far-shuffle controls'}
- pretrain_diagnostics: {'geometry_cosine_attempts': [{'attempt': 0, 'cosine_geometry': 0.9716322422027588, 'base_rgb_channel_scale_cum': 1.0}, {'attempt': 1, 'cosine_geometry': 0.9597281813621521, 'base_rgb_channel_scale_cum': 2.0}, {'attempt': 2, 'cosine_geometry': 0.941148042678833, 'base_rgb_channel_scale_cum': 4.0}], 'geometry_cosine_target_le_0.95': True, 'diagnostic_arm': 'BLOCKED: aligned 3-diagnostic cache absent (no READY_3DIAG_ALIGNED); diagnostic arm not run, no partial/substitute data', 'rgb_weight': 0.25, 'geom_weight': 2.0, 'cosine_raw': 0.9152235984802246, 'far_gap_raw': 0.23904529213905334, 'cosine_geometry': 0.941148042678833, 'far_gap_geometry': 0.17346151173114777, 'cosine_pose': 0.999863862991333, 'far_gap_pose': 0.010927722789347172, 'cosine_register': 0.8121711611747742, 'far_gap_register': 0.35695087909698486, 'cosine_time': 0.8220885396003723, 'far_gap_time': 0.27896130084991455, 'grad_raw': 3.2339716744727446e-06, 'grad_geometry': 0.0011211455731004658, 'grad_register': 4.2503082725344495e-09, 'grad_pose': 3.203898902326736e-05, 'grad_time': 0.00021319677392936165, 'grad_ratio_geometry_over_raw': 346.67761067612116, 'grad_note': 'rgb_weight=0 arm: raw/register gradient 0 by design (channel closed), not a collapse', 'attention_entropy': None, 'overfit8_loss_first': 0.20709660649299622, 'overfit8_loss_last': 0.12011830508708954, 'overfit8_reduction_frac': 0.41998902289520706, 'attention_entropy_proxy': 3.516648054122925, 'attention_entropy_proxy_normalised': 0.48103740181818583}
- adapter_delivery: raw+geometry+pose separate channels; temporal/diagnostic removed; prev never adapter; branch dropout 0.25; far-shuffle eval controls; hidden-relative injection RMS cap 0.15 logged per site; layer injection ON=prev_warp_s03 vs OFF=prev_warp_no_adapter in eval15+disp50
- geometry_diagnostic_combo: base RGB included (weak+base_small) + xy embedding + LayerNorm + token centering + far-scene InfoNCE 0.5 only; no geometry aux reconstruction loss (sub1 diagnostic 2027-01-01, Lee resume order 09:41 KST); hook tuple-output fix for single blocks
- token_counts: {'raw': 448, 'geometry': 736, 'pose': 16, 'register': 8, 'time': 288}
- adapter: Spatial Adapter cross-attention, double early/mid/late + single early/mid/late hooks, zero-init output, gate init 0.5
- sites: {'double_blocks': [2, 9, 15], 'single_blocks': [4, 18, 31], 'n_double': 19, 'n_single': 38}
- params_branch: 1380256
- params_adapter: 47074822
- training: flow-matching velocity, mask-composite latent (prev hint inside mask / GT outside observed), target noise-GT, sigma 0.3/0.5 jitter, mask token weight 1+3*frac, branch dropout 0.25, partial init from prev O2 checkpoint (pose new), GT/base/prev latent caches, text encoders deleted
- steps: 500
- accum: 2
- lr_branch: 0.0002
- lr_adapter: 0.0001
- dropout: 0.25
- seed: 1
- train_frames: 600
- latent_cache_sec: 0.0
- train_sec: 411.7
- infer_sec_per_frame: {'eval15_prev_none': 0.494, 'eval15_prev_warp_no_adapter': 0.441, 'eval15_prev_warp_s03': 0.47, 'eval15_all_remove': 0.467, 'eval15_all_shuffle': 0.472, 'eval15_remove_register': 0.47, 'eval15_shuffle_register': 0.471, 'eval15_remove_geometry': 0.467, 'eval15_shuffle_geometry': 0.477, 'eval15_prev_shuffle': 0.483, 'eval15_remove_raw': 0.471, 'eval15_shuffle_raw': 0.47, 'eval15_remove_pose': 0.469, 'eval15_shuffle_pose': 0.47, 'eval15_remove_time': 0.469, 'eval15_shuffle_time': 0.489, 'disp50_prev_warp_s03': 0.506, 'disp50_all_remove': 0.478, 'disp50_all_shuffle': 0.48}
- pcache: /mnt/hdd/suhlee/v-orv-probe-20261231/probe3_parallel/pcache
- supervision_render: 768x432 cache continuity, not native 1920

## eval15 지표 (768x432, feather48_a30 + ego)
| arm | SSIM | PSNR | edge F1 | hole PSNR | motion ratio |
|---|---|---|---|---|---|
| input | 0.6788 | 20.013 | 0.5237 | 18.51 | - |
| prev_none | 0.6586 | 20.3189 | 0.4256 | 19.028 | - |
| prev_warp_no_adapter | 0.5919 | 18.6159 | 0.4924 | 17.2625 | - |
| prev_warp_s03 | 0.6222 | 19.4562 | 0.4038 | 18.239 | - |
| all_remove | 0.6219 | 19.3728 | 0.4088 | 18.1398 | - |
| all_shuffle | 0.6222 | 19.4639 | 0.4049 | 18.2524 | - |
| remove_register | 0.6222 | 19.4561 | 0.4028 | 18.2391 | - |
| shuffle_register | 0.6222 | 19.4557 | 0.4043 | 18.2384 | - |
| remove_geometry | 0.6214 | 19.4009 | 0.4069 | 18.1739 | - |
| shuffle_geometry | 0.6223 | 19.4649 | 0.4046 | 18.2537 | - |
| prev_shuffle | 0.5895 | 18.4346 | 0.3863 | 17.2574 | - |
| remove_raw | 0.6222 | 19.4556 | 0.4048 | 18.2384 | - |
| shuffle_raw | 0.6222 | 19.4558 | 0.4036 | 18.2387 | - |
| remove_pose | 0.6221 | 19.4544 | 0.4043 | 18.2372 | - |
| shuffle_pose | 0.6222 | 19.4558 | 0.405 | 18.2388 | - |
| remove_time | 0.6225 | 19.4574 | 0.4042 | 18.2403 | - |
| shuffle_time | 0.6221 | 19.4558 | 0.4039 | 18.2388 | - |

## disp50 지표 (768x432, feather48_a30 + ego)
| arm | SSIM | PSNR | edge F1 | hole PSNR | motion ratio |
|---|---|---|---|---|---|
| input | 0.6891 | 20.1511 | 0.6123 | 17.5291 | 0.863 |
| prev_warp_s03 | 0.5734 | 18.9056 | 0.5701 | 15.9263 | 0.755 |
| all_remove | 0.5633 | 18.0859 | 0.5804 | 14.8837 | 0.7786 |
| all_shuffle | 0.5729 | 18.8977 | 0.5689 | 15.9118 | 0.7554 |

## 대조군 차이 (eval15 SSIM, fusion - 대조군)
- prev_warp_s03-input: -0.0566
- prev_warp_s03-prev_none: -0.0364
- prev_warp_s03-prev_warp_no_adapter: +0.0303
- prev_warp_s03-all_remove: +0.0003
- prev_warp_s03-all_shuffle: +0.0000
- prev_warp_s03-remove_register: +0.0000
- prev_warp_s03-shuffle_register: +0.0000
- prev_warp_s03-remove_geometry: +0.0008
- prev_warp_s03-shuffle_geometry: -0.0001
- prev_warp_s03-prev_shuffle: +0.0327
- prev_warp_s03-remove_raw: +0.0000
- prev_warp_s03-shuffle_raw: +0.0000
- prev_warp_s03-remove_pose: +0.0001
- prev_warp_s03-shuffle_pose: +0.0000
- prev_warp_s03-remove_time: -0.0003
- prev_warp_s03-shuffle_time: +0.0001

## 게이트 점검 (기존 O2 게이트)
- eval15_delta_ssim_vs_input_ge_0.01: False
- eval15_delta_ssim_vs_prev_none_ge_0.01: False
- eval15_edge_retention_vs_input_ge_0.80: False
- disp50_ssim_not_below_input: False
- prev_beats_remove_and_far_shuffle_eval15: False
- prev_beats_remove_and_far_shuffle_disp50: False
- fusion_beats_all_remove_and_all_shuffle_eval15: False

## 해석 시 주의
- 점수 이득이 흐림(blur)으로 산 것인지 edge F1과 영상의 배경 움직임(motion ratio)을 같이 봐야 한다.
- strength 0.3 + feather48_a30 합성은 생성본을 30%까지만 섞으므로, adapter 효과가 점수에 작게 나타날 수 있다. raw 생성본은 fusion arm PNG와 별도로 저장했다.
- 학습 sigma 분포는 추론 구간(낮은 sigma)에 70%를 둔 설계 선택이다. 균일 sigma와의 비교는 별도 팔이 필요하다.

## 파일
- /home/suhlee/suhlee/x-reinforce-rerun-20270102/out_rgblow_on_nofeather/media/contact_o2_prev_reinsert.jpg
- /home/suhlee/suhlee/x-reinforce-rerun-20270102/out_rgblow_on_nofeather/media/gt_vs_prev_warp_s03.mp4
- /home/suhlee/suhlee/x-reinforce-rerun-20270102/out_rgblow_on_nofeather/media/gt_vs_all_remove.mp4
- /home/suhlee/suhlee/x-reinforce-rerun-20270102/out_rgblow_on_nofeather/media/gt_vs_all_shuffle.mp4
- /home/suhlee/suhlee/x-reinforce-rerun-20270102/out_rgblow_on_nofeather/adapter_final.pt
- /home/suhlee/suhlee/x-reinforce-rerun-20270102/out_rgblow_on_nofeather/summary.json
- /home/suhlee/suhlee/x-reinforce-rerun-20270102/out_rgblow_on_nofeather/report.md
- /home/suhlee/suhlee/x-reinforce-rerun-20270102/out_rgblow_on_nofeather/finals
- /home/suhlee/suhlee/x-reinforce-rerun-20270102/out_rgblow_on_nofeather/raw_cand
