# O2 이전 생성 화면 재투입 결과 재료 (raw+geometry+pose)
## 쉬운 설명
- 병렬 인코더: 어안 RGB, 깊이·기하, 시간, 진단용 카메라 semantic을 각각 따로 읽는 4개 branch가 동시에 동작한다. 어느 branch도 다른 branch 입력을 받지 않는다.
- Spatial Adapter: branch 토큰을 FLUX 내부 블록 6곳(double early/mid/late + single early/mid/late)에 cross-attention으로 반복 주입하는 작은 학습 모듈이다. FLUX 본체는 frozen(학습 안 함)이다.
- remove 대조군: branch 토큰을 학습된 빈 토큰으로 교체. shuffle 대조군: 다른 장면의 branch 토큰으로 교체. fusion이 둘 다 이겨야 그 입력을 실제로 쓴다는 증거다.
- diag branch의 camera semantic은 실차 입력이 아닌 진단용 추가 입력이다. map/instance/actor-box는 캐시에 없어 포함하지 않았다.
## 조건
- server: sub2
- vram_free_start_mib: 96172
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
- pretrain_diagnostics: {'cosine_raw': 0.9984633922576904, 'cosine_geometry': 1.0, 'cosine_pose': 0.9862328767776489, 'grad_raw': 0.007500118769014048, 'grad_geometry': 0.014463188293473473, 'grad_pose': 0.0018138942414461176, 'attention_entropy': None, 'overfit8_loss_first': 0.5475077629089355, 'overfit8_loss_last': 0.13237327337265015}
- adapter_delivery: raw+geometry+pose separate channels; temporal/diagnostic removed; prev never adapter; branch dropout 0.25; far-shuffle eval controls; hidden-relative injection RMS cap 0.15 logged per site; layer injection ON=prev_warp_s03 vs OFF=prev_warp_no_adapter in eval15+disp50
- geometry_diagnostic_combo: base RGB included (weak+base_small) + xy embedding + LayerNorm + token centering + far-scene InfoNCE 0.5 only; no geometry aux reconstruction loss (sub1 diagnostic 2027-01-01, Lee resume order 09:41 KST); hook tuple-output fix for single blocks
- token_counts: {'raw': 448, 'geometry': 736, 'pose': 16}
- adapter: Spatial Adapter cross-attention, double early/mid/late + single early/mid/late hooks, zero-init output, gate init 0.5
- sites: {'double_blocks': [2, 9, 15], 'single_blocks': [4, 18, 31], 'n_double': 19, 'n_single': 38}
- params_branch: 1072704
- params_adapter: 44180998
- training: flow-matching velocity, mask-composite latent (prev hint inside mask / GT outside observed), target noise-GT, sigma 0.3/0.5 jitter, mask token weight 1+3*frac, branch dropout 0.25, partial init from prev O2 checkpoint (pose new), GT/base/prev latent caches, text encoders deleted
- steps: 500
- accum: 2
- lr_branch: 0.0002
- lr_adapter: 0.0001
- dropout: 0.25
- seed: 0
- train_frames: 600
- latent_cache_sec: 0.0
- train_sec: 341.4
- infer_sec_per_frame: {'eval15_prev_none': 0.415, 'eval15_prev_none_s05': 0.418, 'eval15_prev_none_no_adapter': 0.4, 'eval15_prev_warp_s03': 0.427, 'eval15_prev_warp_s05': 0.415, 'eval15_prev_warp_no_adapter': 0.402, 'eval15_prev_shuffle': 0.418, 'eval15_prev_nowarp': 0.416, 'eval15_noise_only': 0.413, 'eval15_gt_prev_oracle': 0.442, 'eval15_all_remove': 0.418, 'eval15_all_shuffle': 0.421, 'eval15_remove_raw': 0.427, 'eval15_shuffle_raw': 0.422, 'eval15_remove_geometry': 0.419, 'eval15_shuffle_geometry': 0.42, 'eval15_remove_pose': 0.417, 'eval15_shuffle_pose': 0.419, 'disp50_prev_none': 0.411, 'disp50_prev_warp_s03': 0.426, 'disp50_prev_warp_s05': 0.427, 'disp50_prev_seg8_s03': 0.434, 'disp50_prev_shuffle': 0.418, 'disp50_prev_nowarp': 0.423, 'disp50_noise_only': 0.431, 'disp50_prev_warp_no_adapter': 0.41, 'disp50_all_remove': 0.425, 'disp50_all_shuffle': 0.429}
- pcache: /mnt/hdd/suhlee/v-orv-probe-20261231/probe3_parallel/pcache
- supervision_render: 768x432 cache continuity, not native 1920

## eval15 지표 (768x432, feather48_a30 + ego)
| arm | SSIM | PSNR | edge F1 | hole PSNR | motion ratio |
|---|---|---|---|---|---|
| input | 0.6788 | 20.013 | 0.5237 | 18.51 | - |
| prev_none | 0.6863 | 20.1988 | 0.5036 | 18.7404 | - |
| prev_none_s05 | 0.6863 | 20.1988 | 0.5036 | 18.7404 | - |
| prev_none_no_adapter | 0.6832 | 20.0944 | 0.515 | 18.6088 | - |
| prev_warp_s03 | 0.6857 | 20.2418 | 0.4907 | 18.7899 | - |
| prev_warp_s05 | 0.6857 | 20.2418 | 0.4907 | 18.7899 | - |
| prev_warp_no_adapter | 0.6812 | 20.1408 | 0.4997 | 18.6568 | - |
| prev_shuffle | 0.6852 | 20.3241 | 0.4856 | 18.8887 | - |
| prev_nowarp | 0.6855 | 20.2434 | 0.49 | 18.7911 | - |
| noise_only | 0.5222 | 19.8581 | 0.4958 | 18.3629 | - |
| gt_prev_oracle | 0.685 | 20.6268 | 0.4981 | 19.2404 | - |
| all_remove | 0.6855 | 20.2318 | 0.4898 | 18.7817 | - |
| all_shuffle | 0.6857 | 20.2387 | 0.4904 | 18.7857 | - |
| remove_raw | 0.6857 | 20.2417 | 0.4907 | 18.7898 | - |
| shuffle_raw | 0.6857 | 20.2416 | 0.4904 | 18.7896 | - |
| remove_geometry | 0.6857 | 20.2412 | 0.4896 | 18.7898 | - |
| shuffle_geometry | 0.6857 | 20.2389 | 0.4903 | 18.786 | - |
| remove_pose | 0.6857 | 20.2423 | 0.4903 | 18.7905 | - |
| shuffle_pose | 0.6857 | 20.2418 | 0.4905 | 18.7898 | - |

## disp50 지표 (768x432, feather48_a30 + ego)
| arm | SSIM | PSNR | edge F1 | hole PSNR | motion ratio |
|---|---|---|---|---|---|
| input | 0.6891 | 20.1511 | 0.6123 | 17.5291 | 0.863 |
| prev_none | 0.6892 | 20.2192 | 0.6057 | 17.628 | 0.8438 |
| prev_warp_s03 | 0.6891 | 20.2328 | 0.6055 | 17.6512 | 0.8378 |
| prev_warp_s05 | 0.6891 | 20.2328 | 0.6055 | 17.6512 | 0.8378 |
| prev_seg8_s03 | 0.689 | 20.2382 | 0.6053 | 17.6584 | 0.8393 |
| prev_shuffle | 0.6889 | 20.2411 | 0.6049 | 17.6629 | 0.8403 |
| prev_nowarp | 0.6891 | 20.2236 | 0.6053 | 17.6326 | 0.8365 |
| noise_only | 0.6536 | 20.3902 | 0.6411 | 17.8767 | 0.9405 |
| prev_warp_no_adapter | 0.6876 | 20.1152 | 0.6061 | 17.4477 | 0.8432 |
| all_remove | 0.6894 | 20.3096 | 0.6056 | 17.7911 | 0.8377 |
| all_shuffle | 0.6891 | 20.2326 | 0.6053 | 17.6509 | 0.8378 |

## 대조군 차이 (eval15 SSIM, fusion - 대조군)
- prev_warp_s03-input: +0.0069
- prev_warp_s03-prev_none: -0.0006
- prev_warp_s03-prev_none_s05: -0.0006
- prev_warp_s03-prev_none_no_adapter: +0.0025
- prev_warp_s03-prev_warp_s05: +0.0000
- prev_warp_s03-prev_warp_no_adapter: +0.0045
- prev_warp_s03-prev_shuffle: +0.0005
- prev_warp_s03-prev_nowarp: +0.0002
- prev_warp_s03-noise_only: +0.1635
- prev_warp_s03-gt_prev_oracle: +0.0007
- prev_warp_s03-all_remove: +0.0002
- prev_warp_s03-all_shuffle: +0.0000
- prev_warp_s03-remove_raw: +0.0000
- prev_warp_s03-shuffle_raw: +0.0000
- prev_warp_s03-remove_geometry: +0.0000
- prev_warp_s03-shuffle_geometry: +0.0000
- prev_warp_s03-remove_pose: +0.0000
- prev_warp_s03-shuffle_pose: +0.0000

## 게이트 점검 (기존 O2 게이트)
- eval15_delta_ssim_vs_input_ge_0.01: False
- eval15_delta_ssim_vs_prev_none_ge_0.01: False
- eval15_edge_retention_vs_input_ge_0.80: True
- disp50_ssim_not_below_input: True
- prev_beats_remove_and_far_shuffle_eval15: False
- prev_beats_remove_and_far_shuffle_disp50: False
- fusion_beats_all_remove_and_all_shuffle_eval15: False

## 해석 시 주의
- 점수 이득이 흐림(blur)으로 산 것인지 edge F1과 영상의 배경 움직임(motion ratio)을 같이 봐야 한다.
- strength 0.3 + feather48_a30 합성은 생성본을 30%까지만 섞으므로, adapter 효과가 점수에 작게 나타날 수 있다. raw 생성본은 fusion arm PNG와 별도로 저장했다.
- 학습 sigma 분포는 추론 구간(낮은 sigma)에 70%를 둔 설계 선택이다. 균일 sigma와의 비교는 별도 팔이 필요하다.

## 파일
- /mnt/hdd/suhlee/o2-prev-reinsert-20270101/out/media/contact_o2_prev_reinsert.jpg
- /mnt/hdd/suhlee/o2-prev-reinsert-20270101/out/media/gt_vs_prev_warp_s03.mp4
- /mnt/hdd/suhlee/o2-prev-reinsert-20270101/out/media/gt_vs_prev_none.mp4
- /mnt/hdd/suhlee/o2-prev-reinsert-20270101/out/media/gt_vs_prev_seg8_s03.mp4
- /mnt/hdd/suhlee/o2-prev-reinsert-20270101/out/adapter_final.pt
- /mnt/hdd/suhlee/o2-prev-reinsert-20270101/out/summary.json
- /mnt/hdd/suhlee/o2-prev-reinsert-20270101/out/report.md
- /mnt/hdd/suhlee/o2-prev-reinsert-20270101/out/finals
- /mnt/hdd/suhlee/o2-prev-reinsert-20270101/out/raw_cand
