# O2 이전 생성 화면 재투입 결과 재료 (raw+geometry+pose)
## 쉬운 설명
- 병렬 인코더: 어안 RGB, 깊이·기하, 시간, 진단용 카메라 semantic을 각각 따로 읽는 4개 branch가 동시에 동작한다. 어느 branch도 다른 branch 입력을 받지 않는다.
- Spatial Adapter: branch 토큰을 FLUX 내부 블록 6곳(double early/mid/late + single early/mid/late)에 cross-attention으로 반복 주입하는 작은 학습 모듈이다. FLUX 본체는 frozen(학습 안 함)이다.
- remove 대조군: branch 토큰을 학습된 빈 토큰으로 교체. shuffle 대조군: 다른 장면의 branch 토큰으로 교체. fusion이 둘 다 이겨야 그 입력을 실제로 쓴다는 증거다.
- diag branch의 camera semantic은 실차 입력이 아닌 진단용 추가 입력이다. map/instance/actor-box는 캐시에 없어 포함하지 않았다.
## 조건
- server: sub2
- vram_free_start_mib: 96151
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
- pretrain_diagnostics: {'geometry_cosine_attempts': [{'attempt': 0, 'cosine_geometry': 0.9719511866569519, 'base_rgb_channel_scale_cum': 1.0}, {'attempt': 1, 'cosine_geometry': 0.9601994752883911, 'base_rgb_channel_scale_cum': 2.0}, {'attempt': 2, 'cosine_geometry': 0.9414087533950806, 'base_rgb_channel_scale_cum': 4.0}], 'semantic_cosine_attempts': [{'attempt': 0, 'cosine_semantic': 0.9900143146514893, 'fix': 'none'}, {'attempt': 1, 'cosine_semantic': 0.5828514099121094, 'fix': 'position-mean centering from 64 train scenes + LayerNorm->centering->xy'}], 'semantic_dense_cosine_attempts': [{'attempt': 0, 'cosine_semantic_dense': 0.9991235733032227, 'fix': 'none'}, {'attempt': 1, 'cosine_semantic_dense': 0.683262050151825, 'fix': 'resampler q/k weight x10 (attention sharpening)'}, {'attempt': 2, 'cosine_semantic_dense': 0.547343373298645, 'fix': 'dense position-mean centering from 64 train scenes + LayerNorm'}], 'caps': {'sem_rms_cap': 0.15, 'geom_rms_cap': 0.15, 'attn_rms_cap': 0.15, 'sem_dense_weight': 1.0}, 'geometry_cosine_target_le_0.95': True, 'diagnostic_arm': 'semantic-only diagnostic branch enabled (Lee 2027-01-02, camera semantic cache aligned on sub2); instance/actor-box BLOCKED: aligned cache absent (no READY_3DIAG_ALIGNED), no partial/substitute data', 'rgb_weight': 1.0, 'geom_weight': 2.0, 'cosine_raw': 0.9160151481628418, 'far_gap_raw': 0.23904579877853394, 'cosine_geometry': 0.9414087533950806, 'far_gap_geometry': 0.17346152663230896, 'cosine_pose': 0.999320387840271, 'far_gap_pose': 0.016632799059152603, 'cosine_register': 0.8088302612304688, 'far_gap_register': 0.35438159108161926, 'cosine_time': 0.761151134967804, 'far_gap_time': 0.3185047507286072, 'cosine_semantic': 0.5828514099121094, 'far_gap_semantic': 0.46874770522117615, 'adapter_output_cosine_all': 0.8288121819496155, 'adapter_output_cosine_raw': 0.917422354221344, 'adapter_output_cosine_geometry': 0.942725658416748, 'adapter_output_cosine_pose': 0.998557448387146, 'adapter_output_cosine_register': 0.8082401752471924, 'adapter_output_cosine_time': 0.7683457136154175, 'adapter_output_cosine_semantic': 0.5862346887588501, 'cosine_semantic_dense': 0.547343373298645, 'far_gap_semantic_dense': 0.7346208095550537, 'cosine_geometry_dense': 0.7270854711532593, 'far_gap_geometry_dense': 0.5573805570602417, 'grad_raw': 4.113778017242589e-05, 'grad_geometry': 0.0009566429043004523, 'grad_register': 5.794006089202474e-08, 'grad_pose': 2.2123555148650674e-05, 'grad_time': 0.00017419067534522317, 'grad_semantic': 0.004822791521694405, 'grad_ratio_geometry_over_raw': 23.25460684292531, 'grad_note': 'rgb_weight=0 arm: raw/register gradient 0 by design (channel closed), not a collapse', 'grad_ratio_semantic_over_geometry': 5.041370714207183, 'grad_ratio_semantic_over_raw': 117.23509390832561, 'attention_entropy': None, 'overfit8_loss_first': 0.22336451709270477, 'overfit8_loss_last': 0.11934186518192291, 'overfit8_reduction_frac': 0.46570804201460747, 'attention_entropy_proxy': 1.945960521697998, 'attention_entropy_proxy_normalised': 0.25697718780004675, 'pose_cosine_note': 'pose rig near-constant across scenes; cosine ~1 by construction, excluded from >=0.99 abort, recorded only; content branches raw/geometry/register/time/semantic are gated', 'gate_checks': {'cosine_le_0.95': {'raw': True, 'geometry': True, 'register': True, 'time': True, 'semantic': True}, 'cosine_ge_0.99_ban': {'raw': False, 'geometry': False, 'register': False, 'time': False, 'semantic': False}, 'entropy_norm_le_0.95': True, 'overfit8_reduction_ge_0.30': True, 'far_gap_ge_0.005': {'raw': True, 'geometry': True, 'pose': True, 'register': True, 'time': True, 'semantic': True}, 'grad_ratio_geometry_over_raw_0.2_5': False, 'grad_ratio_semantic_over_geometry_0.2_5': False, 'cosine_semantic_dense_le_0.95': True, 'adapter_output_cosine_semantic_le_0.95': True, 'grad_note': 'gradient ratios from token-MSE diagnostic loss, not training loss; recorded gate, only cosine>=0.99 bans main training'}}
- sem_dense_design: semantic_completed+uncertainty dedicated encoder -> pos-mean centred tokens -> learned spatial resampler (output-grid xy queries) -> 27x48 dense map -> separate sem_film FiLM head at middle sites e1/e2; NOT geometric projection (no output-view semantic cache/intrinsics in pcache); geometry dense separate head/cap; layer OFF = ctx tokens only, dense FiLM inactive (control)
- caps: {'sem_rms_cap': 0.15, 'geom_rms_cap': 0.15, 'attn_rms_cap': 0.15, 'sem_dense_weight': 1.0}
- references: O2 sem no_feather fusion(prev_warp) 0.6224 prev_none 0.6584 hole 24.328; O3 ON prev_none 0.6596 hole 22.1321 OFF 0.6487; X2 best rgblow_on 0.6600 hole 21.898 (2027-01-02)
- adapter_delivery: raw+geometry+pose+register+time+semantic separate channels; prev never adapter and no prev hint in train/main eval; branch dropout 0.25 closes token+dense per branch; remove/far-shuffle/counterfactual + sem_dense_off/only separation; injection RMS/hidden RMS pre/post cap logged per site (attn, geometry film, semantic film e1/e2); layer ON=hooks+dense FiLM, OFF=ctx tokens only
- geometry_diagnostic_combo: base RGB included (weak+base_small) + xy embedding + LayerNorm + token centering + far-scene InfoNCE 0.5 only; no geometry aux reconstruction loss (sub1 diagnostic 2027-01-01, Lee resume order 09:41 KST); hook tuple-output fix for single blocks
- token_counts: {'raw': 448, 'geometry': 736, 'pose': 16, 'register': 8, 'time': 288, 'semantic': 448}
- adapter: Spatial Adapter cross-attention, double early/mid/late + single early/mid/late hooks, zero-init output, gate init 0.5
- sites: {'double_blocks': [2, 9, 15], 'single_blocks': [4, 18, 31], 'n_double': 19, 'n_single': 38}
- params_branch: 1935008
- params_adapter: 47867398
- training: flow-matching velocity, mask-composite latent (prev hint inside mask / GT outside observed), target noise-GT, sigma 0.3/0.5 jitter, mask token weight 1+3*frac, branch dropout 0.25, partial init from prev O2 checkpoint (pose new), GT/base/prev latent caches, text encoders deleted
- steps: 500
- accum: 2
- lr_branch: 0.0002
- lr_adapter: 0.0001
- dropout: 0.25
- seed: 1
- train_frames: 600
- latent_cache_sec: 0.0
- train_sec: 347.0
- infer_sec_per_frame: {'eval15_prev_none': 0.444, 'eval15_prev_warp_no_adapter': 0.439, 'eval15_prev_warp_s03': 0.452, 'eval15_all_remove': 0.446, 'eval15_all_shuffle': 0.458, 'eval15_remove_register': 0.443, 'eval15_shuffle_register': 0.462, 'eval15_remove_geometry': 0.448, 'eval15_shuffle_geometry': 0.457, 'eval15_prev_shuffle': 0.476, 'eval15_remove_raw': 0.465, 'eval15_shuffle_raw': 0.512, 'eval15_remove_pose': 0.443, 'eval15_shuffle_pose': 0.466, 'eval15_remove_time': 0.443, 'eval15_shuffle_time': 0.455, 'eval15_remove_semantic': 0.448, 'eval15_shuffle_semantic': 0.456, 'eval15_sem_dense_off': 0.459, 'eval15_sem_dense_only': 0.445, 'disp50_prev_none': 0.461, 'disp50_all_remove': 0.447, 'disp50_all_shuffle': 0.453}
- pcache: /mnt/hdd/suhlee/v-orv-probe-20261231/probe3_parallel/pcache
- supervision_render: 768x432 cache continuity, not native 1920

## eval15 지표 (768x432, feather48_a30 + ego)
| arm | SSIM | PSNR | edge F1 | hole PSNR | motion ratio |
|---|---|---|---|---|---|
| input | 0.6788 | 20.013 | 0.5237 | 18.51 | - |
| prev_none | 0.6469 | 19.8878 | 0.5087 | 18.5294 | - |
| prev_warp_no_adapter | 0.5919 | 18.6159 | 0.4924 | 17.2625 | - |
| prev_warp_s03 | 0.6045 | 18.9573 | 0.4688 | 17.666 | - |
| all_remove | 0.6349 | 19.6208 | 0.547 | 18.2113 | - |
| all_shuffle | 0.6474 | 19.8864 | 0.5089 | 18.5237 | - |
| remove_register | 0.6469 | 19.8857 | 0.5079 | 18.5256 | - |
| shuffle_register | 0.6469 | 19.8822 | 0.508 | 18.5233 | - |
| remove_geometry | 0.6391 | 19.7329 | 0.5397 | 18.3418 | - |
| shuffle_geometry | 0.6473 | 19.8938 | 0.5064 | 18.5322 | - |
| prev_shuffle | 0.567 | 17.8524 | 0.4259 | 16.5769 | - |
| remove_raw | 0.6466 | 19.8879 | 0.5127 | 18.5283 | - |
| shuffle_raw | 0.647 | 19.8877 | 0.5082 | 18.5282 | - |
| remove_pose | 0.6469 | 19.8873 | 0.5051 | 18.5285 | - |
| shuffle_pose | 0.6468 | 19.8885 | 0.508 | 18.5313 | - |
| remove_time | 0.6469 | 19.8873 | 0.5096 | 18.5306 | - |
| shuffle_time | 0.647 | 19.886 | 0.5084 | 18.5268 | - |
| remove_semantic | 0.6466 | 19.8691 | 0.5099 | 18.5027 | - |
| shuffle_semantic | 0.6471 | 19.8858 | 0.5093 | 18.5279 | - |
| sem_dense_off | 0.6469 | 19.8878 | 0.5087 | 18.5294 | - |
| sem_dense_only | 0.6466 | 19.8691 | 0.5099 | 18.5027 | - |

## disp50 지표 (768x432, feather48_a30 + ego)
| arm | SSIM | PSNR | edge F1 | hole PSNR | motion ratio |
|---|---|---|---|---|---|
| input | 0.6891 | 20.1511 | 0.6123 | 17.5291 | 0.863 |
| prev_none | 0.641 | 19.9191 | 0.6046 | 17.2954 | 0.8479 |
| all_remove | 0.6319 | 19.4719 | 0.6184 | 16.6716 | 0.9536 |
| all_shuffle | 0.641 | 19.9152 | 0.604 | 17.2894 | 0.8482 |

## 대조군 차이 (eval15 SSIM, fusion - 대조군)
- prev_none-input: -0.0319
- prev_none-prev_warp_no_adapter: +0.0550
- prev_none-prev_warp_s03: +0.0424
- prev_none-all_remove: +0.0120
- prev_none-all_shuffle: -0.0005
- prev_none-remove_register: +0.0000
- prev_none-shuffle_register: +0.0000
- prev_none-remove_geometry: +0.0078
- prev_none-shuffle_geometry: -0.0004
- prev_none-prev_shuffle: +0.0799
- prev_none-remove_raw: +0.0003
- prev_none-shuffle_raw: -0.0001
- prev_none-remove_pose: +0.0000
- prev_none-shuffle_pose: +0.0001
- prev_none-remove_time: +0.0000
- prev_none-shuffle_time: -0.0001
- prev_none-remove_semantic: +0.0003
- prev_none-shuffle_semantic: -0.0002
- prev_none-sem_dense_off: +0.0000
- prev_none-sem_dense_only: +0.0003

## 게이트 점검 (기존 O2 게이트)
- gate_eval15_ssim_target_0.6888_note: Q15 representative 0.6866 + 0.01 approx = 0.6888 (task-specified); no-feather hole-only generation expected below feather scores, hole L1/gap primary
- eval15_main_ssim_ge_0.6888: False
- eval15_delta_ssim_vs_input_ge_0.01: False
- eval15_edge_retention_vs_input_ge_0.80: True
- disp50_ssim_not_below_input: False
- fusion_beats_all_remove_and_all_shuffle_eval15: False
- hole_mae_main: 22.961
- hole_mae_input: 22.8467
- hole_mae_all_remove: 23.5767
- hole_mae_all_shuffle: 22.9842
- hole_gap_remove_minus_main: 0.6157
- hole_gap_shuffle_minus_main: 0.0232
- prev_warp_diagnostic_ssim: 0.6045
- o2_no_feather_reference: O2 rgbexist ON sem no_feather fusion(prev_warp) 0.6224, prev_none 0.6584, hole_mae 24.328 (2027-01-02)
- sem_rms_cap: 0.15
- hole_mae_remove_semantic: 23.036
- hole_mae_shuffle_semantic: 22.9677
- hole_mae_sem_dense_off: 22.961
- hole_mae_sem_dense_only: 23.036
- sem_gap_remove_minus_main_hole: 0.075
- sem_gap_shuffle_minus_main_hole: 0.0067
- sem_dense_contrib_ssim_main_minus_dense_off: 0.0
- sem_dense_contrib_hole_dense_off_minus_main: 0.0
- fusion_beats_semantic_remove_and_shuffle_eval15: False

## 해석 시 주의
- 점수 이득이 흐림(blur)으로 산 것인지 edge F1과 영상의 배경 움직임(motion ratio)을 같이 봐야 한다.
- strength 0.3 + feather48_a30 합성은 생성본을 30%까지만 섞으므로, adapter 효과가 점수에 작게 나타날 수 있다. raw 생성본은 fusion arm PNG와 별도로 저장했다.
- 학습 sigma 분포는 추론 구간(낮은 sigma)에 70%를 둔 설계 선택이다. 균일 sigma와의 비교는 별도 팔이 필요하다.

## 파일
- /home/suhlee/suhlee/o2-sem-dense-20270102/out_cap015_off/media/contact_o2_prev_reinsert.jpg
- /home/suhlee/suhlee/o2-sem-dense-20270102/out_cap015_off/media/gt_vs_prev_none.mp4
- /home/suhlee/suhlee/o2-sem-dense-20270102/out_cap015_off/media/gt_vs_all_remove.mp4
- /home/suhlee/suhlee/o2-sem-dense-20270102/out_cap015_off/media/gt_vs_all_shuffle.mp4
- /home/suhlee/suhlee/o2-sem-dense-20270102/out_cap015_off/adapter_final.pt
- /home/suhlee/suhlee/o2-sem-dense-20270102/out_cap015_off/summary.json
- /home/suhlee/suhlee/o2-sem-dense-20270102/out_cap015_off/report.md
- /home/suhlee/suhlee/o2-sem-dense-20270102/out_cap015_off/finals
- /home/suhlee/suhlee/o2-sem-dense-20270102/out_cap015_off/raw_cand
