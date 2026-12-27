# 서브1 G안 맑음 개선 24개 사진·영상

사진: 대표 6장 × GT | 본체 | 해당 팔 (시간 평활만 표시 구간 6장, 대표 프레임 결과 없음)
영상: 표시50 연속 구간 GT | 해당 팔 2분할, H.264/yuv420p/faststart, 1024×288, 5초
원본: 서브1 확정 평가 이미지 재사용(재렌더 없음), tar SHA-256 일치 확인. 깊이 Space 로그 #76에 사진·영상 첨부.

| # | 항목 | 팔 | 사진 | 영상 |
|---|---|---|---|---|
| 1 | 데이터 확장 | data_all800 | contact_sheet_data_all800.jpg | gt_vs_data_all800.mp4 |
| 2 | 입력 특징 추가 | input_feat36 | contact_sheet_input_feat36.jpg | gt_vs_input_feat36.mp4 |
| 3 | 동적 물체 제거 | dyn_z015 | contact_sheet_dyn_z015.jpg | gt_vs_dyn_z015.mp4 |
| 4 | 신뢰도 가중 | conf_age_decay | contact_sheet_conf_age_decay.jpg | gt_vs_conf_age_decay.mp4 |
| 5 | 지면/비지면 분리 | ground_fill_only | contact_sheet_ground_fill_only.jpg | gt_vs_ground_fill_only.mp4 |
| 6 | 파인튜닝 | ft_clear800 | contact_sheet_ft_clear800.jpg | gt_vs_ft_clear800.mp4 |
| 7 | 헤드 크기 | wide256_800 / scratch128_800 | contact_sheet_wide256_800.jpg / contact_sheet_scratch128_800.jpg | gt_vs_wide256_800.mp4 / gt_vs_scratch128_800.mp4 |
| 8 | 손실 가중치 | loss_edge8 | contact_sheet_loss_edge8.jpg | gt_vs_loss_edge8.mp4 |
| 9 | 누적 장수 | accum1 | contact_sheet_accum1.jpg | gt_vs_accum1.mp4 |
| 10 | 투명도 조절 | op015_n4 | contact_sheet_op015_n4.jpg | gt_vs_op015_n4.mp4 |
| 11 | 시간 평활 | temporal_ema03 | contact_sheet_temporal_ema03.jpg | gt_vs_temporal_ema03.mp4 |
| 12 | 색 보정 | color_gamma09 | contact_sheet_color_gamma09.jpg | gt_vs_color_gamma09.mp4 |
| 13 | 점 밀도 조절 | density_half | contact_sheet_density_half.jpg | gt_vs_density_half.mp4 |
| 14 | 가우시안 크기 상한 | scale08 | contact_sheet_scale08.jpg | gt_vs_scale08.mp4 |
| 15 | 해상도 | res_1024 | contact_sheet_res_1024.jpg | gt_vs_res_1024.mp4 |
| 16 | 증강 | augment800 | contact_sheet_augment800.jpg | gt_vs_augment800.mp4 |
| 17 | 앙상블 | ens_img3 | contact_sheet_ens_img3.jpg | gt_vs_ens_img3.mp4 |
| 18 | 학습률/배치 | lr_high | contact_sheet_lr_high.jpg | gt_vs_lr_high.mp4 |
| 19 | 노출 보정 | exp105 | contact_sheet_exp105.jpg | gt_vs_exp105.mp4 |
| 20 | 후처리 샤프닝 | sharpen | contact_sheet_sharpen.jpg | gt_vs_sharpen.mp4 |
| 21 | 그림자 처리 | shadow_lift | contact_sheet_shadow_lift.jpg | gt_vs_shadow_lift.mp4 |
| 22 | 하늘 처리 | sky_fill | contact_sheet_sky_fill.jpg | gt_vs_sky_fill.mp4 |
| 23 | 깊이 노이즈 | depth_noise800 | contact_sheet_depth_noise800.jpg | gt_vs_depth_noise800.mp4 |
| 24 | 카메라 보정 오차 | calib_jitter800 | contact_sheet_calib_jitter800.jpg | gt_vs_calib_jitter800.mp4 |
