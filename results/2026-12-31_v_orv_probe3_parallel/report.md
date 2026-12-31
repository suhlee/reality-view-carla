# 서브2 V안 병렬 인코더 probe3 결과

## 쉬운 결론

V안은 ORV(Open Reality View) 구조를 흉내 낸 대안이다. 공식 ORV 코드·가중치가 공개되지 않아 공식 모델을 실행한 것은 아니고, 원본 어안 4대 RGB, 깊이·기하, 시간, 진단 camera semantic을 각각 따로 읽는 병렬 인코더와 Spatial Adapter(공간 어댑터: 여러 branch 토큰을 생성기의 여러 층에 cross-attention으로 반복 주입하는 부품)를 작은 생성기에 붙여 구조만 시험했다.

병렬 구조로 바꿔도 입력 사용 증거는 나오지 않았다. 대표15에서 parallel 0.6802, 입력 화면 0.6788로 +0.0014만 올랐고 게이트 0.6888에 못 미쳤다. 더 중요하게, 모든 branch를 제거한 all_remove가 0.6806, 다른 장면 입력으로 바꾼 all_shuffle이 0.6803으로 정상 입력보다 높았다. 따라서 fusion이 remove와 shuffle을 모두 이겨야 한다는 기준을 통과하지 못했고, branch 입력이 실제로 쓰였다고 인정할 수 없다.

진단 camera semantic branch를 더한 parallel_diag도 0.6801로 parallel보다 낮았고, 표시50 0.6895로 parallel 0.6896보다 낮았다. semantic 진단 입력도 이 구조에서는 효과를 증명하지 못했다.

## 조건

- 서버: 서브2 RTX PRO 6000 97,887MiB.
- 시작 VRAM free 48,724MiB(49.8%), 30% 규칙 충족. 다른 사용자 작업은 건드리지 않았고, free<6GiB guard에서 우리 작업만 대기했다.
- 학습 600프레임, 대표15, 표시50, arm마다 2,000 step, batch 8 schedule(microbatch 2 × gradient accumulation 4).
- RGB branch: 원본 어안 1920×1080 DINOv2 ViT-S/14 토큰(728×406 resize, 카메라별 8×14 pooling) + 256×144 RGB CNN.
- 깊이·기하 branch: 어안 깊이 CNN(log depth) + mask/hole/lod/dist/prev_hole CNN. base/g RGB shortcut은 넣지 않았다.
- 시간 branch: prev_hole, hole 변화, blurred base 변화 CNN.
- 진단 branch: camera semantic embedding+CNN, parallel_diag에만 포함. map/instance/actor box는 캐시에 없어 포함하지 않았다. 목표 화면 semantic GT는 입력이 아니다.
- Spatial Adapter: camera-pose, grid-xy, modality, time embedding을 붙인 branch 토큰을 생성기 e2/e3/e4/d3/d2에 cross-attention으로 반복 주입. 생성기 stem은 좌표 grid+mask+hole만 받는다.
- branch dropout 0.15, hard-negative contrastive margin 0.02 weight 2.0.
- supervision/render 768×432 캐시 연속성 조건. 1920 점수는 1280×720 GT를 업스케일한 진단값이라 native 1920 성능 증거가 아니다.
- 합성: feather48_a30 + Model3 ego.
- heads: generation residual, Gaussian-proxy opacity/scale/color, planner displacement. 진짜 4DGS나 진짜 MeanFlow가 아니다.
- probe2는 Lee 지시로 중단됐다. weak_channel은 학습됐고 weak_fusion은 1750/2000 step에서 멈췄으며 probe2 평가 점수는 없다.

## 대표15 결과

| arm | SSIM | PSNR | edge F1 | hole MAE | 판정 |
|---|---:|---:|---:|---:|---|
| input | 0.6788 | 20.013 | 0.5237 | 22.8467 | 기준 |
| parallel | 0.6802 | 20.2258 | 0.5238 | 22.0020 | +0.0014, 게이트 0.6888 미달 |
| parallel_all_remove | 0.6806 | 20.2415 | 0.5234 | 22.1083 | 정상보다 높음 |
| parallel_all_shuffle | 0.6803 | 20.2286 | 0.5251 | 22.0234 | 정상보다 높음 |
| parallel_diag | 0.6801 | 20.2013 | 0.5240 | 22.1728 | +0.0013, 게이트 미달 |
| parallel_diag_all_remove | 0.6801 | 20.1794 | 0.5235 | 22.2737 | SSIM 동률 수준 |
| parallel_diag_all_shuffle | 0.6800 | 20.1773 | 0.5233 | 22.2873 | 정상보다 낮지만 차이 0.0001 |

branch별 대표15:

- parallel remove_rgb 0.6805, shuffle_rgb 0.6803, remove_depth_geom 0.6804, shuffle_depth_geom 0.6802, remove_temporal 0.6801, shuffle_temporal 0.6802.
- parallel_diag remove_rgb 0.6800, shuffle_rgb 0.6800, remove_depth_geom 0.6800, shuffle_depth_geom 0.6801, remove_temporal 0.6801, shuffle_temporal 0.6801, remove_diag 0.6801, shuffle_diag 0.6801.

어느 branch도 제거·교체했을 때 뚜렷이 떨어지지 않았다. 특히 RGB와 깊이·기하를 제거하면 오히려 점수가 오르는 구간이 있어, branch 토큰이 장면 위치를 정확히 알려주는 신호로 쓰이지 않았다고 봐야 한다.

## 표시50 결과

| arm | SSIM | PSNR | edge F1 | background motion ratio |
|---|---:|---:|---:|---:|
| input | 0.6891 | 20.1511 | 0.6123 | 0.8630 |
| parallel | 0.6896 | 20.3818 | 0.6118 | 0.8644 |
| parallel_all_remove | 0.6893 | 20.2900 | 0.6122 | 0.8641 |
| parallel_all_shuffle | 0.6897 | 20.3830 | 0.6118 | 0.8657 |
| parallel_diag | 0.6895 | 20.3346 | 0.6120 | 0.8643 |
| parallel_diag_all_remove | 0.6892 | 20.2612 | 0.6122 | 0.8638 |
| parallel_diag_all_shuffle | 0.6895 | 20.3328 | 0.6121 | 0.8653 |

표시50에서도 parallel_all_shuffle이 정상 parallel보다 높았다. 영상 움직임 비율은 입력과 비슷해 시간 붕괴는 아니지만, 입력 사용 증거로 볼 수는 없다.

## 왜 게이트를 놓쳤나

1. **합성 화면이 너무 강하다.** 최종 화면 대부분은 기존 기하 화면과 feather 합성이 차지하고, 생성기가 바꾸는 hole 영역이 작아 branch 차이를 SSIM이 거의 못 본다. 사진에서도 parallel, all_remove, all_shuffle, parallel_diag가 거의 같다.
2. **branch 토큰이 위치를 정확히 못 찍는다.** DINO 토큰은 카메라별 8×14로 뭉개졌고, 깊이·기하 branch도 토큰화되면서 차선·횡단보도·차량 경계 같은 얇은 위치 정보가 약해졌다.
3. **contrastive가 학습에서는 벌어졌지만 평가에서는 안 떨어졌다.** 마지막 gap은 parallel 0.06674, parallel_diag 0.06421로 margin 0.02를 넘었지만, 평가 shuffle 점수는 떨어지지 않았다. 학습 손실이 장면 구분을 만들었어도 최종 합성 화면 품질에는 연결되지 않았다.
4. **작은 생성기의 한계.** 공식 ORV의 4D foundation model, 진짜 4DGS head, 진짜 MeanFlow head가 아니라 작은 UNet residual 생성기라, 병렬 구조의 잠재력을 다 보여준 실험은 아니다.
5. **진단 semantic도 위치 신호로 약했다.** camera semantic은 어안 화면의 의미 지도라 목표 화면의 차선 위치로 바로 변환되지 않았고, parallel_diag가 parallel을 이기지 못했다.

## 사진·영상

- `media/contact_v_probe3.jpg`: GT, input, parallel, parallel_all_remove, parallel_all_shuffle, parallel_diag, parallel_diag_all_shuffle 비교. 비·교차로·차량 주변 blur가 남아 있고 arm 차이가 거의 보이지 않는다.
- `media/gt_vs_parallel.mp4`: GT | parallel, H.264 1024×288 yuv420p 10fps 50프레임.
- `media/gt_vs_parallel_diag.mp4`: GT | parallel_diag, H.264 1024×288 yuv420p 10fps 50프레임.
- SHA-256은 서브2 원본과 일치했다. contact `012adc179bde95cee6fcf90f720bb8b3280c9bafe616670f1ca9c635f7a0c01b`, parallel 영상 `910288f96b19db105ca720c63c63173c100fefe4f20716f73385b08921a3cc6a`, diag 영상 `e06697c40d7924e5f070d0cd384612742054e251f112957efea9bc832e05649a`.

## 의견

V 병렬 구조 자체를 폐기할 근거는 아니다. 다만 이 작은 생성기+feather 합성 조건에서는 병렬 인코더를 넣어도 입력 사용이 증명되지 않았다. 다음 판단은 O2 FLUX 병렬 구조에서 해야 한다. FLUX는 생성 능력이 훨씬 강하고, adapter를 FLUX 초기·중간·후기 층에 직접 주입하므로 branch 신호가 화면을 바꿀 여지가 더 크다. 그래도 O2에서도 fusion이 remove와 shuffle을 모두 이기지 못하면, 문제는 구조 이름이 아니라 합성 방식과 위치 신호 부족이라고 봐야 한다.
