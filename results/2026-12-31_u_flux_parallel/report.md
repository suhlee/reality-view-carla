# 서브1 U안 FLUX schnell 병렬 인코더 fusion 결과 (2026-12-31)

## 쉬운 결론

U 병렬 인코더 fusion은 대표15 SSIM 0.3750, 표시50 0.3115로 게이트(F2 기준 0.6230/0.5883 + 0.01)에 크게 못 미쳤다. 채널 추가 대조군(channel_add) 0.3999/0.3403보다도 낮았다.

입력 사용 증거도 없다. 표시50에서 fusion 0.3115인데 모든 branch를 제거한 remove_all이 0.3239, remove_rgb 0.3221, remove_geom 0.3192로 정상 입력보다 높았다. fusion이 remove와 shuffle을 모두 이겨야 한다는 기준을 통과하지 못했다.

## 조건

- 병렬 branch: 원본 어안 RGB(DINOv2 ViT-S/14 동결 + 어안 CNN), 깊이·기하(atlas mask/count/rain/ego/xy CNN), 시간(이전 생성 latent 토큰), 진단(semantic/map/instance/box 하위 인코더).
- Spatial Adapter: spatial query cross-attention 2회, FLUX double block 0/6/12/18 + single block 0/12/24/37에 반복 주입.
- 이전 dedicated-encoder fusion 실행은 2026-12-31 15:52에 2600/3000 step에서 중단됐고 평가·미디어는 없다. 다른 사용자 VRAM 사용으로 guard가 한 번 종료한 기록이 summary에 남아 있다.
- zero stage는 2026-12-31 18:54에 시작돼 이 기록 시점에는 실행 중이며 결과는 아직 없다.

## 결과

| arm | 대표15 SSIM | 표시50 SSIM | 대표15 edge F1 | 표시50 edge F1 |
|---|---:|---:|---:|---:|
| fusion | 0.3750 | 0.3115 | 0.1800 | 0.1380 |
| channel_add 대조군 | 0.3999 | 0.3403 | 0.1310 | 0.0905 |
| 게이트 기준(F2+0.01) | 0.6330 | 0.5983 | - | - |

표시50 branch 대조군: remove_rgb 0.3221, shuffle_rgb 0.3140, remove_geom 0.3192, shuffle_geom 0.3127, remove_temporal 0.3105, shuffle_temporal 0.3114, remove_diag 0.3078, shuffle_diag 0.3108, remove_all 0.3239, shuffle_all 0.3142.

## 왜 게이트를 놓쳤나

fusion이 채널 대조군보다 낮고 branch를 전부 제거하면 오히려 오르므로, 병렬 토큰이 생성기를 장면 위치에 맞게 이끌지 못하고 방해 신호로 작용한 것으로 봐야 한다. V probe3, C 병렬과 같은 패턴이라 구조 이름보다 위치 신호와 합성·주입 방식이 병목이라는 증거가 쌓였다.

## 파일

- `u_flux_parallel.py`, `u_flux_schnell.py`: 서브1 원본과 SHA-256 일치 확인 후 복사.
- `summary_parallel.json`: 서브1 원본 summary(행 단위 포함), `summary_small.json`: 핵심 수치만 추린 복사본.
- 미디어·가중치는 커밋에서 제외했다.
