# DriveWeave 스터디와 Reality View 적용안

날짜: 2027-01-01 KST. Lee 지시 09:14 KST.

출처: Xu et al., DriveWeave: Feed-Forward Dynamic Scene Geometry for Autonomous Driving, arXiv:2612.48186v1, 2026-12-30 제출, ICLR 2027. 프로젝트 페이지 https://jyxxxxu.github.io/Driveweave/ (Paper coming soon, Code 링크는 있으나 공개 가중치/라이선스 미확인).

## 논문이 한 것

- surround-view 비디오에서 metric depth, optical flow, 6-DoF ego-motion, 3D Gaussian primitives를 single pass feed-forward로 예측한다. per-scene optimization이 아니다.
- 4D-SyncAttn: dense 4D attention의 quadratic complexity를 view-frame register token 동기화로 줄여 global context를 모은다.
- flow-driven spatiotemporal evolution: differentiable photometric + geometric constraint를 프레임 간에 걸어 depth, motion, 3DGS rendering manifold를 시간 일관되게 묶는다.
- 결과(프로젝트 페이지): nuScenes depth Rel 10.0, Waymo 9.6; point cloud Acc nuScenes 0.53, Waymo 0.52, 96-image sequence 1.69s; unified-view render SSIM 0.92, LPIPS 0.14 (nuScenes/Waymo), GS time 0.58s.
- ablation(2차 요약, 원문 표 대조 필요): register token 추가 AUC3 78.95→82.19; full 4D attention을 4D-SyncAttn으로 교체 inference 4.61s→1.17s; flow-guided loss 추가 nuScenes TAE 17.8→12.2, AUC3 72.42→82.19, PSNR 29.8→31.2; Waymo TAE 6.9→3.2.
- point supervision 단독은 depth supervision보다 나쁘고, point를 같이 넣어도 일관되게 좋아지지 않았다는 요약이 있다.

## 우리에게 쓰는 법

분류: 새 알파벳 대안보다 부품/레시피. 특히 geometry branch와 adapter token 설계, 시간 일관성 손실에 직접 닿는다.

1. Register token 동기화: 카메라 4대 x 시간 구간마다 작은 register token을 두고 raw/geometry branch가 이를 통해 전역 맥락을 교환하게 한다. 우리 adapter entropy 0.995(거의 균일)와 geometry cosine 뭉개짐을 겨냥한다. register는 patch xy, camera ray, ego pose, yaw sin/cos, 시간, modality 임베딩을 함께 가진다.
2. Flow-guided 일관성 손실: 이전 화면 warp, depth 투영, 생성 화면 사이에 photometric/geometric consistency를 건다. 정적 배경은 ego-motion으로 옮긴 뒤 색/깊이가 맞아야 하고, 어긋나면 벌준다. MotionWorld의 관측 고정/구멍만 생성과 결합하면 생성 범위를 좁히면서 시간 흔들림을 줄인다.
3. Depth supervision 우선: point/Gaussian 위치를 직접 감독하기보다 metric depth와 rendering loss를 먼저 세운다. T-G, V 4DGS, G 계열에서 Gaussian 위치 감독 비중을 낮추는 팔을 비교한다.
4. Feed-forward Gaussian head: T atlas 빈칸, V 4DGS를 per-scene 최적화가 아니라 한 번의 forward로 Gaussian primitive를 예측하는 head로 바꾸는 설계 참고. 런타임 시점 이동 가능성과 맞는다.
5. 평가 분리: depth Rel/TAE에 해당하는 시간 정렬 오차, 경계 띠 edge retention, hole 면적, register remove/shuffle, flow loss on/off를 대표15/표시50과 함께 보고한다. fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거로 인정한다.

## 주의

- 코드/가중치 공개와 라이선스 미확인. DINOv3 기반이라는 2차 요약이 있어 본선 채택 전 라이선스 확인이 필요하다. 우리 본선은 DINOv2 유지.
- surround-view benchmark 수치이며 fisheye 190도 4대, depth sensor 조건, GT 8m 뒤 5m 위 viewpoint와 다르다. SSIM 0.92를 우리 대표15와 직접 비교하면 안 된다.
- ego-motion을 예측하지만 우리는 CARLA ego pose를 정확히 안다. 예측 ego-motion은 진단/보조로만 쓰고 알려진 pose를 대체하지 않는다.

## 제안 실험 순서

1. W/X adapter에 register token 동기화 팔 추가: register 없음 vs register, 층 주입 ON/OFF 둘 다.
2. O2 재투입/F2에 flow-guided consistency loss on/off, hole-only 생성과 결합.
3. T-G/V에서 depth supervision 우선 vs point supervision 비중 축.
4. 코드/가중치 공개 시 라이선스와 fisheye/depth 입력 슬롯을 감사한 뒤에만 도구 후보로 검토.
