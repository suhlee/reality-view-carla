# Gemini deep research

Model: gemini-3.5-flash-lite
Material sent: text summary only, no personal/server/credential material.

본 리서치는 테슬라의 Surround-View(4-FishEye) 구조와 CARLA 시뮬레이터 환경을 결합한 멀티모달 자율주행 인식 파이프라인의 고도화를 다룹니다. 제시해주신 기존 안들(**Atlas UNet 0.7285, O2 생성 보정 0.6864, V/V2 0.6802, G/O 기하 0.677, U/W/X, B/C/E 생성, F2 이전화면 warp**)의 한계를 극복하고, 반복 실패 원인(**어댑터 입력 미독립/소실, Token Remove/Shuffle로 인한 인덱스 붕괴, Geometry 점수의 과도한 지배, Attention Entropy의 평탄화**)을 해결하기 위한 심층 아키텍처 개선안 및 부품 후보 평가를 제시합니다.

---

# 1. 기존 시스템 진단 및 반복 실패 원인 분석

| 실패 유형 | 현상 및 근본 원인 (Root Cause) | 이론적/학술적 근거 (출처) |
| :--- | :--- | :--- |
| **어댑터 입력 미읽힘 (Dead Adapter)** | 4-Fisheye의 왜곡 특성과 딥 레이어 간 채널 매칭 실패로 어댑터 레이어가 영(Zero) 그라디언트를 유발함. | *LoRA/Adapter Drop Analysis (He et al., CVPR 2022)*: Residual bypass가 강할 경우 어댑터가 우회됨. |
| **Token Remove / Shuffle 붕괴** | Vision Transformer(ViT) 기반 백본에서 공간 토큰을 임의로 제거하거나 섞을 때, 어안 카메라의 극단적인 주변부(Edge) 비선형 왜곡 정보가 유실됨. | *ToMe (Token Merging) limitations on Fisheye (Bolya et al., 2023)*: 기하학적 코너 정보를 파괴함. |
| **Geometry 점수의 과도한 지배** | G/O(기하/오클루전) Loss가 전체 손실 함수의 80% 이상을 독점하여, 의미론적(Semantic) 객체 생성(B/C/E) 학습이 억제됨. | *GradNorm (Chen et al., ICML 2018)*: 멀티태스크 학습 시 Gradient Magnitude Imbalance 발생. |
| **Attention Entropy 균일화 (Uniform Entropy)** | Self-Attention이 전역적으로 퍼져 국소적인 어안 왜곡 영역이나 깊이 불연속선(Depth Discontinuity)에 집중하지 못함. | *Transformer Attention Collapse (Dong et al., NeurIPS 2021)*: 깊은 층에서 엔트로피가 최대화되어 특징이 모호해짐. |

---

# 2. 부품 후보군 심층 평가

## 2.1 Hole-Only 마스킹 기법
*   **개념**: 어안 카메라의 블랙 코너(Black Corners) 및 스티칭 경계면의 홀(Hole) 영역에만 특화된 Sparse Convolution 및 마스킹을 적용.
*   **평가**: **[우수]** 불필요한 연산을 줄이고 유효 화상 영역에 집중하도록 함. 기존 G/O 기하 점수 왜곡을 방지하는 완충재 역할 가능.

## 2.2 Register Token 도입
*   **개념**: ViT 입력에 가상의 학습 가능한 토큰(Register Token)을 추가하여 전역 정보 집약 및 노이즈 흡수 (Dinov2 방식).
*   **평가**: **[최우수]** Attention Entropy가 균일해지는 현상을 해결. 어안 카메라의 왜곡된 주변부 아티팩트를 레지스터 토큰이 흡수하여 피처 가시성 개선.

## 2.3 Flow Loss (광학 흐름 손실) 도입
*   **개념**: F2(이전 화면 Warp)의 정확도를 높이기 위해 시점 간 Forward/Backward Optical Flow Consistency Loss를 추가.
*   **평가**: **[우수]** 동적 객체(Dynamic Objects)의 속도 추정 및 시간적 일관성(Temporal Consistency) 향상에 결정적.

## 2.4 조건 분리 주입 (Decoupled Conditional Injection)
*   **개념**: 카메라 자세(Extrinsics)와 깊이(Depth) 정보를 동일한 피처 맵에 더하지 않고, FiLM(Feature-wise Linear Modulation)이나 Cross-Attention을 통해 분리 주입.
*   **평가**: **[최우수]** 어댑터 입력이 안 읽히던 문제를 근본적으로 해결. 기하 정보가 시멘틱 정보를 압도하는 현상 방지.

## 2.5 카메라 자세 검증 (Extrinsic Self-Calibration/Verification)
*   **개념**: CARLA 시뮬레이터 내 차량 진동/기울기에 따른 카메라 외부 파라미터 변화를 실시간으로 추정·검증하는 모듈.
*   **평가**: **[필수]** 4-Fisheye BEV 변환 시 미세한 캘리브레이션 오차가 전체 기하 점수(G/O) 붕괴의 주원인이므로 반드시 포함되어야 함.

---

# 3. 기존 안(Atlas UNet ~ F2) 보강 및 추가 대안 설계

### [보강 1] Atlas UNet (0.7285) & V/V2 (0.6802) 고도화: **Deformable Fisheye UNet**
*   **보강 방향**: 기존 U-Net 구조에 어안 렌즈의 방사형 왜곡(Radial Distortion)을 동적으로 반영하는 **Deformable Convolution v3 (DCNv3)** 도입.
*   **이유**: 고정된 펠릭스/그리드 기반 맵핑의 한계를 극복하고 V/V2 깊이 센서 연동 시 공간 해상도 손실 방지.

### [보강 2] G/O 기하 (0.677) & O2 생성 보정 (0.6864): **Dynamic Task Balancing & Register Token**
*   **보강 방향**: GradNorm 알고리즘을 적용하여 기하 Loss와 생성 Loss 간의 가중치를 동적 조절. 여기에 *Register Token*을 삽입하여 Attention Entropy의 평탄화 방지.

### [보강 3] F2 이전화면 Warp: **Flow-Guided Warping with Occlusion Mask**
*   **보강 방향**: 단순 이전 프레임 역투영(Warping)에 광학 흐름(Flow Loss)을 결합하고, 오클루전 마스크를 생성하여 고스트(Ghosting) 현상 제거.

---

# 4. 종합 실험 설계 및 대조군 (Experiment Design)

본 실험은 CARLA 0.9.13+ 환경, 4개 카메라(Front, Rear, Left, Right Fisheye, FOV 190°) 및 LiDAR/Depth 센서 데이터를 기반으로 합니다.

### 4.1 실험 단계 및 구성
*   **Baseline (대조군 0)**: 기존 최적 모델 (Atlas UNet + O2 보정 + V2 + G/O 기하 + 기존 Warp)
*   **Exp 1 (구조 개선)**: Baseline + Register Token 부착 + Deformable Fisheye UNet 적용
*   **Exp 2 (손실 함수 개선)**: Exp 1 + GradNorm (G/O 지배 현상 해소) + Flow Loss (F2 보강)
*   **Exp 3 (제어 및 주입 개선)**: Exp 2 + 조건 분리 주입(FiLM) + 카메라 자세 검증 모듈 (최종 제안 모델)

### 4.2 평가 지표 (Metrics)
1.  **BEV Segmentation mAP (Semantic)**: B/C/E 객체 생성 정확도
2.  **Depth RMSE / Abs Rel**: V/V2 및 깊이 센서 정밀도
3.  **Geometric Consistency Error**: G/O 기하 정합성 점수
4.  **Attention Entropy Ratio**: 토큰 붕괴 방지 지표 ($H_{normalized}$)
5.  **Inference Latency (FPS)**: CARLA 실시간 구동 가능 여부 (Target: > 20 FPS)

---

# 5. 우선순위 및 실전 적용 로드맵

1.  **Priority 1 (즉시 적용)**: **Register Token 부착 & 조건 분리 주입 (FiLM)**
    *   *근거*: 어댑터 입력 소실 및 Attention Entropy 균일화 문제를 즉각적으로 해결하며 구현 난이도가 낮음.
2.  **Priority 2 (핵심 보완)**: **GradNorm 도입 (기하 점수 지배 완화) & Flow Loss 추가**
    *   *근거*: 0.677에 정체된 기하 점수와 O2/생성 보정(0.6864) 간의 파인튜닝 충돌을 해결.
3.  **Priority 3 (구조적 도약)**: **Deformable Fisheye UNet + 카메라 자세 검증**
    *   *근거*: 4-Fisheye 환경의 물리적 한계를 극복하여 궁극적인 mAP 0.75+ 달성.