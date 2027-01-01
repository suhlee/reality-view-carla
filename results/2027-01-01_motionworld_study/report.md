# MotionWorld 스터디 — Reality View 적용안

날짜: 2027-01-01
출처: Wang et al., “Rethinking 4D Occupancy Forecasting as Structured Scene Evolution”, arXiv:2612.47956v1 (2026-12-30 제출)
링크: https://arxiv.org/abs/2612.47956v1

## 한 줄 결론

MotionWorld 자체를 새 대안으로 가져오는 것보다, **부품/레시피**로 가져오는 것이 맞다.
핵심은 “전체를 생성하지 말고, 관측된 정적 배경은 ego-motion으로 옮겨 고정하고,
동적 물체는 통째로 강체 이동시키고, 생성/학습은 구멍·경계·잔차만 맡긴다”는 분해다.
이는 우리 프로젝트의 반복 실패인 “기하 화면이 점수를 지배하고 어댑터 입력은 안 읽힌다”,
“이전 화면을 넣어도 remove/shuffle이 같거나 높다”를 정면으로 겨냥한다.

## 논문이 실제로 한 것

- 입력은 RGB가 아니라 3D occupancy(점유 격자)다. 과거 5프레임 occupancy와 ego-motion으로 미래 6프레임을 예측한다.
- 정적 배경: ego-motion prior로 과거 배경을 warp(변형 이동)한다.
  - Backward warp: 미래 격자점에서 역변환으로 과거 위치를 조회한다. Forward scattering(앞으로 뿌리기)의 many-to-one 충돌을 피한다.
  - BCC(Boundary-aware Conservative Completion, 경계 인식 보수적 완성): warp 뒤 경계에 생긴 얇은 빈틈만, 경계 거리 `d_edge <= tau_edge`인 이웃 셀에, 그 셀이 비어 있을 때만 라벨을 복사한다. 기존 점유를 덮어쓰지 않는다.
- 동적 물체:
  - TIA(Trajectory Instance Association, 궤적 인스턴스 연결): 같은 클래스 연결 요소로 인스턴스를 만들고, ego 정렬한 과거 프레임과 Hungarian matching으로 sparse trajectory를 복원한다.
  - SVME(Self-Validated Motion Extrapolation, 자기 검증 운동 외삽): 정지/등속/등가속/지수평활/회전 가설을 과거 replay로 검증해 인스턴스마다 고른다.
  - 고른 운동으로 현재 인스턴스 전체를 강체(rigid) 이동시켜 모양을 보존한다.
- 합성: 정적+동적을 voxel 단위로 합치고, 겹치면 동적 라벨 우선.
- MotionWorld-Refine: 해석적 예측을 structured prior(구조 사전값)로 두고 작은 모델이 표적 수정만 학습한다.
  - 정적: voxel마다 Keep(유지)/Erase(지우기)/Write(쓰기) 행동 예측.
  - 동적: 인스턴스 위치 보정량 `delta p`를 bounded(상한 있는) 잔차로 예측, 모양은 그대로.
- 결과(Occ3D-nuScenes):
  - 학습 없는 MotionWorld: GT occupancy 입력 평균 mIoU 44.84 / IoU 55.62, 듀얼코어 CPU 265.19 FPS.
  - Refine(1.58M 파라미터): mIoU 48.66 / IoU 61.38.
  - Ablation: persistence(그대로 두기) mIoU 12.73 → whole-scene warp 41.58.
    BCC 제거 시 mIoU 44.84→44.60, IoU 55.62→55.00.
    Static Refine만으로 IoU 55.62→61.10, Dynamic Refine만으로는 55.81.
  - 한계(저자 명시): 미리 정한 운동 primitive가 비선형/상호작용 운동을 못 담고,
    정적 전파는 관측된 것만 보존하므로 가려졌거나 시야 밖이던 영역은 미래에 보여도 복원 못 한다.

주의: 265 FPS는 occupancy 격자 연산 속도다. RGB 렌더링/생성 속도가 아니므로 우리 화면 생성 FPS로 옮기면 안 된다.
GT occupancy 입력 결과는 진단 상한 성격이고, camera-predicted 입력에서는 mIoU 19.62로 크게 떨어진다.

## 우리 프로젝트에 어떻게 쓸까

분류: 새 알파벳 대안이 아니라 **부품/레시피**. 기존 안들에 얹는다.

### 1. 관측 고정 + 구멍/잔차만 생성 (가장 중요)

지금 F2/U/V2/W/X/O2 재투입은 이전 화면 warp+노이즈를 생성기 시작에 넣고 화면 전체를 다시 만들게 한다.
MotionWorld식으로 바꾸면:

- 관측 영역(깊이 투영으로 실제 본 픽셀, warp 뒤에도 유효한 픽셀)은 고정(lock)한다.
- 생성기는 hole 마스크 + 경계 띠(boundary band) 안에서만 잔차를 만든다.
- 최종 합성은 `관측 고정 영역은 기하/이전 화면, 구멍만 생성`으로 결정적으로 한다.

기대 효과: 생성기가 잘 만든 관측 영역을 망치는 일이 줄고, 어댑터 입력 사용 여부가
구멍 영역 점수로 분리 측정된다. SSIM 전체가 기하 화면에 지배되는 문제도 완화된다.

적용 우선순위: X안(어안 RGB 비중 낮음, 기하/시간/진단 강함), O2 마지막 화면 재투입, F2.
비교 팔: 전체 생성 vs hole-only 생성 vs hole+boundary 생성. 층 주입 ON/OFF 둘 다.

### 2. Backward warp + BCC를 이전 화면/atlas 이동에 적용

- 이전 생성 화면, atlas, 기하 투영을 옮길 때 forward scatter 대신 backward query를 기본으로 한다.
- BCC식 경계 채움: warp 뒤 경계에서 `tau_edge` 이내의 빈 픽셀/셀만 이웃 라벨/색을 복사하고, 관측 픽셀은 덮지 않는다.
- `tau_edge`를 축으로 쓸어(sweep) 경계 띠 두께를 정한다. 논문 ablation에서 BCC 효과는 작지만(+0.24 mIoU, +0.62 IoU) 일관됐다.

측정: 경계 띠 SSIM/edge retention, hole 면적, warp 구멍 수. 전체 SSIM만 보지 않는다.

### 3. 정적/동적 분리

- 정적 배경(도로, 건물, 차선)은 ego-motion warp로 전파한다.
- 동적 물체(다른 차, 보행자)는 통째로 강체 이동시켜 모양 붕괴를 막는다.
- 겹치면 동적 우선 합성.

본선 제약: semantic/instance GT는 진단 팔 전용이다.
본선에서는 깊이 클러스터링/시간 차분으로 동적 마스크를 추정하는 팔과,
actor box/instance 진단 팔을 분리해 비교해야 한다. 진단 팔 결과를 본선 채택 증거로 쓰지 않는다.

### 4. SVME식 운동 가설 선택 (동적 물체)

동적 물체마다 정지/등속/등가속/회전 가설을 과거 구간 replay로 검증해 고른다.
학습 없이 인스턴스별 운동을 고르는 방식이라, 생성기가 동적 물체 위치를 뭉개는 문제를 우회한다.
CARLA에서는 ego pose를 정확히 알므로 replay 검증이 깨끗하다.
진단 팔에서는 actor box로, 본선 팔에서는 깊이 클러스터 중심 궤적으로 시도한다.

### 5. Refine식 Keep/Erase/Write 잔차 헤드

O2처럼 기하 화면 위에 생성을 얹는 안에서는, 전체 화면 재생성 대신
픽셀/셀마다 Keep/Erase/Write 행동과 bounded 잔차만 예측하게 한다.
논문에서 Static Refine이 가장 큰 이득(IoU +5.48)을 냈다.
우리로 치면 “O 화면을 어디서 지우고 어디에 새로 쓸지”만 학습하는 작은 헤드다.
어댑터 입력 사용 증거도 행동 맵이 remove/shuffle에서 달라지는지로 직접 볼 수 있다.

### 6. 평가 분리

MotionWorld Fig.2처럼 미래 정적 영역을 관측 59.46% / 미관측 40.54%로 나눠 본다.
우리 평가도 다음으로 분리 보고한다.

- 관측 영역 / 미관측(구멍) 영역 SSIM
- 정적 / 동적 영역
- 경계 띠 edge retention
- hole 면적과 BCC 채움 비율
- 대표15/표시50 전체 SSIM, 게이트 ΔSSIM ≥ +0.01, edge ≥ 80%
- 입력 사용 증거: fusion > remove 이고 fusion > far-shuffle (branch/prev/시간/진단 각각)

## 제안 실험 순서

1. 부품 검증(학습 없음): 기존 F2/O2 캐시에서 backward warp + BCC on/off, tau sweep.
   경계 띠/구멍 지표와 전체 SSIM 변화를 본다. CPU 시간도 같이 잰다(지연 측정 할일과 연결).
2. X/O2 재투입에 hole-only 생성 팔 추가: 전체 생성 vs hole-only vs hole+boundary, 층 주입 ON/OFF.
3. 정적/동적 분리 팔: 진단 instance/actor box 팔과 깊이 클러스터 본선 팔 분리.
4. Keep/Erase/Write 잔차 헤드를 O2 보정 단계에 적용.
5. SVME 운동 선택을 동적 물체 전파에 적용하고 등속 고정과 비교.

## 의견

가장 먼저 할 것은 1번과 2번이다. 학습 없이 warp/BCC만으로 경계·구멍 지표가 좋아지는지 확인하고,
생성 범위를 구멍으로 좁혔을 때 remove/shuffle 대조가 드디어 벌어지는지 보는 것이 핵심 판정이다.
MotionWorld의 교훈은 “생성을 더 세게”가 아니라 “생성이 맡을 범위를 보수적으로 좁히고,
나머지는 해석적으로 고정하라”이다. 이는 X안의 방향(기하/시간/진단 강하게, 어안 RGB 약하게)과도 맞는다.
