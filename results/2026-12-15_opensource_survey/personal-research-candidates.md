# 개인 연구로 써볼 수 있는 후보 리스트

- 기록일: 2026-12-15
- Lee 결정: 본선은 **상업-깨끗** 라이선스만 사용하고, 연구 전용 모델은 성능 비교용으로 **제품 경로와 분리·격리**해 병행한다. 개인 연구로 써볼 수 있는 것은 리스트업해 기록을 남긴다(나중에 검토할 수 있도록).
- 방향 결정: A안(기하 우선)과 B안(생성 우선)을 각각 다 해본다.
- 주의: 아래는 2026-12-15 조사(`report.md`) 기준이며 법률 자문이 아니다. 실제 사용 시점에 각 저장소의 LICENSE/모델 카드/데이터 조건을 다시 읽어야 한다. 코드·가중치·학습 데이터 라이선스는 서로 다를 수 있다.
- 격리 원칙: 아래 후보로 학습한 가중치·데이터·결과물은 상업-깨끗 본선 코드/가중치와 섞지 않는다. 비교 수치와 구조 참고만 본선으로 가져온다.

## 1. 비전 인코더 / 깊이 (연구 병행 후보)

| 후보 | 왜 써볼 만한가 | 라이선스 제약 | 8GiB |
|---|---|---|---|
| DINOv3 소형 (Meta) | DINOv2 후속, 조밀 특징 개선 | 커스텀 라이선스(상업 허용이나 재배포 동일 조건·군사/무기/무역통제 금지·역공학 금지), 다운로드 게이트 승인 필요 | 소형 가능, 7B 불가. **Lee 결정: 대안으로만 유지, 게이트 신청 안 함, DINOv2로 진행** |
| Depth Anything V2 Base/Large/Giant | 깊이 품질 상한 비교 | 가중치 CC BY-NC 4.0(비상업). Small만 Apache-2.0 | 가능 |
| Depth Anything 3 Large/Giant/Nested | 다중 뷰 깊이·자세 품질 상한 | CC BY-NC 4.0. Small/Base/Metric-Large/Mono-Large는 Apache-2.0(본선 가능) | 대형은 경계~불가 추정 |
| VGGT 원본 VGGT-1B | 여러 장에서 자세·깊이·점구름 동시 추정 | 가중치 CC BY-NC 4.0. 상업용은 별도 VGGT-1B-Commercial(게이트) | 4뷰 저해상 가능 추정, 미검증 |
| SAM3 | SAM2.1 후속 분할·추적 | 커스텀 라이선스(SAM2.1까지 Apache-2.0) | 미확인 |

## 2. BEV / 3D 재구성 (연구 병행 후보)

| 후보 | 왜 써볼 만한가 | 라이선스 제약 | 8GiB |
|---|---|---|---|
| 3D Gaussian Splatting 원본 (INRIA) | 장면 재구성 품질 기준선 | 커스텀 연구 라이선스, 상업 사용 금지, 포크도 조건 상속. 본선은 gsplat/Nerfstudio(Apache-2.0) | 소규모 장면만 |
| DrivingGaussian | 서라운드 동적 장면 Gaussian 재구성 | 학술 연구 전용, 상업은 별도 허가 | 무겁고 LiDAR prior 전제 |
| Street Gaussians 공식 구현 | 동적 도시 장면 재구성 | 커스텀 라이선스(등록제). 비공식 Nerfstudio 구현은 Apache-2.0 | 장면 단위 최적화 |
| BEVFormer 공개 가중치 | 기성 BEV 성능 기준선 | 코드 Apache-2.0이나 공개 가중치는 nuScenes 학습이라 데이터 조건이 따라붙음 | small 추론 가능 추정 |
| Open Reality View (2026-12 공개) | 테슬라 리얼리티뷰 재현 시도, 구조·실패 기록 참고 | PolyForm Noncommercial, 구성 요소에 비상업 모델 포함 | 풀품질 55~60GB로 불가, 경량 설정만 |
| NVIDIA Difix3D+ | 렌더링 아티팩트 단일 스텝 확산 청소 | 연구·비상업 전용. 본선 대체는 SDXL/LaMa/Wan LoRA | 미확인 |

## 3. 생성 모델 (연구 병행 후보)

| 후보 | 왜 써볼 만한가 | 라이선스 제약 | 8GiB |
|---|---|---|---|
| FLUX.1 dev / Kontext dev / Fill | 최고 품질 인페인팅·편집 품질 상한 | 비상업 라이선스. 본선은 FLUX.1 schnell(Apache-2.0, 양자화 필요) 또는 SDXL | GGUF 양자화+오프로드로 느리게 가능 |
| CogVideoX-5B | 비디오 생성 시간 일관성 비교 | 커스텀 라이선스. 2B는 Apache-2.0(본선 가능) | 경계 |
| NVIDIA Cosmos | 어안 포함 다중 카메라 주행 장면 생성 방향 참고 | OpenMDW 1.1 등. 라이선스보다 하드웨어가 문제 | Nano도 31~58GiB로 불가 |
| Wayve GAIA | 주행 월드모델 참고 | 비공개, 가중치 없음 | 불가 |

## 4. 실차 데이터셋 (평가·연구 전용 격리)

| 후보 | 왜 써볼 만한가 | 라이선스 제약 | 비고 |
|---|---|---|---|
| WoodScape (Valeo) | 어안 4대 190° 서라운드로 우리 구성과 가장 닮음, 10k 이미지, 분할·깊이·검출 등 | 데이터 독점·비상업(연구·교육·개인 실험만, 학습 모델의 차량 운용 금지), 게이트 다운로드. 코드 MIT | **Lee 결정(2026-12-15): 기록·대안으로 유지, 일단은 평가 전용으로만 접근.** 학습 투입 시 상업 경로 오염 |
| SynWoodScape | WoodScape 구성을 CARLA로 재현한 합성 80k | 별도 확인 필요 | CARLA 어안 수집 설계 참고 |
| nuScenes | BEVFormer 등 기성 가중치 출처, 평가 기준선 | CC BY-NC-SA 4.0 + 추가 조건, 계정 필요 | 평가용 |
| Waymo Open | 서라운드 평가 | 커스텀 비상업, 학습 모델의 차량 운용·생산 시스템 사용 금지 | 조건이 가장 엄격한 편 |
| KITTI-360 | 어안 2대 포함, 전이 평가 | CC BY-NC-SA 3.0 | 평가용 |
| DDAD | 360° 깊이 GT | CC BY-NC-SA 4.0으로 알려짐(원본 확인 필요) | 257GB로 큼 |
| Argoverse 2 | Open Reality View 데모 데이터 | CC BY-NC-SA 4.0 | 평가용 |

상업-깨끗한 실차 데이터는 PandaSet(CC BY 4.0)이 드문 예외라 본선 학습/평가 후보로 둔다. A2D2(CC BY-ND 4.0, 파생물 배포 제한)는 보조 후보.

## 5. 외부 팀 대화 TOP 7에서 추가 (2026-12-15, 참고 기록)

상세 검토: `external-top7-reference.md`. Lee 지시: 우리 방향(A 기하 + B 생성, DINOv2 본선)이 메인, 이 자료에 흔들리지 않음, xView 렌더링 무시.

| 후보 | 왜 기록하는가 | 라이선스 제약 | 8GiB |
|---|---|---|---|
| InstantNuRec (NVIDIA) | feed-forward 3DGS 상한, DA3(DINOv2 기반) 초기화 + 정적/동적 레이어 구조 참고 | 코드 Apache-2.0, 가중치 NVIDIA Open Model License, nvdiffrast extras는 비상업 제한 | **불가** (공식 최소 추론 30GB) |
| Fisheye3R (Google/Yale) | calibration token으로 동결 3D foundation model을 어안에 적응 — A안 어안 적응 후보 | 코드 Apache-2.0. 백본 가중치: VGGT·π³·MapAnything 기본은 CC BY-NC, **MapAnything-apache만 Apache-2.0** | 백본 의존, 소수 뷰 가능 추정 |
| AlpaSim + NuRec | neural simulation 검증 플랫폼 | AlpaSim Apache-2.0, NuRec NVIDIA 라이선스 + 데이터 게이트 | **불가** (NuRec 최소 24GB) |
| MVSplat / DepthSplat | feed-forward 3DGS 비교 모델 | 코드 MIT, 소형 체크포인트 MIT, Base/Large는 DA2 계열 CC BY-NC, 학습 데이터 연구용 | 추론 가능, 학습 불가 |
| F4Splat (KAIST) | 가우시안 예산 제어(densification) 아이디어 | 코드 MIT 표기, 가중치 조건 미확인 | 미확인 |

gsplat + 3DGUT는 본선 조사(`report.md`)에 이미 있어 중복 기록하지 않는다.

## 6. Lee 결정 확정 (2026-12-15)

1. **WoodScape**: 기록으로 남기고 대안으로 유지한다. 일단은 **평가 전용으로만 접근**하고 학습에는 투입하지 않는다.
2. **DINOv3**: 대안으로 남기고 **게이트 신청은 하지 않는다**. 본선 인코더는 DINOv2(Apache-2.0, 신청 불필요)로 진행한다.
3. **다음 착수**: A안 첫 단계로 DA3 깊이 교체 실험부터 진행한다. B안(생성 우선)도 각각 다 해보는 것으로 확정됐다.
