# 오픈소스 융합 조사 — Reality View (CARLA 어안 4대)

- 날짜: 2026-12-15
- 전제: CARLA 1.0 어안 4대(190°, 1280×720, surface rig) → BEV 합성 → 시간 누적까지 완료. 최종 목표는 실차 실제 환경에서 테슬라 리얼리티뷰 같은 효과. 자체 UVE(Universal Vision Encoder, 여러 카메라를 한 인코더로 읽는 구조)급 모델을 처음부터 만들 수는 없으니 오픈소스 융합이 필요하다는 Lee 방향.
- 하드웨어: 메인 서버 RTX 3070 Ti **VRAM 8GiB**, RAM 184GiB.
- 이 문서는 조사·제안까지다. **방향 확정은 Lee 결정**으로 남긴다 (아래 §8 선택지).
- 라이선스는 2026-12-15 웹 검색으로 확인한 값이다. 법률 자문이 아니며, 실제 도입 시점에 각 저장소의 LICENSE/모델 카드를 다시 읽어야 한다. 특히 코드 라이선스와 **가중치(학습된 모델 파일) 라이선스**, **학습 데이터 라이선스**가 서로 다른 경우가 많다 — 셋을 분리해서 표기했다.

## 0. 결론 먼저

1. **8GiB에서 되는 것과 안 되는 것이 뚜렷하다.** 비전 인코더(DINOv2, SAM2 소형), 깊이 추정(Depth Anything 소형), BEV 학습(LSS/BEVFormer 소형), SDXL 추론·LoRA 미세조정, gsplat 기반 Gaussian Splatting 소규모 학습은 8GiB에서 가능하다. 반면 FLUX.1 풀정밀, 비디오 생성 대형 모델, NVIDIA Cosmos 월드모델(수십 GiB), BEVFormer 대형 학습, DrivingGaussian급 장면 최적화는 8GiB에서 사실상 불가능하거나 양자화·오프로드로 느리게 겨우 된다.
2. **CARLA와 동시 실행은 전제에서 빼야 한다.** CARLA 1.0 어안 수집만으로 VRAM 5.9~6.2GiB를 쓴다(2026-12-15 실측). 따라서 파이프라인은 "CARLA로 수집 → CARLA 종료 → 모델 추론/학습"의 순차 실행이 기본이다. 실차 단계에서는 CARLA가 없으니 8GiB 전체를 모델이 쓸 수 있다.
3. **상업 사용까지 깨끗한 조합이 존재한다.** DINOv2(Apache-2.0) + Depth Anything 3 Small/Base(Apache-2.0) + SAM2.1(Apache-2.0) + LSS(MIT)/BEVFormer(Apache-2.0) + gsplat/Nerfstudio(Apache-2.0) + SDXL(OpenRAIL++)/LaMa(Apache-2.0) + PandaSet(CC BY 4.0). 반대로 유명한 것 중 상당수(DINOv3, Depth Anything 대형, VGGT 원본, INRIA 3DGS 원본, DrivingGaussian, FLUX dev, nuScenes/Waymo/WoodScape 데이터)는 커스텀·비상업 조건이라 "연구용으로만" 쓰거나 피해야 한다.
4. **어안 190°를 그대로 먹는 기성 모델은 거의 없다.** 대부분 핀홀(일반 카메라) 이미지로 학습됐다. 현실적인 융합 방식은 (a) 어안을 가상 핀홀 뷰 여러 개로 펼친 뒤 기성 모델을 태우거나, (b) CARLA GT로 어안 입력에 맞게 미세조정/헤드(head, 인코더 위에 붙이는 작은 출력층)만 학습하는 것이다. 우리에겐 CARLA GT(깊이·의미 분할·GT 시점 화면)가 있어 (b)가 가능하다는 게 이 프로젝트의 강점이다.
5. 추천은 **A안(기하 우선, 상업-깨끗)** 을 본선으로, **B안(생성 우선)** 을 최종 목표 단계의 병행 실험으로, **C안(연구 최대 성능)** 은 비교 기준선으로만 두는 것이다. 근거는 §7.

---

## 1. 비전 인코더 / 기초 모델

역할: 어안 4장의 특징(feature, 이미지를 숫자 벡터로 압축한 표현)을 뽑는 UVE 대용. 직접 화면을 그리지는 않고, 뒤 단계(깊이·BEV·생성)의 입력이 된다.

| 이름 | 역할 | 라이선스 (상업) | 8GiB | 성숙도 |
|---|---|---|---|---|
| **DINOv2** ViT-S/B/L (Meta) | 범용 특징 인코더. 패치 단위 특징이 조밀해 BEV/분할 헤드 붙이기 좋음 | 코드·가중치 **Apache-2.0** (상업 가능) | ◎ ViT-S 21M/B 86M/L 304M, fp16 가중치 0.04~0.6GB. 4장 배치도 여유. 미세조정도 LoRA/헤드만이면 가능 | 매우 높음. 사실상 표준 백본 |
| **DINOv3** (Meta, 2025-08) | DINOv2 후속. ViT 21M~7B, ConvNeXt 포함, 조밀 특징 개선(Gram anchoring) | **커스텀 DINOv3 License**: 상업 사용 허용이나 재배포 시 동일 조건·군사/무기/무역통제 금지·역공학 금지, 다운로드 게이트(승인) 있음. Apache 아님 | ○ 소형(21M~)은 가능, 7B는 불가. 소형 가중치 접근 자체가 게이트 | 높음이나 라이선스·접근 마찰 |
| **SAM2 / SAM2.1** (Meta) | 프롬프트(점·박스) 기반 분할 + 비디오 추적. 동적 물체 마스크·잔상 제거·환각 검사용 | 코드·가중치 **Apache-2.0** (상업 가능). 단 SAM3부터는 커스텀 라이선스 | ◎ tiny 39M/small 46M은 약 2~4GB, base+ 81M 약 4~6GB, large 224M은 8GB 경계~초과. tiny/small 권장 | 매우 높음 |
| **Depth Anything V2** | 단안 깊이 추정 | 코드 Apache-2.0. 가중치는 **Small만 Apache-2.0**, Base/Large/Giant는 CC BY-NC 4.0(비상업) | ◎ Small 24.8M, 약 0.9GB VRAM 실측 사례 | 매우 높음 |
| **Depth Anything 3** (ByteDance, 2025-11) | 다중 뷰 깊이+카메라 자세 동시 추정, 일부 모델은 3D Gaussian 출력까지 | 코드 Apache-2.0. **Small(0.08B)/Base(0.12B)/Metric-Large/Mono-Large는 Apache-2.0**, Large/Giant/Nested는 CC BY-NC 4.0 | ◎ Small 약 0.84GB, Base 약 1.4GB (504×336 실측). 4뷰 동시도 가능 | 높음 (2025-11 공개, ICLR 2026) |
| **VGGT** (Meta/Oxford, CVPR 2025) | 여러 장에서 카메라 자세·깊이·점구름을 한 번에 | 코드 VGGT License(상업 허용, 군사 제외). 가중치는 원본 VGGT-1B가 **CC BY-NC 4.0(비상업)**, 별도 VGGT-1B-Commercial만 상업 가능(게이트) | △ 1.2B 모델. fp16 가중치만 약 2.4GB, 뷰 수 늘면 활성화 메모리 급증. 4뷰 저해상은 가능 추정, 미검증 | 높음. 단 가중치 선택 실수 위험 |
| **OmniDet** (Valeo) | 어안 원본(펴지 않은) 입력으로 깊이·분할·검출 등 6개 과제 동시. 어안 특화 사례 | 코드 MIT (WoodScape 저장소). 데이터는 별도(§5) | ◎ 구형 경량 모델 | 낮음~중간. 2021년 연구 코드, 유지보수 약함. 구조 참고용 |

**어안/서라운드 적용 관점**

- DINOv2/SAM2/Depth Anything은 핀홀 이미지 학습이라 190° 어안 가장자리에서 특징이 왜곡된다. 그래도 패치 특징 자체는 국소 텍스처 기반이라 중심부~중간 영역은 쓸 만하고, CARLA GT로 헤드를 학습하면 왜곡을 학습으로 흡수할 수 있다. 검증이 필요한 가설이다.
- DA3는 "겹치지 않는 다중 카메라"까지 다룬다고 주장하고 차량 서라운드 데모도 있다. 우리 4대 어안처럼 겹침이 큰 구성에서는 자세 추정보다 **뷰 간 일관된 깊이**가 가치다. 단 어안 입력은 학습 분포 밖이라, 가상 핀홀 전개 후 입력이 안전하다.
- SAM2는 인코더 대용이 아니라 **도구**로 쓰는 게 맞다: 동적 물체 마스크(시간 누적 잔상 제거), 생성 화면 환각 검사(생성 화면을 분할해 GT 분할과 비교).

## 2. BEV / 3D 재구성

역할: 카메라 특징을 위에서 본 지도(BEV)나 3D 공간으로 올리는 단계. 현재 IPM(바닥 평면 투영)의 후계.

| 이름 | 역할 | 라이선스 (상업) | 8GiB | 성숙도 |
|---|---|---|---|---|
| **Lift-Splat-Shoot (LSS)** (NVIDIA) | 픽셀별 깊이 분포를 예측해 특징을 3D로 들어올리고(lift) BEV 격자에 뿌리는(splat) 고전 구조 | 코드 **MIT** | ◎ ResNet 계열 백본, 학습·추론 모두 8GiB 가능. 어안용으로 투영 기하만 바꾸면 됨 | 높음. 단순해서 개조 쉬움 |
| **BEVFormer** | BEV 격자 쿼리가 카메라 특징을 어텐션으로 끌어오는 트랜스포머 구조. 시간 축(이전 프레임 BEV) 포함 | 코드 **Apache-2.0**. 공개 가중치는 nuScenes 학습이라 데이터 조건이 따라붙음(상업 시 주의) | △ small(59.5M, ResNet-101) 추론은 가능 추정. 학습은 배치·해상도를 줄여야 하고 대형은 불가. mmcv 등 의존성 무거움 | 높음. Autoware에도 통합됨 |
| **SurroundDepth** | 서라운드 카메라 깊이를 뷰 간 융합으로 자기지도 학습 | 코드 **MIT** (nuScenes 기반) | ○ 경량. 단 핀홀 6대 전제라 어안 개조 필요 | 중간. 2022년 연구 코드 |
| **3D Gaussian Splatting 원본** (INRIA) | 장면을 3D 가우시안(타원체 덩어리) 집합으로 최적화해 임의 시점 렌더링 | **커스텀 연구 라이선스: 상업 사용 금지**, 사전 동의 필요. 포크도 조건 상속 | △ 논문 품질 학습은 24GB 권장, 약 8GB가 하한 주장. 소규모 장면만 | 매우 높음이나 라이선스가 함정 |
| **gsplat / Nerfstudio (Splatfacto)** | 3DGS 재구현. 어안·왜곡 카메라 모델, 깊이 렌더링 지원 | **Apache-2.0** (상업 가능) | ◎ gsplat은 원본 대비 메모리 최대 4배 절감 주장, Mip-NeRF360 30k iter 약 5.6GB 실측. Splatfacto 약 6GB, Big 약 12GB. 가우시안 수 상한(cap)으로 8GiB 제어 가능 | 매우 높음. 사실상 표준 |
| **DrivingGaussian** (CVPR 2024) | 서라운드 동적 장면(정적 배경+이동 물체) Gaussian 재구성 | **학술 연구 전용, 상업은 별도 허가**. 코드 접근도 신청제였던 이력 | ✕ 장면 최적화형이라 무겁고 LiDAR prior 전제. 실시간 아님 | 중간. 구조 참고용 |
| **Street Gaussians** (ECCV 2024) | 동적 도시 장면 Gaussian 재구성 | 공식 저장소 커스텀 라이선스(등록제, NOASSERTION). 비공식 Nerfstudio 구현은 Apache-2.0 | △ 최적화형, Waymo 전제 | 중간 |
| **DriveStudio** | 도시 장면 3DGS 통합 프레임워크(Street Gaussians 비공식 구현 포함) | **MIT** | △ 장면 단위 최적화 | 중간 |
| **NeRF 계열** (Nerfacto 등) | MLP 기반 장면 표현 | Nerfstudio **Apache-2.0** | ○ 가능하나 3DGS보다 느리고 품질도 대체로 열세 | 높음. 신규 도입 이유 약함 |
| **Open Reality View** (2026-12 공개, 개인 연구) | 테슬라 리얼리티뷰 재현 시도: 스트리밍 Gaussian 지도 + 깊이 모델 + 확산 복원(repair) 패스. Argoverse2/PandaSet | 코드 **PolyForm Noncommercial**(비상업). 구성 요소에 비상업 모델 포함. 단 PandaSet+DA2 Small+Wan LoRA의 "라이선스-깨끗" 구성도 제시 | ✕ 풀품질은 DGX Spark 128GB에서 55~60GB, 약 0.2FPS. 경량 설정은 CPU 가능하나 품질 저하 | 낮음. 2026-12-01 생성, 커밋 4개. **구조·실패 기록 참고용으로 가치가 큼** |

**핵심 구분**: Gaussian Splatting 계열은 "장면을 최적화해서 렌더링"하는 방식이라, 처음 보는 장면을 실시간으로 처리하는 리얼리티뷰와는 결이 다르다. 다만 (1) 시간 누적 지도를 Gaussian으로 들고 있으면 시점 이동이 자연스럽고, (2) 오프라인 품질 상한을 재는 기준선으로 쓸 수 있다. 실시간 본선은 LSS/BEVFormer식 **피드포워드(한 번 통과로 예측)** BEV가 맞다.

**NVIDIA Difix3D+**는 렌더링 아티팩트를 단일 스텝 확산으로 청소하는 모델로, Open Reality View도 복원 패스에 쓴다. 단 **연구·비상업 전용** 라이선스라 상업 경로에서는 제외하고, 같은 역할을 SDXL/LaMa/Wan LoRA로 대체해야 한다.

## 3. 생성 모델

역할: 못 본 영역(차 밑·가림·처음부터 안 보인 곳)과 동적 잔상을 채우고, 최종적으로 목표 시점 화면 자체를 그리는 단계. Lee 확정 최종 목표.

| 이름 | 역할 | 라이선스 (상업) | 8GiB | 성숙도 |
|---|---|---|---|---|
| **LaMa / IOPaint** | 큰 마스크 인페인팅(빈 영역 채우기). 확산이 아닌 피드포워드라 빠름 | **Apache-2.0** (가중치 미러 기준, 학습 데이터 Places 조건은 별도 확인) | ◎ CPU도 가능, 약 2GB 이하 | 높음. 반복 텍스처(차선·노면)에 강함 |
| **SDXL** (Stability) | 확산 인페인팅/img2img + ControlNet(깊이·엣지·분할 조건) | **CreativeML OpenRAIL++-M**: 상업 가능, 사용 제한 조건 있음 | ◎ 추론 1024² 약 7~8GB(최적화 시 6GB대). **LoRA 미세조정 8GB 가능**(U-Net만, gradient checkpointing, 8bit 옵티마이저, dim 4~8). 풀 미세조정은 24GB | 매우 높음. ControlNet/LoRA 생태계 최대 |
| **ControlNet** (SDXL용 체크포인트) | BEV/깊이/분할 지도를 조건으로 생성 제어 | 코드 Apache-2.0, 체크포인트별 상이(커뮤니티 SDXL용은 Apache-2.0 다수) | ○ SDXL과 합산 시 8GiB 경계. 해상도·조건 수 조절 필요 | 높음 |
| **FLUX.1 schnell** | 고품질 확산, 4스텝 증류 | **Apache-2.0** (상업 가능) | △ 12B 모델. 풀정밀 24GB+, GGUF Q4 양자화+오프로드로 8GB에서 느리게 가능 | 높음 |
| **FLUX.1 dev / Kontext dev / Fill** | 최고 품질·편집·인페인팅 | **비상업 라이선스** (생성물 상업 사용과 가중치 사용이 구분됨) | △ schnell과 동일하게 양자화 필요 | 높음이나 상업 경로 제외 |
| **Wan 2.1/2.2** (Alibaba) | 비디오 생성. 1.3B~14B, I2V(첫 프레임 조건) 가능 | **Apache-2.0** (상업 가능) | △ 1.3B는 공식 8.19GB로 경계, 양자화 시 가능. 2.2 TI2V-5B는 공식 24GB, GGUF+오프로드로 8GB 주장 사례 있음. 14B/A14B는 사실상 불가 | 높음. 오픈 비디오 중 라이선스 최상 |
| **CogVideoX-2B** | 비디오 생성 소형 | **Apache-2.0** (5B는 커스텀 라이선스) | ○ 최적화 시 약 4~6GB 주장 | 중간. 품질·해상도(720×480) 제한 |
| **NVIDIA Cosmos** (월드모델) | 주행 장면 생성·센서 시뮬레이션. Cosmos3-Nano 16B, 어안 포함 다중 카메라+LiDAR 생성 체크포인트(2026-11) | OpenMDW 1.1 (상업 허용 표방) / 구 Cosmos는 NVIDIA Open Model License | ✕ Nano 생성만 BF16 58GiB, FP8+오프로드 31GiB. 8GiB 불가 | 중간~높음. 방향 참고·미래 후보 |
| **Wayve GAIA** | 주행 월드모델 | 비공개(가중치 없음) | — | 참고만 |

**관점**

- 우리 문제는 "텍스트로 새 장면 생성"이 아니라 "**관측된 장면의 빈 곳 채우기 + 시점 이동**"이다. 그래서 범용 비디오 생성보다 **조건부 인페인팅/복원**(LaMa → SDXL+ControlNet → Wan LoRA 순으로 무거워짐)이 문제에 맞고 8GiB에도 맞는다.
- 시간 일관성은 비디오 모델이 유리하지만, 8GiB에서는 1.3B급이라 품질 상한이 낮다. 정지 화면 복원을 먼저 안정화하고, 시간 축은 기존 시간 누적 BEV가 담당하는 분업이 현실적이다 (기존 로드맵 4단계 순서와 일치).
- SDXL LoRA는 CARLA GT 쌍(입력 BEV/마스크 → GT 시점 화면)으로 학습할 수 있어, "우리 장면 분포"에 맞춘 복원 모델을 8GiB에서 만들 수 있는 유일하게 검증된 경로다.

## 4. 어안 처리 오픈소스

| 이름 | 역할 | 라이선스 | 비고 |
|---|---|---|---|
| **OpenCV fisheye** (`cv2.fisheye`) | Kannala-Brandt 모델 캘리브레이션·왜곡 보정·재투영 | **Apache-2.0** (4.5.0+) | 표준. 우리 bev.py의 등거리 모델과 호환되는 k1~k4 계수 체계 |
| **Kalibr** (ETH ASL) | 다중 카메라·카메라-IMU 캘리브레이션, omni/double-sphere 등 광각 모델 | BSD (일부 LGPL 구성 요소) | 실차 단계의 정석. ROS 의존이 무겁고 유지보수는 느림. ROS2 포크 다수 |
| **서라운드뷰 스티칭 예제들** (AVM 계열 GitHub) | 4어안 → BEV IPM 스티칭, 캘리브레이션 절차 | MIT 다수 (저장소별 확인 필요, 라이선스 없는 것도 많음) | 이미 bev.py로 자체 구현·검증 완료라 도입보다 **실차 캘리브레이션 절차 참고**용. 품질은 대체로 데모 수준 |
| **OmniDet / WoodScape 도구** | 어안 원본 입력 학습, 왜곡 인코딩(camera tensor) | 코드 MIT | "펴지 않고 학습" 접근의 선례. 구조 참고 |
| **gsplat 카메라 모델** | 어안/F-Theta 렌더링으로 Gaussian 학습 | Apache-2.0 | 어안 원본으로 3DGS 학습 가능 — 전개 없이 3D 재구성하는 경로 |

실차 전이 단계에서는 캘리브레이션이 병목이 된다. CARLA에서는 내부·외부 파라미터를 정확히 알지만 실차는 체커보드/AprilGrid 촬영 + OpenCV fisheye 또는 Kalibr로 추정해야 하고, 그 오차가 BEV 경계 어긋남으로 직결된다. 지금 단계에서 할 일은 rig.yaml 형식을 OpenCV Kannala-Brandt 계수와 호환되게 유지하는 것까지다 (이미 k1~k4 자리를 둔 상태).

## 5. 실차 데이터셋

| 이름 | 구성 | 라이선스 / 접근 | 우리 용도 |
|---|---|---|---|
| **WoodScape** (Valeo) | **어안 4대 190° 서라운드**, 1MP, 10k 이미지, 분할·깊이·검출 등 7~9개 과제 | 데이터 **독점·비상업**(연구·교육·개인 실험만, 학습 모델의 차량 운용 금지 명시). 코드 MIT. 게이트 다운로드 | 구성은 우리와 가장 닮음. **평가·비교용으로만**, 학습에 넣으면 상업 경로 오염 |
| **SynWoodScape** | WoodScape 구성을 CARLA로 재현한 합성 80k | 별도 확인 필요 | CARLA 어안 합성의 선례. 우리 수집 설계 참고 |
| **nuScenes** (Motional) | 핀홀 6대+LiDAR, 1000 장면 | **CC BY-NC-SA 4.0 + 추가 조건**(비상업, 상업은 별도 라이선스 협의). 계정 필요 | BEVFormer 등 기성 가중치의 출처. 평가 기준선용 |
| **Waymo Open** | 핀홀 5대+LiDAR | **커스텀 비상업**(학습 모델의 차량 운용·생산 시스템 사용 금지 명시) | 평가용으로만. 조건이 가장 엄격한 편 |
| **KITTI-360** | 어안 2대+핀홀 2대+LiDAR, 73.7km | **CC BY-NC-SA 3.0**(비상업) | 어안 포함이라 전이 평가에 유용 |
| **DDAD** (Toyota TRI) | 핀홀 6대 360°, LiDAR 깊이 GT, 257GB | CC BY-NC-SA 4.0으로 알려짐(원본 확인 필요) | 깊이 평가용. 용량 큼 |
| **Argoverse 2** | 핀홀 7대+LiDAR | **CC BY-NC-SA 4.0**(비상업) | Open Reality View 데모 데이터. 평가용 |
| **PandaSet** (Hesai/Scale) | 핀홀 6대+LiDAR 2종, 103 장면 | **CC BY 4.0 (상업 가능)** — 드문 예외 | **상업-깨끗한 실차 학습/평가 데이터**. 규모는 작음 |
| **A2D2** (Audi) | 카메라 6대+LiDAR 5대 | CC BY-ND 4.0 (상업 가능, 파생물 배포 제한) | 보조 후보 |

**결론**: 실차 데이터는 거의 전부 비상업이다. 따라서 전략은 "학습은 CARLA GT + (필요시 PandaSet), 실차 공개 데이터는 평가·전이 격차 측정용으로만"이 라이선스상 안전하다. WoodScape는 구성이 가장 닮았지만 학습 투입 시 상업 경로가 막히므로, 쓸 거면 평가 전용으로 격리해야 한다.

## 6. 8GiB 실행 가능성 요약

| 작업 | 8GiB 판정 | 조건 |
|---|---|---|
| DINOv2 S/B/L 추론 (4장) | ◎ | fp16 |
| DINOv2 헤드/LoRA 미세조정 | ◎~○ | 인코더 동결 또는 LoRA |
| SAM2.1 tiny/small 추론 | ◎ | large는 경계 |
| DA3 Small/Base, DA2 Small 추론 | ◎ | |
| LSS 학습·추론 | ◎ | 어안 투영 개조 |
| BEVFormer small 추론 / 축소 학습 | ○~△ | 해상도·배치 축소, 의존성 무거움 |
| gsplat 소규모 장면 학습 (가우시안 상한) | ○ | 장면 단위 최적화, 실시간 아님 |
| LaMa 인페인팅 | ◎ | CPU도 가능 |
| SDXL 추론 / ControlNet | ○ | 1024² 경계, 최적화 필요 |
| SDXL LoRA 미세조정 | ○ | U-Net만, dim 4~8, checkpointing |
| FLUX schnell / Wan 1.3B·5B | △ | GGUF 양자화+오프로드, 느림 |
| VGGT 4뷰 | △ | 저해상, 미검증 |
| Cosmos / GAIA / 대형 비디오 / 풀 미세조정 | ✕ | 수십 GiB 필요 |
| CARLA 수집과 동시 실행 | ✕ | 순차 실행 전제 |

RAM 184GiB는 오프로드(모델 일부를 시스템 RAM에 두는 것)와 데이터 캐싱에 유리하다. 병목은 VRAM과 속도이지 RAM이 아니다.

## 7. 추천 조합 3안

### A안 — 기하 우선, 상업-깨끗 (본선 추천)

- 인코더: **DINOv2 ViT-B** (Apache-2.0) 동결 + 헤드 학습
- 깊이: **DA3 Base** (Apache-2.0) 또는 CARLA GT 깊이로 학습한 자체 헤드
- BEV: **LSS 구조를 어안 투영으로 개조** (MIT) — 현재 IPM BEV와 같은 격자 위에 특징 BEV를 얹어 비교 가능
- 동적 물체: **SAM2.1 small** 마스크로 시간 누적 잔상 제거
- 빈 영역: **LaMa** 1차 → 부족하면 SDXL 인페인팅
- 데이터: CARLA GT 학습, PandaSet 평가, WoodScape/nuScenes는 평가 전용 격리
- 근거: 전부 상업-깨끗, 전부 8GiB 검증 범위, 단계마다 GT와 비교해 원인 분리 가능(기존 로드맵 철학과 일치). 리스크는 "생성 품질 상한"이 낮다는 것 — 단 그건 B안으로 병행 실험하면 된다.

### B안 — 생성 우선 (최종 목표 직행 실험)

- 조건 입력: 현재 시간 누적 BEV + 마스크 + 깊이/분할 지도
- 생성: **SDXL + ControlNet + 자체 LoRA**(CARLA GT 쌍 학습, 8GiB 가능) → 이후 **Wan 2.1 1.3B LoRA**로 시간 축 확장 시도
- 근거: Lee 확정 최종 목표(생성 모델)에 가장 직접적. LoRA 학습이 8GiB에서 되는 게 핵심. 리스크는 환각(없는 물체 생성/있는 물체 삭제)과 시간 일관성 — SAM2+GT 분할 IoU 환각 검사를 반드시 붙여야 한다.

### C안 — 연구 최대 성능 (비교 기준선 전용)

- DINOv3 / DA3 Giant / VGGT 원본 / DrivingGaussian / Difix / WoodScape 학습 등 비상업·커스텀 조건 포함
- 근거: 품질 상한이 어디인지 재는 용도. 리스크는 상업 경로 오염과 게이트·신청 마찰. **본선 코드·가중치와 섞지 않고 격리**할 때만 의미가 있다.

세 안은 배타적이지 않다. A안으로 기하 골격을 세우고, B안을 그 위의 복원 층으로 얹고, C안은 오프라인 비교로만 쓰는 구성이 가장 현실적이다. 다만 이는 제안이며, 순서·비중 확정은 Lee 결정이다.

## 8. 단계별 도입 순서 (제안)

1. **깊이 교체 실험**: CARLA 수집 프레임에 DA3 Base/Small을 가상 핀홀 전개로 태워 GT 깊이와 비교. 어안 원본 직접 입력도 같이 재서 전개 필요 여부 확정. (CARLA 종료 후 순차 실행)
2. **동적 잔상 제거**: SAM2.1 small 마스크를 시간 누적에 결합. 현재 체크리스트의 "동적 물체 잔상 제거" 항목과 직결.
3. **특징 BEV**: DINOv2 동결 특징 + LSS식 어안 투영으로 BEV 특징 지도 생성, IPM BEV와 정합 비교.
4. **빈 영역 복원 1차**: LaMa로 차 밑·가림 영역 인페인팅, GT와 비교.
5. **생성 복원 2차**: SDXL+ControlNet+LoRA를 CARLA GT 쌍으로 학습. 환각 검사(SAM2 분할 IoU) 동시 구축.
6. **3D 재구성 기준선**: gsplat으로 수집 시퀀스 장면 최적화해 시점 이동 품질 상한 측정 (오프라인).
7. **실차 전이 준비**: PandaSet 평가, OpenCV fisheye/Kalibr 캘리브레이션 절차 정리. WoodScape는 평가 전용으로 쓸지 결정 후 접근.

각 단계는 기존 원칙대로 실행 검증 + GT 비교 수치를 남긴다.

## 9. Lee 결정 필요 선택지

1. **라이선스 자세**: (a) 상업-깨끗만 본선(A안) (b) 연구 전용 포함해 품질 우선(C안 병행, 격리) (c) 개인 연구라 라이선스 무관하게 최속 진행
2. **본선 방향**: A안 기하 우선 / B안 생성 우선 / A+B 병행(제안)
3. **WoodScape 접근 여부**: 평가 전용으로라도 받을지 (구성은 가장 닮았으나 비상업·게이트)
4. **DINOv3 게이트 신청 여부**: 커스텀 라이선스 수용하고 소형 모델 접근을 신청할지, DINOv2로 충분한지
5. **다음 일일 단계 착수 항목**: §8의 1번(깊이 교체)부터 갈지, 2번(잔상 제거, 기존 체크리스트 항목)부터 갈지

## 출처 (2026-12-15 검색 확인)

- DINOv3 라이선스: https://huggingface.co/facebook/dinov3-vitl16-chmv2-dpt-head/blob/main/LICENSE.md , https://roboflow.com/blog/train-dinov3
- DINOv2/SAM2 Apache-2.0: https://www.irurueta.com/ai/hugging-face/vision-models.html
- Depth Anything V2 라이선스·VRAM: https://modelsthatrun.dev/models/depth-anything-v2/
- Depth Anything 3 라이선스·VRAM: https://modelsthatrun.dev/models/depth-anything-3/ , https://www.owl3d.com/guides/depth-anything
- VGGT 라이선스: https://www.openrobotics.dev/blog/vggt
- BEVFormer Apache-2.0: https://sourceforge.net/projects/bevformer.mirror/ , Autoware 통합 https://www.autoware.org/news/from-bevdet-to-bevformer
- LSS MIT: https://huggingface.co/manutheeng/beval_model_zoo (원본 MIT 언급)
- SurroundDepth MIT: https://www.codewithpapers.app/paper/surrounddepth-entangling-surrounding-views
- DrivingGaussian 학술 전용: https://github.com/VDIGPKU/DrivingGaussian
- INRIA 3DGS 비상업 / gsplat 대안: https://nexgpu.net/en/models/gaussian-splatting/
- gsplat/Nerfstudio Apache-2.0·VRAM: https://radiancefields.com/platforms/gsplat , https://radiancefields.com/platforms/nerfstudio
- Street Gaussians 라이선스: https://github.com/zju3dv/street_gaussians , DriveStudio MIT https://github.com/ziyc/drivestudio
- Open Reality View: https://github.com/niconielsen32/open-reality-view
- Difix 비상업: https://huggingface.co/nvidia/difix/blob/main/README.md
- SDXL 라이선스·VRAM: https://invoke.ai/users-guide/models/local-models/sdxl/
- ControlNet 라이선스: https://www.promptquorum.com/power-local-llm/controlnet-review
- FLUX 라이선스·VRAM: https://invoke.ai/users-guide/models/local-models/flux-1/
- Wan/CogVideoX 라이선스·VRAM: https://aialleyway.com/open-source-ai-video-generator/
- Cosmos 월드모델·VRAM: https://gpujournal.ai/story/cosmos3-nano-open-weights-nov-5
- LaMa/IOPaint Apache-2.0: https://github.com/Sanster/IOPaint
- SDXL LoRA 8GB: https://jihulab.com/affair3547/sd-scripts/-/tree/9cfa68c92fc45fe6e78745d1ec5544b3d7b5cf5f
- OpenCV 라이선스: https://opencv.org/license/
- Kalibr BSD: https://raw.githubusercontent.com/ethz-asl/kalibr/master/README.md
- OmniDet/WoodScape 코드 MIT·데이터 독점: https://raw.githubusercontent.com/valeoai/WoodScape/master/README.md , 데이터 조건 https://drive.google.com/file/d/12IrLnGfng6s-NogJLIvUZsCxF1NDA-FA/view
- nuScenes 조건: https://www.nuscenes.org/terms-of-use , 상업 https://www.nuscenes.org/terms-of-use-commercial
- Waymo 조건: https://waymo.com/open/terms/
- KITTI-360/DDAD/Argoverse2/PandaSet/A2D2 라이선스 비교: https://rlist.io/posts/autonomous-driving-datasets-2026
- SAM2 VRAM: https://deepwiki.com/royerlab/napari-segment-anything-2/4.4-choosing-a-model
- DINOv2 크기: https://kvynlim.github.io/industry-research/30-autonomy-stack/perception/overview/dinov2-foundation-models-driving
