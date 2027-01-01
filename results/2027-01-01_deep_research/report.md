# 심층 리서치 최종: 기존 안 보강과 추가 대안 (2027-01-01)

Lee 지시: 2027-01-01 10:30 KST. 인터넷, 유튜브, 논문, 동영상을 보고 지금 안들 중 보강할 것과 추가 대안을 만든다.

## 0. 결론 먼저

반복 실패의 핵심은 생성 모델이 약해서가 아니다. **조건 입력이 읽히지 않아도 점수가 유지되는 구조**가 핵심이다. 기하 화면/이전 화면 shortcut이 정답 대부분을 제공하고, 출력 정렬된 기하 조건까지 cross-attention이 스스로 위치를 찾게 맡기며, raw/geometry/시간/진단을 같은 통로에 넣어 간섭시키고, 학습 때 좋은 이전 화면과 추론 때 자기 생성 화면이 달라진다. 그래서 remove/far-shuffle ≈ fusion, attention entropy 약 0.995, geometry token cosine 뭉개짐이 반복된다.

문헌이 공통으로 가리키는 해법은 다섯 가지다.

1. **관측은 고정하고 구멍·경계·저신뢰 영역만 생성한다.** MotionWorld, ReconDreamer, GaussianWorld, T안 1위(0.7285)가 같은 방향이다.
2. **출력 정렬 조건은 attention으로 찾게 하지 말고 더하거나(dense residual/additive), 위치별 FiLM/adaLN으로 건다.** ControlNet/T2I-Adapter/WanDrive/Wan VACE/Cosmos Transfer 계열의 공통 구조다. Cross-attention은 전역·비정렬 조건에 맞고, 픽셀 정렬 기하에는 평균화로 무너질 수 있다.
3. **조건마다 통로와 주입 위치를 분리한다.** geometry/atlas/depth는 dense residual, raw fisheye는 ray 결합 local/register, pose/ego-motion은 global token, 이전 화면은 generator 시작점+신뢰도 mask, 진단 semantic/instance/box는 별도 arm local attention.
4. **토큰 사용을 강제하는 보조 감독과 대조군을 표준화한다.** flow 일관성, pose 교란(EXT/IMG/CAL), camera dropout, condition scale sweep, hard-shuffle(patch shuffle/flip/같은 도로 다른 차선), branch별 CFG 차이, 층별 gate·injection RMS/hidden RMS·key cosine 기록.
5. **이전 화면은 Self-Forcing식으로 자기 생성 rollout으로 학습한다.** GT 이전 화면 학습은 exposure bias를 만든다. seg8이 1-frame보다 나쁜 것은 segment 자체보다 자기 오차 누적과 최신 조건 재주입 부족으로 해석해야 한다.

어안 190°+깊이 센서 입력 슬롯을 동시에 가진 공개 모델은 찾지 못했다. 거의 모든 외부 모델은 nuScenes/Waymo 핀홀 6카메라 전제이고 깊이는 출력이다. 예외는 Instant NuRec/3DGUT의 비핀홀 렌더링과 SurroundNEXO의 희소 깊이 anchor뿐이다. 따라서 외부 모델을 그대로 가져오는 안은 없고, 구조만 가져와 CARLA 어안+깊이로 재학습하는 것이 전제다. 외부 PSNR/SSIM은 대표15와 직접 비교할 수 없다.

## 1. 출처와 확인 수준

표기: [A] 논문 원문·공식 저장소·공식 페이지 확인, [B] 2차 요약 경유, [C] 유튜브·기사·발언 인용으로 미검증.

- Tesla Reality View [C/B]: Tesla 공식 기술 논문은 없다. 확인 가능한 것은 FSD v15 rollout/release note 인용과 2026-11-22 Elon Musk X 설명 인용이다. UVE(Universal Vision Encoder) 18Hz, 약 3B 주행 모델과 약 1B Reality View 생성 모델이 특징 공유, conditional mean-flow, 이전 생성 화면+noise denoise, 8장/36fps segment를 UVE 4주기에 분산, 생성 중 최신 UVE 특징 layer 주입으로 지연 약 35% 개선 언급. UVE 내부 구조, 토큰 수, noise 수준, ego warp 명시 여부, 기하 오차는 미공개다. 유튜브 `The View Above Your Tesla Isn't From a Camera`(https://www.youtube.com/watch?v=HFuVho99kDQ)는 2차 해설이며 AI 도움 제작이 명시돼 있다. 영상은 제품 형태와 실패 양상 확인용이지 정량 근거가 아니다.
- MotionWorld [A]: arXiv:2612.47956, 2026-12-30. 정적 배경 ego-motion warp, Boundary-aware Conservative Completion(BCC)으로 warp 구멍만 보수적 완성, 동적 객체 instance trajectory와 SVME 가설 검증, MotionWorld-Refine은 해석적 prior 위에 correction만 학습. 입력은 occupancy라 RGB에 그대로 적용 불가. 코드/라이선스 미확인. ICLR desk reject 기록이 있다는 2차 언급이 있어 수치 주장은 보수적으로 본다.
- DriveWeave [A/B]: arXiv:2612.48186, 2026-12-30, ICLR 2027 표기. 4D Synchronized Register Attention으로 뷰·프레임 register 동기화, flow-guided photometric/geometric consistency loss. Waymo AbsRel 9.6%, unified-view SSIM 0.92 등은 요약 경유 수치다. 코드/라이선스 미확인, 어안·깊이 입력 슬롯 없음.
- WanDrive [A]: arXiv:2612.44723, 2026-12-28. text/camera token은 모든 블록 접근, structured control은 중간 블록 한 곳, image-aligned layout은 dense residual, object track은 frame-view local attention, HD map은 visibility-filtered ego-centric BEV memory retrieval. shared cross-attention과 unified ControlNet보다 우수 주장, multi-view FVD 12.3. 코드/라이선스 미확인.
- RoboGeo [A/B]: arXiv 2612.38470, 2026-12-23, CARLA 벤치마크, 코드 Apache-2.0으로 보고됨. 같은 장면을 카메라 기하만 바꿔 재렌더링해 EXT(이미지 그대로 extrinsic만 틀림)/IMG(이미지만 바뀜)/CAL(이미지+extrinsic 함께 올바름)를 분리 진단한다. 모델이 아니라 진단법으로 차용한다.
- MeanFlow [A]: NeurIPS 2025, 공식 JAX 코드 MIT. average velocity 학습으로 1-step 생성. ImageNet 256 FID 3.43. Tesla 구현 동일성은 미확인. Pixel MeanFlow arXiv:2601.22158은 VAE 없이 pixel x-prediction+velocity loss, ImageNet 256 FID 2.22 보고. 공식 가중치 사용 여부는 별도 확인 전 주장하지 않는다.
- Self Forcing [A]: NeurIPS 2025, arXiv:2506.08009. 학습 때도 자기 생성 frame을 context로 rollout해 train-test gap을 줄인다. Wan2.1-T2V-1.3B 기반 chunk-wise 17.0fps 보고. 코드 라이선스는 이번 조사에서 확정하지 못했다.
- DINOv2 registers [A]: Vision Transformers Need Registers, arXiv:2309.16588. register token이 global computation/artifact를 흡수해 patch 특징과 attention map을 깨끗하게 한다. DINOv2-with-registers는 Apache-2.0으로 보고돼 main line 후보. DINOv3는 기존 원칙대로 main line 제외.
- ControlNet/T2I-Adapter/IP-Adapter/Flamingo/DiT adaLN [A/B]: ControlNet은 frozen UNet+trainable encoder copy+multi-scale additive skip/middle injection+zero convolution. 코드 Apache-2.0, checkpoint OpenRAIL 별도. T2I-Adapter는 경량 multi-scale additive guidance. IP-Adapter decoupled cross-attention은 전역 style/identity용이라 픽셀 기하에는 부적합할 수 있다. Flamingo gated cross-attention tanh zero-init은 base 보호이지 입력 사용 강제가 아니다. DiT adaLN-Zero가 cross-attention보다 좋았다는 ablation은 spatial FiLM/per-pixel adaLN 후보 근거다.
- BEVFormer [A]: Apache-2.0. 격자 BEV query가 spatial cross-attention/deformable sampling으로 카메라 특징을 가져오고 temporal self-attention으로 과거 BEV와 융합. 투영은 핀홀 전제이나 어안 투영 함수 교체로 이식 가능성이 가장 낮지 않다. 깊이로 샘플링 높이를 고정하는 변형 가능.
- Feed-forward 3DGS [A/B]: DrivingForward AAAI 2025 MIT, DGGT CVPR 2026 Apache-2.0이나 VGGT 파생 파일 주의, STORM ICLR 2025 NVIDIA License로 main line 부적합, Instant NuRec Apache-2.0이나 nvdiffrast 제한 분리 필요, 3DGUT CVPR 2025 Apache-2.0이고 gsplat 포함, 어안 native 렌더링 부품. Street Gaussians/DrivingGaussian/OmniRe는 per-scene 최적화라 배포 등급이 달라 새 대안으로 올리지 않는다. DrivingGaussian은 학술 전용, OmniRe DriveStudio MIT이나 per-scene이다.
- Gaussian occupancy [A/B]: GaussianFormer/GaussianFormer-2/GaussianWorld/StreamOcc. GaussianWorld는 ego-motion 정렬, 동적 객체 국소 이동, 새로 관측된 영역 완성으로 분해한다. 전부 핀홀·semantic 감독 전제라 semantic을 빼고 깊이 occupancy로 재구성해야 한다. 라이선스 미확인 항목은 main line 투입 전 원문 확인 필요.
- Cosmos/Wan/Hunyuan/Difix/Fixer [B]: Cosmos Predict/Transfer 2.5는 code Apache-2.0, weights NVIDIA Open Model License로 요약됨. Transfer multi spatial condition ControlNet-style Sim2Real/Real2Real, Transfer2.5-2B probe 후보. Wan2.1/2.2 flow DiT+3D causal VAE, VACE context branch, Apache-2.0으로 요약됨. HunyuanVideo는 Tencent community license 제한으로 main line 부적합, single-stream token concat 구조 참조만. Difix는 연구/비상업, Fixer는 NVIDIA Open Model License 상업 가능 표기가 있으나 공식 카드 확인 전 사용 금지. 전부 크기·해상도·입력 슬롯·도메인 감사 후 probe만 가능하다.
- Open Reality View 정체성 주의: 기존 V 기록은 Apache-2.0, code/models coming soon이었다. 이번 검색에서는 niconielsen32/open-reality-view가 PolyForm Noncommercial, streaming Gaussian map, 약 0.2fps, LiDAR depth/dataset box stand-in으로 확인됐다. 같은 이름의 다른 프로젝트일 수 있어 인용·사용 전 정체성과 라이선스를 재조정해야 한다. V는 Tesla 구조 재현이 아니라 명시적 3D world+repair로 분류하는 편이 정확하다.
- reality-view-zero [C/B]: JasonG98 개인 프로젝트, MuJoCo 4카메라, DINOv3-B, Plücker ray, pixel Hourglass DiT MeanFlow 256×256. 라이선스 미확인, DINOv3 문제, CARLA 도로 아님. 구조 참고만 가능하다.

## 2. 공통 진단 패키지: 새 안보다 먼저 고정

모든 생성/어댑터 안에 공통으로 적용한다. 층 주입 ON/OFF 둘 다, 같은 조건에서 비교한다.

- fusion, branch remove, far-shuffle, hard-shuffle(patch shuffle, 좌우 flip, 같은 도로 다른 차선, 같은 장면 다른 카메라, 인접하지만 위치 다른 frame)
- condition scale sweep 0/0.5/1/2/4: 조건 강도를 바꿨을 때 출력이 얼마나 변하는지
- branch별 CFG/guidance 차이 norm: raw only, geometry only, both, neither
- camera dropout: 카메라 하나를 끄면 예측 가능하게 떨어지는지
- RoboGeo EXT/IMG/CAL: pose/ray를 실제로 읽는지, 이미지 변화에 반응하는지, 올바른 기하에서 회복되는지
- 이전 화면 remove/shuffle/nowarp와 최신 raw/geometry shuffle을 분리. 이전 화면 제거 하락만으로는 복사 증거일 수 있다.
- 층별 gate 값/gradient, injection RMS/hidden RMS, attention entropy, key cosine, logit variance 기록. 실패 유형을 gate 닫힘, attention 균일, key 뭉개짐, shortcut 지배로 분류한다.
- 평가 분리: 대표15/표시50 전체 SSIM, hole-only SSIM/edge, 경계 띠 seam, observed 영역 변형량, 정적/동적, 경계/차선, 먼 거리 sharpness, frame index별 하락, flicker, disocclusion 영역 점수.
- 판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 전체 SSIM만 오르고 hole/edge가 안 오르면 기하 화면 점수로 본다. blur로 산 SSIM은 승리가 아니다.

주의: QK-norm 강화는 logit variance를 줄여 균일 attention을 악화시킬 수 있다. 필요한 것은 key 구분, learnable temperature, relative position bias, local/deformable window, frozen generator query에 대한 Q LoRA/작은 projection이다. Token merging은 key 구분을 더 줄일 수 있어 지금은 권장하지 않는다. Register token은 보조이지 근본 치료가 아니며, register shuffle/camera별 교체/시간 교체 진단이 필요하다.

## 3. 기존 안 보강

### T 아틀라스 빈칸 UNet, 대표15 0.7285

1위인 이유는 전체 장면을 상상하지 않고 atlas 기하 위 빈칸만 채우기 때문이다. MotionWorld 원칙으로 굳힌다.

- 관측 칸 고정, hole+경계 띠만 residual 생성. hole 내부 거리, 관측 해상도, depth 신뢰도를 입력 채널로 제공.
- BCC식 보수적 완성: 경계 근처는 주변 구조를 강하게 따르고, 경계에서 먼 hole만 생성 자유도 확대. backward warp+BCC tau sweep.
- 동적 객체는 정적 atlas와 분리해 instance motion/SVME식 과거 재생 검증 후 반영. 객체 뒤 disocclusion만 hole 생성.
- register/deformable sampling은 보조로 시험하되, atlas remove/shuffle과 hole mask shuffle을 분리 보고.
- atlas range/resolution 분리, far sharpness 지표 추가. 전체 SSIM과 hole-only SSIM을 함께 낸다.

### O2 기하 화면+생성 보정, 대표15 0.6864

ReconDreamer식 아티팩트 한정 보정이 정공법이다.

- 보정 mask를 hole 경계, 깊이 불연속, 투영 겹침, 저신뢰 영역으로 제한. Keep/Erase/Write 잔차 헤드와 hole-only 보정.
- geometry는 dense residual, camera pose는 global token, raw RGB는 local/register 통로로 분리. 조건 분리+register rerun은 이미 큐 뒤에 기록된 방향과 일치한다.
- 이전 화면 재투입은 generator 시작점만, 신뢰도 mask와 noise sweep, prev remove/far-shuffle/nowarp 대조.
- 판정은 base 대비 ΔSSIM, hole 영역 Δ, edge retention, shuffle 하락으로 본다. generation 기여가 0이면 O2를 기하 안으로 재분류하고 생성 개선을 분리한다.

### F2 이전 화면 warp+현재 기하

- prev dropout 강화, prev는 시작점만, hole 영역 loss weight, Self-Forcing식 자기 생성 rollout 학습.
- 조건 분리+register rerun은 기존 F2 작업 뒤 큐 방향과 일치한다. layer injection ON/OFF, remove/far-shuffle 필수.

### V Open Reality View 구조 / V2 이전 화면 재투입, 대표15 0.6802

V는 명시적 3D world+repair, V2는 Tesla 공개 설명에 가장 가깝다. 둘 다 입력 사용 증거가 없다.

- WanDrive factorized conditioning A/B: 반복 주입 vs 중간 1회 분리 주입. 단, Lee의 층 주입 ON/OFF 규칙은 유지한다.
- DriveWeave register 분리, flow 일관성 손실, RoboGeo EXT 교란 대조군 추가.
- V2는 Self-Forcing 재학습, noise 수준 sweep, ego warp 정확도와 신뢰도 mask, frame별 최신 조건 재주입, frame index별 하락 측정.
- V2 arm 분리: GT prev+시작 조건만, 자기 생성 rollout+시작 조건만, 자기 생성 rollout+frame별 early/middle 재주입, 신뢰도 mask로 hole/저신뢰에만 강하게 주입.
- MeanFlow는 few-step이라 조건이 시작점에 들어가야 한다. geometry composite 시작점+residual only 구조를 시험한다. 공식 MeanFlow 가중치 사용은 확인 전 주장하지 않는다.

### W UVE식 시각 특징, probe 대표15 0.3543

W 실패를 시각 특징 방식 전체 실패로 일반화하면 안 된다. Tesla UVE와 우리 DINO/CNN 특징은 학습 규모와 목적이 다르다.

- 단독 전체 생성으로 두지 말고 T/O2 base 위 raw 특징 residual로 축소.
- DINOv2-with-registers, Plücker ray 결합, camera별 register, geometry dense residual 분리.
- Spatial Adapter 교체 arm 비교: local-window cross-attention vs spatial FiLM vs additive feature map.
- raw remove/shuffle/camera dropout gate 통과 전 확장 금지.

### X 깊이/기하/시간/진단 강하게, 어안 RGB 약하게

X는 “RGB 삭제”가 아니라 통로 제한으로 재정의하는 편이 문헌 근거에 맞다.

- geometry/depth/atlas: 출력 정렬 dense residual, 강하게.
- ego motion/camera pose: global token, 모든 block.
- 시간: frame register+flow consistency loss.
- raw fisheye: 전용 인코더 DINOv2-registers+RGB CNN, Plücker ray, local attention, 낮은 가중치 축 0/low/existing.
- 진단 semantic/map/waypoint/instance/actor box: 전용 인코더, 별도 diagnostic arm만, main line 채택 증거 아님.
- 이전 화면: generator 시작점+신뢰도 mask만, adapter 금지.
- base RGB가 약하거나 없으면 geometry 진단 통과 조합을 다시 측정한다. 공통 진단 패키지 통과 전 점수 비교 금지.

### G Gaussian 0.6778 / T-G 구멍 Gaussian 0.6751

- Gaussian 중심을 깊이 센서로 고정하고 공분산·불투명도·색 잔차만 예측. DrivingForward/Instant NuRec 구조에서 위치 예측 제거.
- 렌더러를 3DGUT(gsplat) 경로로 교체해 어안 원본 학습. undistort/crop 가장자리 손실 회피.
- 정적/동적 층 분리, DGGT lifespan으로 오래된 관측 자동 감쇠.
- T-G는 생성 전 과거 frame Gaussian을 ego-motion+flow로 목표 시점에 모아 amodal 집계, 남는 구멍만 생성.
- depth supervision을 point/Gaussian position supervision보다 먼저 둔다. Difix/Fixer repair는 라이선스 확인 후 부품 후보.

### B/C/E

- B SDXL: cross-attention only를 ControlNet식 multi-scale additive로 교체, Q LoRA, condition scale sweep 먼저. B/C/E ego Model3 별도 렌더링, surroundings만 생성 규칙 유지.
- C contrastive: hard negative, tau sweep, encoder 구분과 generator 사용을 분리 판정.
- E/E2: asymmetric branch dropout으로 shortcut branch를 더 자주 끄고, gate/RMS logging, 작은 양수 gate init arm. dropped branch는 learned null/far-scene token으로 교체해 remove 대조 분포와 맞춘다.

## 4. 추가 대안 후보와 이름 조정

아래 글자는 제안이며 Lee 승인 전 확정 대안이 아니다. 조사 파트마다 Y/Z/AA/AB 의미가 달라 하나로 조정했다.

### 후보 Y: ControlNet식 additive dual branch, 1순위

- raw warped/splatted feature와 geometry projection을 출력 격자에 정렬해 multi-scale additive로 주입. attention은 비정렬/hole 부분만.
- 장점: 지금 실패 원인인 “정렬 조건을 attention이 찾게 함”을 직접 제거. 기존 인코더 재사용 가능, 가장 빠른 검증.
- 대조: 같은 인코더로 cross-attention vs additive vs FiLM, condition scale sweep, hard-shuffle.
- 위험: 정렬이 틀리면 additive가 오류를 강하게 박는다. 정렬 오차와 신뢰도 mask를 함께 봐야 한다.

### 후보 Z: Spatial FiLM/adaLN

- geometry/raw feature가 위치별 scale/shift/gate를 만든다.
- 장점: DiT adaLN 근거, 위치 주소가 구조에 박힘.
- 위험: 과한 변조가 base를 덮을 수 있어 gate/RMS 기록 필수.

### 후보 AA: 어안 BEV query deformable atlas

- BEVFormer 구조의 투영만 어안 모델로 교체, 깊이로 샘플링 높이 고정, BEV 셀 query가 카메라 ray로 직접 샘플링, BEV 특징에서 뒤 8m·높이 5m 화면 디코딩.
- 장점: 위치가 박힌 query라 attention 균일·토큰 뭉개짐이 구조적으로 어렵다. Apache-2.0 부품.
- 위험: BEV에서 비스듬한 목표 화면으로 디코딩할 때 높이/가림 정보 손실. semantic 없이 깊이 occupancy로 재구성 필요.

### 후보 AB: 깊이 앵커링 feed-forward Gaussian+3DGUT

- 깊이 센서로 Gaussian 중심 고정, 잔차만 예측, 3DGUT 어안 렌더링, 정적/동적 층+lifespan, hole만 생성/repair.
- 장점: G 학습 난이도를 구조적으로 낮추고 shuffle 대조가 의미를 가짐. MIT/Apache 부품으로 구성 가능.
- 위험: 중심 고정이 깊이 오류를 고정할 수 있음. nvdiffrast 등 제한 부품 분리 필요.

### 후보 AC: Pixel MeanFlow Hourglass DiT+Plücker+DINOv2-registers

- VAE 없이 pixel x-prediction, Plücker ray geometry 조건, DINOv2-with-registers, geometry dense residual, 이전 화면 noise 시작점, 자기 생성 rollout.
- 장점: VAE latent 뭉개짐 회피, reality-view-zero 4카메라 구조와 접점, T 출력 정렬과 MeanFlow few-step 결합 가능.
- 위험: 1920 연산 급증, Hourglass bottleneck 먼 거리 손실, MeanFlow JVP 구현 난도. 512/768 probe에서 입력 사용 gate 통과 전 해상도 확장 금지.

### 후보 AD: 관측 memory 우선, never-seen hole만 생성

- 과거 fisheye/depth 관측을 ego motion으로 누적, 출력 픽셀마다 관측 횟수·최신성·해상도·depth 신뢰도 기록, 관측 영역 기하 합성, never-seen hole만 T식 UNet/pMF 생성, 동적 객체 별도 layer.
- 장점: MotionWorld BCC와 fisheye disocclusion 가설 직접 반영, 생성 부담 감소, 시간 일관성.
- 위험: 동적 잔상, ego pose 오차 누적, 오래된 관측 오류. T 확장으로 두는 편이 안전할 수 있다.

### 후보 AE: Gaussian occupancy streaming

- GaussianWorld 3분해(정렬/이동/완성)를 semantic 없이 깊이 occupancy로 재구성, 이전 Gaussian 재투입.
- 장점: V2 이전 화면 shortcut을 이전 Gaussian으로 바꿔 ego-motion 정렬 구조화.
- 위험: 라이선스 미확인, semantic 감독 제거 시 성능 근거 약함.

### 부품으로만 둘 것

- register token 동기화, flow-guided loss, RoboGeo pose 검증, WanDrive 조건 분리, hole-only/BCC, GradNorm식 loss balancing, LPIPS/edge/hole 지표, asymmetric branch dropout, branch CFG, condition scale sweep.
- Cosmos-Transfer2.5-2B, Wan2.1-VACE-1.3B는 정렬 조건 주입 상한 probe 후보이나 라이선스·크기·해상도·입력 슬롯·도메인 감사 전 main line 아님.
- single-stream token concat(Hunyuan 구조)과 local-window decoupled cross-attention은 Y/Z와 같은 인코더 비교 arm으로 충분하다. 별도 letter를 늘리면 같은 실패를 반복할 수 있다.

### 새 대안으로 올리면 안 되는 것

- Street Gaussians/DrivingGaussian/OmniRe: per-scene 최적화, 배포 등급 다름. 상한·설계 참조만.
- GAIA-2: 코드/가중치 비공개, 출력 시점 다름.
- Vista: 전방 단일 뷰 미래 생성, 출력 시점 다름. latent replacement 부품만 참고.
- Foundation4D: 코드 없음, 데이터셋 제한. 보조 과제 원칙만 참고.
- DINOv3 기반 모델, Difix 원본, STORM NVIDIA License, niconielsen32/open-reality-view PolyForm Noncommercial: main line 코드/가중치 사용 금지, 구조 참고만.

## 5. 권장 실험 순서

1. **공통 진단 표준화와 condition scale/hard-shuffle 먼저.** 기존 안 하나에서 조건 강도와 hard-shuffle 반응을 측정해 실패 유형을 분류한다. 이게 없으면 새 안도 같은 실패를 반복한다.
2. **Y additive vs Z FiLM vs 기존 cross-attention, 같은 인코더 비교.** 가장 빠른 원인 분리. 층 주입 ON/OFF, remove/far-shuffle/hard-shuffle, gate/RMS 기록.
3. **T/AD hole-only memory 확장.** 현재 1위를 버리지 말고 관측 memory와 BCC 보수적 완성을 붙인다. hole-only 지표로 판정.
4. **V2 Self-Forcing 재학습.** GT prev를 자기 생성 rollout으로 바꾸고 noise sweep, 신뢰도 mask, 최신 조건 재주입 분리.
5. **O2/F2 기존 작업 뒤 register+조건 분리 rerun.** 이미 큐 방향과 일치. 여기에 additive/FiLM 비교와 condition scale을 붙이면 효과가 가려지지 않는다.
6. **X를 WanDrive식으로 재정의해 probe.** geometry dense, pose global, raw local/register, 진단 별도 arm.
7. **AA BEV query와 AB 깊이 앵커링 Gaussian 중 하나를 구조 교체 후보로 probe.** 둘 다 위치 주소가 구조에 박혀 shuffle 대조가 의미를 가진다.
8. **AC Pixel MeanFlow는 512/768 입력 사용 gate 통과 후에만 확장.** 해상도부터 올리면 실패 원인 분리가 안 된다.

## 6. Gemini 의견

Coordinator가 Gemini에 텍스트 요약만 전달했다. 모델 `gemini-3.5-flash-lite`, 개인/서버/자격증명 자료 없음. Gemini 의견은 register token+조건 분리 주입 우선, LPIPS/hole-masked loss, spherical/perceptual loss, pose reprojection 보조 손실이었다. 내부 이름과 출처는 불확실하다고 스스로 표시했다. 별도 Gemini 심층 리서치도 register+조건 분리, GradNorm, flow loss, camera pose 검증, Deformable Fisheye UNet 방향으로 수렴했다는 보고가 있었다. Gemini 의견은 외부 의견이며 Lee 결정이 아니다.

## 7. 최종 의견

Tesla Reality View의 본질은 거대한 생성 모델이 매 frame 그림을 그리는 것이 아니다. 주행용으로 압축된 UVE 특징을 공유하고, 이전 생성 화면을 noise로 흔든 뒤, 최신 특징으로 segment를 다시 denoise하는 폐루프다. Lee 프로젝트에는 그 UVE가 없다. 대신 depth sensor, atlas, geometry screen이라는 강한 기하 prior가 있다.

따라서 최선은 geometry를 버리고 순수 생성으로 가는 것이 아니라 역할 분리다.

- geometry: 관측 영역과 공간 배치
- 이전 화면: 시간 연속성, 단 noise와 신뢰도 mask로 제한
- raw fisheye: 최신 색·질감·객체 변화
- depth/atlas: hole 위치와 신뢰도
- register/pose token: 카메라·시간 공통 좌표계
- 생성 모델: never-seen hole과 불확실 영역

이 역할 분리가 gate로 증명될 때만 다음 대안을 여는 것이 맞다. 가장 먼저 할 일은 새 letter를 늘리는 것이 아니라, 기존 안 하나에서 condition scale+hard-shuffle로 입력 사용을 측정하고, 같은 인코더로 additive/FiLM/cross-attention을 비교하는 것이다. 그 다음 T hole-only memory와 V2 Self-Forcing이 가장 근거가 강하다.
