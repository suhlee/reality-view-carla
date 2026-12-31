# V안 ORV 대안 등록

- 등록일: 2026-12-31 13:48 KST Lee 지시
- 문자: **V안**. 기존 A–U와 겹치지 않는 다음 문자다.
- 이름: **V안 ORV(Open Reality View) — DINO 특징 + 4D 공유 장면 표현 + 4DGS/MeanFlow/Planner 병렬 헤드**
- 분류: 기하+생성. 4DGS 헤드는 명시적 3D Gaussian 공간 표현을 예측하고, MeanFlow 헤드는 가상 카메라 Reality View를 생성하며, Planner 헤드는 주행 경로를 예측한다.
- 상태: **등록·보류, 실행 검증 전**. 코드, 사전학습 모델, 논문이 coming soon이라 현재 저장소는 프로젝트 페이지 중심이다. 성능·실시간성·입력 계약을 우리 CARLA 조건에서 검증하지 않았다.

## 구조

1. Surround camera 영상을 DINO image backbone으로 인코딩한다.
2. 4D foundation model이 카메라와 시간 축 특징을 하나의 공유 장면 표현으로 융합한다.
3. 세 헤드가 공유 표현을 병렬로 읽는다.
   - 4DGS head: 시간에 따라 변하는 3D Gaussian 예측
   - MeanFlow head: 임의 가상 카메라 시점의 Reality View 생성
   - Planner head: 차량 주행 경로 예측
4. 4DGS 결과를 MeanFlow에 직접 입력한다고 단정하지 않는다. 공개 설명은 병렬 헤드 구조다.

## 링크

- 프로젝트 페이지: https://openrealityview.github.io/open-reality-view/
- GitHub: https://github.com/OpenRealityView/open-reality-view

## 라이선스와 제한

- 코드 라이선스: Apache-2.0.
- 코드, 사전학습 모델, 논문: coming soon.
- 데이터셋은 비영리 라이선스 제한이 있다. nuScenes, nuPlan/NAVSIM, Argoverse 2, DDAD는 CC BY-NC-SA 4.0, KITTI는 CC BY-NC-SA 3.0, Waymo는 non-commercial 조건이다.
- 공개 설명은 모든 데이터셋이 non-commercial use only이며, 공개 checkpoint마다 학습 데이터 라이선스를 명시한다고 적는다.
- 따라서 코드가 Apache-2.0이어도 데이터·checkpoint 상업 사용 가능성은 별도 확인해야 한다.

## 우리 조건과의 관계

- 현재 본선 입력은 어안 4대 RGB + 깊이 센서다. ORV 공개 설명은 surround camera와 calibration/ego pose 중심이라 깊이 센서 입력 슬롯이 확인되지 않았다.
- G안 3DGS, T안 공간 생성, U안 MeanFlow/LCM 생성과 방향이 겹치지만, V안은 공유 장면 표현에서 4DGS와 MeanFlow와 Planner를 병렬로 읽는 별도 대안으로 둔다.
- 실행 전 확인 항목: 코드·가중치 공개 여부, fisheye/depth 입력 가능 여부, checkpoint 학습 데이터 라이선스, 추론 VRAM/속도, rear 8m/above 5m viewpoint 계약, 제거·셔플 대조군 설계.

## 기록 위치

- Space: 깊이센서 Space `rieolritibyu-gipisenseo-jaesilheom` 실험 로그 #163에 V안 등록 기록을 추가했다.
- 로컬 보고서: `results/2026-12-31_v_orv_alternative/report.md`
- 큐 기록 위치: 메인 `/mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md:115`, 서브1 `/mnt/data/suhlee/t-3d-space-20261230/queue_stage4_onward.md:76`, 서브2 `/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md:408`. V안은 코드 공개 전 보류 항목이라 실행 큐에 넣지 않고 등록 기록으로 둔다.
