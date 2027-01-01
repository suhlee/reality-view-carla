# 부품 교체 표

| 부품 | 출처 | 적용 안 | 교체 방식 | 대조 |
|---|---|---|---|---|
| hole-only 생성 | MotionWorld | X, O2 재투입, F2 | 관측 고정, 구멍만 생성 | 전체 생성 vs hole-only |
| backward warp + BCC | MotionWorld | X, O2, F2, W | 경계 빈틈만 채움 | BCC on/off |
| register token | DriveWeave | W, X | 카메라×시간 register 동기화 | register remove/shuffle |
| flow-guided loss | DriveWeave | X, O2, F2 | photometric/geometric 일관성 | flow loss on/off |
| 카메라 자세 검증 | RoboGeo | 모든 어댑터 안 | 자세 회전/교란 검증 | correct vs perturbed pose |
| 조건 분리 주입 | WanDrive | X, W, O2 재투입, F2, B/C/E 등 생성·어댑터 안 | 조건별 전용 인코더로 분리하고, 전역 조건(텍스트·카메라)은 모든 블록이 보게 하며 구조화된 제어(기하·진단 등)는 중간 블록 한 곳에만 주입 | 통합 주입 vs 조건 분리, 중간 블록만 vs 전 층 주입, 조건별 remove/far-shuffle |

층 주입 ON/OFF는 생성 실험마다 모두 비교한다.

## WanDrive 조건 분리 부품 기록 (2027-01-01)

- 출처: WanDrive, arXiv:2612.44723v1 (2026-12-28 공개). 텍스트와 카메라 정보는 모든 블록이 보게 하고, 구조화된 제어는 중간 블록 한 곳에만 넣어 통합 ControlNet 대비 추가 파라미터를 98.4% 줄였다는 보고.
- 우리 적용: 조건을 한 통로에 몰지 않고 조건별 전용 인코더(raw 어안 RGB / geometry / 시간 / 진단)로 분리한다. 전역 조건은 생성기 전 층에, 구조화된 제어 조건은 중간 층에만 주입하는 팔을 기존 전 층 주입 팔과 비교한다.
- 판정: 층 주입 ON/OFF 둘 다 실험하고, 조건별 remove/far-shuffle에서 fusion이 둘 다 이길 때만 입력 사용 증거로 인정한다.
