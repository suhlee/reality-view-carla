# 최종 전체 설계 그림

Lee가 좋아한 C, U2, X 미관측 흐름, X 설계, W, T-G 전체 연결, T 전체 연결, T 설계, V2 설계, V 전체 구조, U 처음 설계 방식을 종합한 일반 설계 그림이다.

![최종 전체 설계](final_general_design.png)

## 종합한 방식

- 밝은 배경, 둥근 파스텔 박스, 번호가 있는 열 제목, 왼쪽 입력에서 오른쪽 출력으로 이어지는 전체 연결 플로우를 사용했다.
- 입력 branch와 전용 인코더를 병렬 lane으로 나눴다: 어안 RGB 시각 특징, 깊이·geometry, pose·시간, 진단 전용, 이전 생성 구간.
- X 미관측 흐름처럼 마스크 분리와 빨간 점선 미관측 전용 구간을 중심에 뒀다. 관측 영역은 생성기를 거치지 않고 고정 복사한다.
- T/T-G처럼 같은 좌표(x, y)를 공유해 관측 atlas/Gaussian은 고정 통과시키고, 구멍 셀·경계 띠만 생성한다.
- V/V2처럼 Spatial Adapter, 공유 장면 표현, 생성·Gaussian·Planner head를 나눴다.
- W/U처럼 최근 시각 특징 구간 재사용, 이전 생성 구간 8개 warp+노이즈 시작점, 출력 구간 피드백 루프를 표시했다. 이전 화면은 adapter가 아니라 생성 head 시작점으로 직접 들어간다.
- C처럼 ego Model3 따로 합성, 관측 고정 합성, 위치손실과 판정 문장을 넣었다.
- U2처럼 조건 분리 주입을 명시했다: raw는 local/register, geometry는 dense residual·additive, pose·시간은 전역 token, 진단은 전용 dense이되 진단 arm 전용이다.
- 층 주입 ON/OFF, 최신 특징 재주입, register token, branch dropout, far-shuffle, 본학습 전 진단, remove/far-shuffle 판정, 게이트와 해상도 축 표기를 하단 패널에 넣었다.

## 주의

- 이 그림은 특정 알파벳 안의 실행 결과가 아니라, 지금까지 보강한 설계를 일반화한 최종 전체 그림이다.
- 본선 입력은 어안 RGB 4대 + 깊이 센서다. semantic/map/waypoint/instance/actor box는 진단 arm 전용이며 본선 채택 근거로 쓰지 않는다.
- 입력 사용 증거는 fusion이 remove와 far-shuffle을 모두 이길 때만 인정한다.

파일: `final_general_design.png`, `make_final_general_design.py`, `report.md`

## 보류 기록: 미관측까지 3D로 만들기 (Lee 지시 2027-01-01 11:49 KST)

- 현재 최종 설계는 관측 영역을 3D(geometry/atlas/Gaussian)로 만들고, 미관측 구멍+경계 띠만 2D 생성으로 채운 뒤 합치는 구조다.
- Lee가 "미관측까지 3D로 못하나"라고 물었고, 가능하다고 답했다. 이어서 Lee가 "그건 지금 하던더 다 끝나면 다시 해보자"고 지시했다.
- 따라서 미관측까지 3D로 만드는 방향(미관측 영역도 atlas/Gaussian/3D 표현으로 생성·완성해 렌더링하는 방식)은 **지금 큐에 넣지 않고 보류**한다. 지금 하던 작업(메인 B 병렬, 서브1 T 병렬, 서브2 Q15 등 진행 중·대기 중 큐 항목)이 다 끝난 뒤에 다시 꺼내서 검토·실험한다.
- 재개 시 확인할 것: 미관측 3D 표현 방식(atlas 셀 완성 vs Gaussian 추가 vs occupancy 등), 관측 고정 유지 여부, 조건 입력 통로 분리·층 주입 ON/OFF·remove/far-shuffle 판정 기준은 기존 보강 원칙 그대로 적용.
