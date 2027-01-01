# 이전 설계 vs 보강된 설계 전체 비교 (v2)

![이전 설계 vs 보강된 설계 v2](before_after_design_v2.png)

- 이전: 기하/이전 화면 shortcut 위에 조건을 순차 추가, 채널 concat, 위치 약한 토큰, 전체 화면 생성 → remove/shuffle ≈ fusion, 입력 사용 증거 없음.
- 보강 전체: 전용 인코더 → 병렬 인코더+Spatial Adapter → raw+geometry 축소 → 어댑터 전달 원칙(patch xy·camera ray·pose·yaw sin/cos·시간·modality, 출력 정렬, branch dropout, far-shuffle, 주입 RMS/hidden RMS) → geometry 진단 통과 조합(base RGB+xy+LayerNorm+centering+InfoNCE 0.5만, aux 제외) → 층 주입 ON/OFF 둘 다 → 이전 화면 warp+노이즈 구간8·최신 층 주입(생성기 시작점만) → 관측 고정·구멍/경계만 생성 → pose branch+조건별 통로 분리 → register token+조건 분리 주입 → flow loss·pose 교란·BCC·Self-Forcing 부품 → ego 따로 합성·1920 축 표기.
- 판정·진단: 본학습 전 cosine/branch gradient/attention entropy/8장면 overfit, fusion > remove 이고 fusion > far-shuffle, 게이트 ΔSSIM ≥ +0.01, 엣지 유지 80%, 표시50 하락 없음. 진단 semantic/map/waypoint/instance/actor box는 진단 arm 전용.

## 입체 플로우 두 장 (v3)

![이전 설계 입체 플로우](before_design_3d_flow.png)
![보강된 설계 입체 플로우](after_design_3d_flow.png)

- 1장 이전: 입력 → shortcut 바탕 → 조건 순차 추가 → 약한 어댑터 → 전체 재생성 → remove/shuffle ≈ fusion. shortcut 우회로를 굵은 화살표로 표시.
- 2장 보강: raw/geometry/pose·시간/진단 병렬 전용 인코더 → Spatial Adapter+register token → 생성기 층 주입 ON/OFF·조건 분리 주입 → 관측 고정·구멍 생성·ego 합성. 이전 화면 구간8은 생성기 시작점만.

## 완전판 입체 플로우 4장 (v4)

![이전 설계](complete_before_3d_flow.png)
![보강된 설계](complete_after_3d_flow.png)
![보강 목록 A](complete_reinforcement_a.png)
![보강 목록 B](complete_reinforcement_b.png)

- 1장 이전: shortcut 바탕, 조건 순차 추가, 위치 약한 어댑터, 전체 화면 재생성, remove/far-shuffle ≈ fusion 증거.
- 2장 보강 플로우: raw/geometry/pose·시간/진단 병렬 전용 인코더 → Spatial Adapter+register → 조건 분리 층 주입 ON/OFF → 관측 고정·구멍/경계만 생성·ego 따로 합성. 이전 화면은 warp+노이즈로 생성기 시작점만.
- 3장 보강 A: 전용 인코더, 병렬 구조, raw+geometry 축소, 어댑터 전달, geometry 진단 통과 조합, 본학습 전 진단, 조건 통로 분리, register·조건 분리 주입.
- 4장 보강 B: 관측/미관측 분리, ego 분리, 층 주입 ON/OFF, 이전 화면 구간8·최신층, BCC/flow/RoboGeo/SVME/Keep-Erase-Write 부품, 학습 보강, 1920·서버 규칙, 판정 게이트와 적용 범위.

## C·U2 방식 녹인 판 (v5)

![이전 설계 C·U2식](before_c_u2_style.png)
![보강된 설계 C·U2식](after_c_u2_style.png)

- C 설계 그림식: 밝은 배경, 둥근 파스텔 박스, 왼쪽 입력/위치/branch → 가운데 어댑터/분리 → 오른쪽 생성기/합성/결과 플로우, 아래 판정 문장.
- U2 설계 그림식: 왼쪽 branch 나열(입력·raw·시맨틱 진단·geometry·pose·시간) → 마스크로 분리 ★ + 조건 분리 주입 ★ → 생성기 → 합성 → 최종 화면, 아래 대조·판정·주의 바.
- 이전: shortcut 바탕, 순차 추가, 채널 concat, 위치 약한 토큰, 전체 재생성, 합성 없음 → remove/shuffle ≈ fusion.
- 보강: 병렬 전용 인코더, 마스크 분리 관측 고정·구멍/경계만 생성, 조건 분리 주입, 층 주입 ON/OFF, 이전 구간8 warp+노이즈 생성기 시작점만, ego 따로 합성, 진단 arm 전용 표기.
