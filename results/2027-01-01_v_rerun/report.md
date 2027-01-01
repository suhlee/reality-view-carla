# V 재실험 (서브2, 2027-01-01)

## 무엇인가
V안 = Open Reality View 구조 참고, 병렬 인코더 + Spatial Adapter → 공유 장면 표현 → MeanFlow 목적함수(reduced, 공식 가중치 없음) 생성 헤드 + 4DGS(gsplat) + Planner. 이전 생성 화면 없음(V2와 차이). Q14 재실험 완료 후 다음 큐로 실행, 깊이 재수집·true1920은 큐 맨 마지막 이동 유지.

## 조건
- raw(어안 RGB DINOv2+CNN) + geometry(출력 정렬 base RGB + 관측/구멍 마스크·거리) + pose 별도 branch. 관측 고정 feather48_a30, 구멍/경계만 residual, ego Model3 따로 합성.
- 층 주입 ON(v_on: e2/e3/e4/d3/d2) vs OFF(v_off) 각 600스텝 batch8. branch dropout 0.25, far-shuffle hard-negative 대조, 주입 RMS/hidden RMS 기록 + cap 0.15.
- 768×432 캐시, native 1920 아님. VRAM 시작 free 96,172/97,238MiB(98.9%), 30% 규칙 충족.
- 3종(시맨틱·인스턴스·actor box): 서브2에 인스턴스·actor box 캐시 없어 진단 arm 막힘 기록, 부분·대체로 3종 판정 안 함. 본선 raw+geometry+pose만 실행.
- 코드 서브2 `/mnt/hdd/suhlee/v-orv-probe-20261231/v_rerun_experiment.py` SHA-256 88ee9b9dda3f50f27519d312133783d45b86af17ed721c65ead5a8414da401a2, 출력 `v_rerun_20270101/`(summary.json, media), 로그 `v_rerun_20270101.log`, PID 890175.

## 토큰 붕괴 진단 (본학습 전)
- 1차: geometry cosine 0.99913(임베딩 전 0.99905) — xy 탓이 아니라 내용 토큰 자체 붕괴, geometry gradient raw의 약 1/17. 진단 게이트로 본학습 금지.
- 원인: 학습된 geometry 인코더 + base RGB conv 채널 zero-init이라 base RGB가 초기 무시됨. centering 순서도 수정(내용 토큰만 LayerNorm→centering→xy, modality/ray/pose 0.1 축소).
- 조치: geometry/depth 인코더만 재초기화(base RGB 채널 포함) → geometry cosine 0.68902(임베딩 전 0.66792), rgb 0.88742, geometry gradient 0.00275/raw 0.0104 = 0.26(기준 0.2~5.0 통과), entropy 6.8447/7.0809 = 0.967(기준 0.95 소폭 초과), overfit8 손실 0.43089→0.33346(-22.6%, 기준 30% 미달), far-shuffle gap 0.00116(기준 0.005 미달). pose cosine 0.99985는 리그 고정 자세라 장면 간 원래 동일에 가까움.
- 즉 토큰 구분은 살렸지만 attention 균일·overfit·gap은 여전히 기준 미달인 상태로 본학습에 들어갔다(기록).

## 결과
입력 대표15 0.6788 / 표시50 0.6891. 게이트 대표15 ≥0.6902(V/V2 최고 0.6802+0.01; 입력+0.01=0.6888 병기), edge 유지 ≥80%, 표시50 하락 없음.

| 팔 | 대표15 | 표시50 | edge_f1 대표15 | hole_mae 대표15 |
|---|---|---|---|---|
| v_on (층 주입 ON) | 0.6700 | 0.6881 | 0.5251 | 22.64 |
| v_off (층 주입 OFF) | 0.6702 | 0.6879 | 0.5244 | 22.89 |
| 입력 | 0.6788 | 0.6891 | 0.5237 | 22.85 |

- 게이트 미달: 두 팔 모두 입력보다 낮음(-0.0088/-0.0086), 표시50도 하락(-0.0010/-0.0012). edge 유지는 통과(약 100%).
- 층 주입 ON vs OFF 차이 없음(ON이 대표15 -0.0002, 표시50 +0.0002).
- 입력 사용 증거 없음: v_on all_remove 0.6712 > normal 0.6700, all_shuffle 0.6699, remove_rgb 0.6703, remove_depth_geom 0.6711, remove/shuffle_pose 0.6700 동일. fusion이 remove와 far-shuffle을 모두 이기지 못함.
- 4DGS 기여만 있음: no_4dgs 대표15 0.6345(v_on)/0.6356(v_off)로 크게 하락.
- 사진 확인: v_on/all_remove/all_shuffle 육안 거의 동일, 구멍 영역 뭉개짐·번짐 그대로. 동영상 GT|result H.264 1024×288 yuv420p 10fps 50프레임 검증, ON/OFF 파일 서로 다름.

## 왜 안 됐나 / 무엇이 필요한가
1. 토큰 구분(cosine)은 고쳤지만, 생성기가 조건을 읽어 점수로 바꿀 통로가 약하다: attention entropy 0.967 균일, overfit 감소 22.6%·far-shuffle gap 0.00116으로 진단 기준 미달이 결과로 이어졌다.
2. 관측 고정+feather 합성에서 생성 기여 범위가 좁고(구멍/경계 alpha 최대 0.30), geometry/4DGS 바탕이 점수를 지배해 조건 효과가 묻힌다. all_remove가 더 높은 것이 증거.
3. geometry 인코더 재초기화로 600스텝은 인코더를 다시 배우기엔 짧을 수 있다(학습량 축 분리 필요).
4. 필요한 것(기대 효과 순): (a) dense residual/FiLM 등 공간 강제 통로로 조건 주입 방식 교체(Y안·조건 분리 주입과 연결), (b) hole+boundary 전용 손실·평가로 생성 범위와 지표를 맞춤, (c) geometry 인코더 사전학습 또는 학습량 증가 축, (d) attention 국소화(hole+boundary 제한)·온도 조정, (e) 시맨틱·인스턴스·actor box 진단 3종은 CARLA 드라이버 복구 후 수집해 완성.

## 최종 의견
V 재실험은 게이트 미달·입력 사용 증거 없음으로 채택 근거 없음. 다만 geometry 토큰 붕괴 원인(학습된 인코더 + base RGB zero-init)과 재초기화 해법(cosine 0.999→0.689)은 다른 어댑터 실험에도 적용할 가치가 있는 진단 성과다. V 자체는 V4(미관측 분리) 큐에서 조건 통로를 바꾼 형태로 다시 보는 편이 맞고, 같은 구조 반복은 보류.

## Q15 보강 + Q14 결합 (Lee 지시 2027-01-01 13:34 KST)
- Q15 보강 항목은 서브2 큐 715행에 존재. 현재 실행 중이던 V 재실험은 중단하지 않았고, 결합 설계를 큐 761행에 append·grep 검증했다. Q15 보강 도달 시 그 설계대로 실행한다.
- 결합 설계: 관측 고정, hole+boundary만 생성, ego 따로 합성, hole/boundary SSIM·edge·차선 연속성 별도 평가, semantic_completed+불확실성, 원본/전파/전파+불확실성 비교. Q14 교훈 반영: nocontrast 기준 팔 + 대조 가중 축소 팔 분리, attention entropy 해소(FiLM 단순화 ablation/국소 attention), 시맨틱 가지 gradient 강화 팔, far-shuffle gap 재측정. 대조 channel/fusion/remove/hardshuffle/farshuffle/층 주입 ON·OFF + counterfactual. 3종 캐시 없으면 막힘 기록, CARLA 복구 후 수집 전제. 게이트 입력+0.01, 768 캐시 명시, 진단 전용.
