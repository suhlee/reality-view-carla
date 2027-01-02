# Reality View 실험 교훈 원장 (Lessons Ledger)

Lee 지시 2027-01-01 15:42 KST: 실험 교훈을 다음 실험들에 매번 누적해서 쌓아 어디가 구멍인지 찾는다.
실행 중인 팔은 중단하지 않고, 다음 실험/다음 팔부터 적용한다.

## 운영 규칙

- 각 실험 종료 시 이 원장에 누적 기록한다. 항목: 실험/서버/조건, 점수·게이트, 입력 사용 증거(remove/far-shuffle), 토큰 진단(cosine/gradient/entropy/overfit/gap), 왜 미달/통과인지 증거, 무엇이 필요한지, 다음 실험에 적용한 조치와 그 결과(해결/미해결), 남은 구멍 후보 순위.
- 다음 실험 시작 전 원장에서 관련 구멍을 점검 체크포인트로 적용한다.
- 실험 종료 시 조치 효과를 원장에 되먹임한다(해결/미해결/악화).
- 같은 구멍이 반복되면 구조 문제로 승격해 Lee에게 보고한다.

## 구멍 후보 순위 (2027-01-01 15:42 기준)

1. adapter 입력 미반영 — 토큰 구분이 있어도 결과가 안 바뀜 (구조 문제 후보)
2. 토큰 붕괴 — cosine 0.99 수준, 조건 구분 상실
3. shortcut/feather 희석 — 관측 고정·합성이 점수 지배, 조건 효과 묻힘
4. attention 균일 — entropy 0.95 초과, 위치 선택 안 됨
5. 시맨틱 구멍 안쪽 비어 있음 — 생성할 곳 정보 부재
6. geometry zero-init — base RGB 무시
7. 정렬 캐시 부재 — 진단 3종 프레임 정렬 미확보
8. CARLA 드라이버 불일치 — 서브1/서브2 수집 차단

## 초기 항목 (확정된 구멍)

### G1. 토큰 붕괴
- 증거: O2 FLUX geometry cosine 1.0, V2 geometry 0.99917/pose 0.99985, T 병렬 geometry 0.98944, B 병렬 raw 0.9989/geometry 0.9993/pose 1.0. 전부 입력 사용 증거 없음으로 종료.
- 조치: geometry 진단 통과 조합(base RGB+xy+LayerNorm+centering+far InfoNCE 0.5), centering 순서 수정, 본학습 전 진단 게이트(cosine≥0.99 본학습 금지).
- 결과: V 재실험 cosine 0.99913→0.68902 회복(부분 해결). 단 점수·증거는 여전히 미달이라 토큰 구분만으로 부족.
- 상태: 미해결(완화 중).

### G2. adapter 입력 미반영
- 증거: O2 부품 8팔 register/condsep/both 차이 0.0001 이내, remove/shuffle=fusion. B/C/E, V, V2, T 병렬, stage d 전부 fusion이 remove/far-shuffle을 이기지 못함. Q15만 작은 증거(fusion-remove +0.0020).
- 조치 후보: dense residual/FiLM 공간 강제 통로, raw 생성본 기준 평가, hole+boundary 전용 손실·평가.
- 상태: 미해결, 구조 문제 승격 후보 1순위.

### G3. shortcut/feather 희석
- 증거: O2 부품 feather48_a30+strength 0.3 합성이 adapter 효과 희석, prev_none이 fusion보다 높음. T base atlas+harmonic 0.7285 지배, stage a~d 전부 base 미달.
- 조치: 관측 고정·구멍+경계만 생성, hole/boundary 지표 분리, raw 생성본 평가, 합성 비율 축.
- 상태: 미해결.

### G4. geometry zero-init
- 증거: V 재실험 학습된 geometry 인코더+base RGB zero-init → cosine 0.99913, gradient raw의 1/17.
- 조치: geometry/depth 인코더 재초기화(base RGB 채널 포함), 재사용 전 cosine 측정.
- 결과: cosine 0.68902, gradient 비율 0.26 회복.
- 상태: 조치법 확정, 매 실험 점검 필요.

### G5. attention 균일
- 증거: Q14 entropy 0.96~0.99, V 0.967, T 병렬 0.9946.
- 조치 후보: 국소 attention, 온도 조정, FiLM 단순화 ablation.
- 상태: 미해결.

### G6. 시맨틱 구멍 안쪽 비어 있음
- 증거: Q14 fusion 0.6859/nocontrast 0.6864, Q15 fusion 0.6866, 이득 작음. 구멍 안쪽 시맨틱 부재가 원인 후보.
- 조치: semantic_completed(지도/웨이포인트/차선/깊이 평면 전파)+불확실성 마스크, Q15 보강+Q14 결합 설계 큐 761행.
- 상태: 미해결, 실행 대기.

### G7. 정렬 캐시 부재
- 증거: 서브2 인스턴스·actor box 정렬 캐시 없음, 서브1 기존 캐시 2,598프레임은 서브2 8런 1,221프레임과 미정렬.
- 조치: 서브1 정렬 수집 시도 → CARLA 드라이버로 막힘. 메인 actor box만 수집 완료(15:27), 인스턴스 여전히 부재.
- 상태: 부분 해결(actor), 인스턴스 미해결.

### G8. CARLA 드라이버 불일치
- 증거: 서브1 커널 620.73.04 vs 라이브러리 620.85.02, 서브2 커널 580.196.07 vs 라이브러리 580.196.11. CARLA 기동 즉시 종료, Vulkan VK_ERROR_INCOMPATIBLE_DRIVER.
- 조치: 모듈 재로드는 다른 사용자 작업·sudo 문제로 보류. 재부팅은 공유 서버 결정 필요.
- 상태: 미해결, 수집·깊이 재수집 차단.

## 누적 기록 양식

### [날짜] 실험명 (서버)
- 조건:
- 점수·게이트: 대표15 / 표시50 / edge / 게이트 통과·미달
- 입력 사용 증거: fusion vs remove / far-shuffle
- 토큰 진단: cosine / gradient / entropy / overfit / gap
- 왜 미달/통과인지 증거:
- 무엇이 필요한지:
- 적용한 조치와 결과: 해결/미해결/악화
- 남은 구멍 후보 순위 변화:

## 서브1 target-map 개선 + 카메라 시맨틱 재실험 (2027-01-01 17:09 완료)
- 조건: atlas1536 +-15m cell1.95cm, render1920x1080, GT1280x720 upscale, 카메라 시맨틱 FiLM 진단 전용, 관측 고정, ego 따로, 1500스텝.
- 점수 대표15/표시50: 기준선 0.7285/0.6720, targetmap ON 0.7283/0.6709, OFF 0.7284/0.6711, remove 0.7285/0.6713, farshuffle 0.7284/0.6712. 게이트 0.7385 미달, edge 약 100.5% 통과, 표시50 하락.
- 입력 증거 없음: fusion < remove/farshuffle. 진단 cosine max 0.424, overfit 감소 89.3%이나 FiLM zero-init으로 시맨틱 인코더 초기 gradient 0.
- 왜: 관측 atlas/harmonic shortcut 지배, 구멍 안 시맨틱 정보 약함, 목표 지도 가중 개선만으로 FiLM 입력이 읽히지 않음.
- 필요한 것: semantic_completed+불확실도, FiLM zero-init 재검토/gradient 비율 목표, 구멍·경계 손실/평가 분리, 진단 3종 정렬 캐시.
- 다음: atlas range +-20m/2048 시작 17:12.

## 2027-01-01 서브1 atlas range20_2048
- 조건: atlas ±20m 2048 cell1.953cm, crop768=15m, render1920, 카메라 시맨틱 fusion 진단 전용, 1500스텝, alignment bad21 제외.
- 점수/게이트: 대표15 0.7302/표시50 0.6727, 같은 summary base1536 0.7307/0.6742 대비 -0.0005/-0.0015, 게이트 0.7385 미달, edge_ret 1.0069 통과, 표시50 하락.
- 입력 증거: remove/far-shuffle 대조 없음 → 증거 없음/미측정. holdout 미관측 L1 0.03931 > harmonic 0.03672.
- 왜: crop이 15m라 범위 확대 맥락이 학습에 안 들어감, 시맨틱 구멍 빔, 관측/harmonic shortcut, 비 raw 0.6199 붕괴를 rainfb가 가림.
- 조치: T 보강에 semantic_completed+불확실도, FiLM 비-zero, 구멍·경계 손실 분리, ON/OFF, remove/far-shuffle+counterfactual 적용해 시작. 진단3종 BLOCKED 유지.
- 남은 구멍 순위: 1 adapter 입력 미반영, 2 시맨틱 구멍 빔, 3 shortcut/rainfb 가림, 4 토큰 붕괴, 5 정렬 캐시 없음.

## 2027-01-01 메인 C2
- 조건: SDXL 768, 관측 고정·구멍+경계만 생성, ego 따로, geometry dense residual, raw 전용, pose/time 전역, 층 주입 ON/OFF 2424스텝. 진단3종 BLOCKED.
- 점수/게이트: ON 대표15 평균 0.5535/표시50 0.5835, OFF 0.5561/0.5846, 게이트 0.5589 미달, 표시50 하락 없음.
- 입력 증거 없음: shuffle_all ON 0.5528/OFF 0.5561로 fusion과 동일, remove_all만 하락.
- 토큰 진단: centering 후 cosine raw 0.9257/geometry 0.2681/pose 0.9548 통과, 그러나 adapter 출력 cosine raw 0.993/geometry 0.9968/pose 1.0 재붕괴, entropy 0.9963, pose gradient 0.0039, geo_proj 0, gap 0.004191.
- 왜: 관측 고정 shortcut(nofix -0.082/-0.116), raw 생성본 0.3833/0.4279로 낮음, adapter 출력에서 조건 구분 소실.
- 조치: 다음 F2 adapter부터 구멍 보간 제거(구멍 비움+생성만) ON/OFF 적용해 20:36 시작. C2 재실험은 맨 마지막 큐.
- 남은 구멍 순위: 1 adapter 입력 미반영, 2 shortcut 지배, 3 adapter 출력 토큰 붕괴, 4 attention 균일, 5 정렬 캐시 없음.

## 2027-01-01 메인 F2 adapter (구멍 보간 제거, 층 주입 ON/OFF)
- 조건: prev_hint(ego warp 이전 생성 화면 4ch)+geometry(구멍 0 비운 base RGB+hole+alpha 5ch) 전용 인코더 병렬, 108x192 융합, 층 주입 ON/OFF 각 1500스텝, contrastive hinge margin0.01 weight1.0(prev_hint만 shuffle), 관측 고정·구멍+경계만 생성, 평가 768x432(native 1920 아님). 20:36 시작, 21:00 완료.
- 점수/게이트: ON 대표15 0.6209/표시50 0.5868/edge 0.2126, OFF 0.6225/0.5864/0.2093. 게이트 대표15 0.6330·표시50 0.5883 둘 다 미달, edge 유지율 102.7%/101.1%만 통과. control 0.6230보다도 낮음. 배경 움직임 비율 0.438/0.439.
- 입력 사용 증거 없음: ON 표시50 fusion 0.5868 < remove 0.5873 < shuffle(+25프레임, far 아님) 0.5877. OFF는 fusion=remove=shuffle=0.5864로 구조상 어댑터 무효(주입 없으면 인코더 gradient 없음, 학습 gap 0.0·hinge 1.0). geometry 대조군·구멍 L1·토큰/adapter cosine·raw 평가 미측정.
- 왜: 관측 고정+x geometry shortcut 지배, 학습 힌트(base768 예측)와 평가 힌트(자기 롤아웃) 분포 차이, 108x192 융합 업샘플 주입에 xy/centering/RMS 기록 없음. ON 학습 gap 0.03068로 손실은 구분하는데 평가 입력 사용은 없음 — 대조 손실만으로 입력 사용이 보장되지 않음 재확인.
- 조치: F2 redo에 구멍 보간 제거 유지+구멍 L1/gap 판정, dense residual/공간 강제(xy+LayerNorm→centering), 토큰 진단+adapter 출력 cosine 게이트, 층 주입 ON/OFF, branch별 remove/far-shuffle/counterfactual, raw 생성본 평가 분리 적용해 시작. 상태 미해결.
- 남은 구멍 순위: 1 adapter 입력 미반영, 2 관측 고정 shortcut, 3 adapter 출력 토큰 붕괴(미측정 포함), 4 prev_hint 학습/평가 분포 차이, 5 정렬 캐시 없음.

## 2027-01-01 서브1 T 보강 (semantic_completed+불확실도) + ffmpeg 미디어 오류
- 조건: atlas1536 ±15m, render1920, 관측 고정 rainfb, ego 분리, semantic_completed+불확실도 FiLM 비-zero std0.05, 구멍·경계 손실 분리, ON/OFF, remove/far-shuffle+counterfactual, 1500스텝 crop768. 진단3종 BLOCKED.
- 점수/게이트: base 0.7285/0.6720, original 0.7285/0.6719, completed 0.7285/0.6719, completed_unc ON 0.7284/0.6715, OFF 0.7285/0.6716, remove 0.7284/0.6717, farshuffle 0.7285/0.6715, counter_remove 0.7286/0.6718. 게이트 0.7385 미달, 표시50 전 팔 하락. 공식 edge_ret summary 소실로 미회수.
- 입력 증거 없음: ON < counter_remove, ON ≤ farshuffle. holdout 구멍 L1 0.04359 > harmonic 0.04215, gap far +0.00046/remove +0.00015로 작음.
- 토큰 진단: cosine max 0.429 통과, gradient 비율 std0.05에서 0.3626 통과, overfit 88.4% 통과. 붕괴가 병목 아님.
- 왜: 관측 고정+harmonic shortcut이 점수 지배, 전파 시맨틱이 구멍 결정 정보를 못 주거나 FiLM이 화면으로 못 바꿈, 생성기 구멍 채움이 harmonic 이하.
- ffmpeg 교훈: PATH에 venv bin 없어 make_media에서 FileNotFound, summary JSON까지 소실. 조치: ffmpeg 절대경로(venv/imageio), summary를 미디어보다 먼저 쓰기, 미디어 실패 non-fatal. 미디어는 기존 프레임으로 재생성·검증 완료(h264 1024x288 yuv420p 10fps).
- 조치/다음: T2 시작 (구멍 보간 제거, 구멍+경계만 생성/손실, geometry dense residual, raw local/register, pose/time proxy, semantic 진단 팔 분리, crop1024 vs 768, far 구멍 L1 분리). 같은 FiLM 시맨틱 구조 반복 금지.
- 남은 구멍 순위: 1 shortcut 지배/구멍 생성 품질, 2 adapter 입력 미반영, 3 진단3종 정렬 캐시 없음, 4 raw 어안 특징 캐시 없음.

## 2027-01-01 서브2 X 보강 (RGB 통로 제한 축)
- 조건: geometry dense x2+FiLM(출력 정렬 27x48, 중간 층), pose global, 시간 register+flow, RGB 가중치 0/0.25/1.0 x 층 주입 ON/OFF 6팔 각 500스텝 accum2 seed1, 관측 고정·구멍+경계만, ego 따로, 이전 화면 생성기 시작점만, feather48_a30, raw 평가 분리. 진단3종 BLOCKED(READY_3DIAG_ALIGNED 없음). 768 캐시 native1920 아님. 17:02-21:04 완료.
- 점수/게이트: ON 0.6850/0.6851/0.6850, OFF 0.6812/0.6825/0.6821 (대표15), 표시50 ON 0.6892/OFF 0.6874-0.6888, 입력 0.6788/0.6891, 게이트 0.6888 전 팔 미달, edge 유지 94%+ 통과, OFF 표시50 하락. prev_none ON 0.6861-0.6862로 fusion보다 높음. O2 Q15 0.6866 미달.
- RGB 축 결론: ON 축 평평(±0.0001), 닫아도 같음. 가중치 문제가 아니라 읽히지 않는 구조. 축 추가 탐색 중단.
- 입력 증거 없음: fusion-all_remove ON 0.0000/OFF +0.0006~+0.0022, fusion-all_shuffle 전 팔 0~-0.0001. branch별도 ±0.0001. raw(ON 0.6158-0.6170)도 동일. OFF raw geometry remove만 하락, shuffle 무하락 = 토큰 존재는 쓰여도 장면 내용은 안 쓰임.
- 토큰 진단: geometry cosine 0.9411(base RGB x4 교정, 0.9716->0.9597->0.9411), raw 0.9152/register 0.8122/time 0.8221/pose 0.99986 붕괴, far gap geometry 0.1735, grad geometry 0.00112 vs raw 3.2e-6(0.25)/5.2e-5(1.0), entropy proxy 0.26-0.51, overfit8 39.6-48.8%, FiLM RMS 0.012-0.013, gate 0.503-0.514 미이동.
- 왜: feather a30+관측 고정+prev 힌트 shortcut 지배, raw 품질 낮음, FiLM/gate/RGB gradient 약함, pose 붕괴, 구멍 안 의미 정보 부재.
- 조치/다음: O2 보강 재실험 no_feather(구멍+경계 생성 100%, 관측 고정) 4팔을 2027-01-02 04:28 서브2 시작, 구멍 L1/gap 판정. feather 대조는 X rgblow_on 재사용. 남은 구멍 순위: 1 adapter 입력 미반영, 2 shortcut/feather, 3 FiLM 주입 강도, 4 pose 붕괴, 5 정렬 캐시 없음.
- 미디어: results/2027-01-01_x_reinforce/media/ contact+동영상 8개, H.264 1024x288 yuv420p 10fps faststart, SHA256 원본 일치.

## 2027-01-02 메인 F2 redo (구멍 보간 제거 + dense residual)
- 조건: prev_hint warp 4ch+geometry 구멍0 5ch 전용 인코더 병렬, dense residual e1+e2, xy+LayerNorm->centering->xy, branch dropout0.25, 층 주입 ON/OFF 각1500스텝, contrastive margin0.01 weight1.0, branch별 remove/far-shuffle/counterfactual, 구멍 L1/raw 분리, 768x432 native1920 아님. 04:36-04:57 완료.
- 점수/게이트: ON 대표15 0.6207/표시50 0.5864/edge0.2114, OFF 0.6222/0.5856/edge0.2101. 게이트 0.6330/0.5883 전 팔 미달, edge만 통과. F2 adapter보다도 소폭 하락, control0.6230 유지.
- 입력 증거: 전체 없음. ON geometry만 표시50 SSIM fusion0.5864>remove/far0.5863, 구멍L1 0.13690<0.13749/0.13716으로 미세 증거. prev_hint remove0.5881/far0.5874>fusion, all remove0.5880/far0.5874>fusion이라 prev_hint 해로움. OFF 전부 동일.
- 토큰 진단: cosine geometry0.89814/prev0.62686/fused0.77217 통과, gradient0.5241/0.96401 통과, far gap0.03717, overfit80.94% 통과. 그러나 injection RMS/hidden e1 2.22258로 과강.
- 왜: dense residual 과주입으로 ON 구멍L1이 OFF보다 나쁨(표시50 0.13690 vs 0.11791), prev_hint 학습/평가 롤아웃 분포 차이, 관측 고정 shortcut(raw SSIM ON0.48593/OFF0.49529), 배경 움직임 비율0.4377/0.4390.
- 조치/다음: F2 채택 없음, 같은 구조 반복 보류. 재개 시 injection RMS sweep/cap, prev_hint 제거 vs 자기 롤아웃 학습 분리, geometry-only 먼저, 구멍 손실/게이트 우선. 메인 다음 큐 C three-axis에 구멍 보간 제거·구멍L1/gap·진단·ON/OFF 적용.
- 남은 구멍 순위: 1 adapter 입력 미반영/prev_hint 해로움, 2 주입 강도 과다, 3 관측 고정 shortcut, 4 시간 움직임 약함, 5 정렬 캐시 없음.
- 미디어: results/2027-01-02_f2_redo/media/ ON/OFF 사진·동영상, H.264 1024x288 yuv420p 10fps 50프레임.

## 2027-01-02 서브2 O2 보강 재실험 + 시맨틱 (no_feather)
- 조건: geometry dense x2+FiLM, RGB 축 0/0.25/1.0, 층 ON/OFF(rgblow), 각 500스텝 accum2 seed1, no_feather(관측 고정, 구멍+경계 생성 100%, feather/harmonic 없음, ego 따로, prev 생성기 시작점만), semantic_completed+불확실도 진단 전용 branch. 인스턴스/actor box BLOCKED. 768 캐시 native1920 아님. 06:02 완료 4팔 exit0.
- 점수/게이트: 대표15 fusion rgbexist ON sem 0.6224(최고)/rgblow ON 0.6223/rgb0 ON 0.6221/OFF 0.6051, 입력 0.6788, prev_none 약 0.6587, 게이트 0.6888 전 팔 대폭 미달, edge 80% 미달(OFF만 통과), hole_mae 약 24.3(OFF 26.0).
- feather 제거 붕괴: feather 있던 X rgblow ON 0.6851(같은 seed/스텝) 대비 -0.0628. feather shortcut이 점수 대부분이었음 직접 증거. 이후 feather 점수는 shortcut 포함으로 표기, 판정은 no_feather hole L1/gap 기본.
- 입력 증거 없음: all/semantic remove·far-shuffle gap 전부 ±0.0003 이내, RGB 축 평평 재확인, fusion < prev_none(-0.036)으로 prev 힌트도 해로움. geometry cosine 0.9414 통과와 무관하게 입력이 화면으로 안 닿음.
- 왜: 경계 섞기가 구멍 경계 오류를 가렸고 생성 자체 품질이 낮음. 시맨틱 토큰이 있어도 전달 통로가 약해 읽히지 않음. 같은 adapter 구조 반복 금지.
- 필요한 것: 기하에 고정된 표현(AB 깊이 앵커링 Gaussian: 중심 고정·잔차만)처럼 shortcut 없이 구멍을 채우는 구조, 또는 입력 강제 통로 재설계. 시맨틱은 구멍 안 정보가 닿는 통로+정렬 캐시 있을 때만 재시험.
- 조치/다음: O2 채택 없음. 서브2 다음 큐 AB안 시작, 출력은 HDD(여유 13G/100%)가 아닌 홈 nvme 사용.
- 남은 구멍 순위: 1 adapter 입력 미반영, 2 feather/관측 shortcut(제거 시 붕괴 확인), 3 생성 자체 품질, 4 prev 힌트 해로움, 5 정렬 캐시 없음.
- 미디어: results/2027-01-02_o2_semantic_rerun/ contact+GT|결과 동영상(H.264 1024x288 yuv420p 10fps 50프레임), SHA256 원본 일치.

## 2027-01-02 서브2 AB안 probe (깊이 앵커링 Gaussian, reduced 자체 구현)
- 조건: 앵커 96x54 중심 고정·잔차만(색/스케일/불투명도/정적·동적/lifespan), 고정 커널 3종 splat, no_feather/no_harmonic, 관측 고정·구멍+경계만, 층 ON/OFF 각 1200스텝 seed1, branch remove/far-shuffle, 시맨틱 진단 전용, pcache 768 native1920 아님, 출력 홈 nvme. gsplat/3DGUT Apache-2.0 확인, 외부 코드/가중치 미사용, INRIA 금지 준수.
- 점수/게이트: 대표15 ON 0.6259/hole_mae 25.58, OFF 0.6265/25.93, 게이트 0.6888 미달. 자체 SSIM·ego 미합성이라 기존 입력 0.6788과 직접 비교 불가(자체 입력 0.6973).
- 입력 증거 있음(중요): fusion>all_remove(0.385/0.382)이고 >all_shuffle(0.621/0.612), geometry/raw/semantic remove 모두 하락. shortcut 없는 구조에서는 branch가 실제로 읽힌다는 대조 증거.
- 왜 미달: 앵커 해상도 낮음(96x54→768 업샘플 뭉개짐), 스텝 짧음, 초기 geometry cosine 0.99998 붕괴, grad_norm 기록 버그(retain_grad 없음).
- 필요한 것: 앵커 해상도↑/다중 스케일, geometry cosine 교정(base RGB 가중·centering), grad 기록 수정, 스텝·손실 조정, ego 합성+공식 SSIM으로 재평가.
- 미디어: 서브2 ~/suhlee/ab-gaussian-20270102/out_on|off/media/ (contact+GT|결과 동영상), 로컬 회수는 보강 팔 후.

## 2027-01-02 서브2 AA안 (어안 BEV query deformable atlas) + 비 날씨 관찰
- 조건: BEV 셀 query가 camera ray로 직접 샘플링, pose/ray 교란 대조, 층 주입 ON/OFF 각 500스텝. 16:54 시작, ON 17:24 종료, OFF 17:34 종료.
- 점수/게이트: ON 대표15 약 0.6228, OFF 약 0.6062, 게이트 0.6888 미달. ON all_shuffle 동점, OFF shuffle보다 0.0001 낮아 입력 사용 증거 없음. 표시50 입력보다 낮음.
- 진단: bev cosine 0.866, geometry 0.941, adapter-output cosine 0.921, overfit8 감소 54.7%. yaw +15° 교란 시 bev cosine 0.676으로 ray 주소가 샘플링 위치를 실제로 바꿈 확인.
- 왜: 위치 주소는 박혔으나 가져온 내용이 생성 결과에 강하게 반영되지 않음. 평균적 화면으로 메우는 상태.
- Lee 관찰 (2027-01-02 17:41 KST): 비 올 때 화면이 의외로 좋아 보임. 날씨별 강점 가능성 기록.
- 왜 비에서 좋아 보일 수 있나 (가설, 미검증): 1) 비 장면은 젖은 노면 반사·흐릿한 경계가 많아 평균적/부드러운 생성이 GT와 덜 어긋나 보임. 2) 비·안개에서는 원경 대비가 낮아 구멍 경계 오류가 덜 드러남. 3) BEV query 샘플링이 젖은 노면의 넓은 균일 영역에서는 위치 오차에 덜 민감함. 4) 맑은 날의 선명한 그림자·차선·건물 경계는 생성 오류가 더 잘 보임.
- 조치/필요: 날씨별 점수 분리 평가 필요. 대표15/표시50을 맑음·흐림·비·밤으로 나눠 SSIM·hole L1·edge를 따로 보고, AA 비 강점이 실제 수치인지 착시인지 확인. 이후 모든 실험 결과에 날씨별 분리 표 기본 포함 검토.
- 남은 구멍 순위: 1 adapter 입력 내용 미반영(주소만 반영), 2 날씨별 평가 분리 없음, 3 shortcut/평균 생성, 4 정렬 캐시(서브1 부분집합만).
- 미디어: results/2027-01-02_aa/media/ contact_aa_on.jpg, gt_vs_aa_on.mp4 (H.264 1024x288 yuv420p 10fps 50프레임).

## 공간 채널 원칙 (2027-01-02 20:14 KST Lee 지시, 모든 실험 적용)

- 어댑터를 거쳐도 되나, 어댑터가 위치를 뭉개면 안 된다. 조건 입력은 생성기 층에 위치 지도 형태(공간 채널)로 직접 주입한다. 한 줄 요약/전역 토큰만으로 넣지 않는다.
- 진단3종(시맨틱=위치 지도, 인스턴스=객체 구분, actor box=객체 위치 상자)은 각각 전용 인코더를 거쳐 공간 채널로 주입한다. 채널 concat은 대조군으로만.
- FLUX/SDXL/MeanFlow 등 생성기는 지름길이 있으면 조건을 무시하므로, 관측 고정·구멍+경계만 생성·자차 분리·보간/feather 제거와 함께 적용한다.
- 입력 사용 증거는 fusion > remove AND fusion > far-shuffle 일 때만 인정한다. 진단3종은 각각 remove/far-shuffle/perturbation + 3종 동시 대조군 필수.
- 실행 전 진단 게이트: 토큰 cosine ≤0.95(≥0.99 본학습 금지), centering 순서 LayerNorm→centering→xy, branch gradient 비율 0.2–5.0, attention entropy ≤0.95, 8장면 overfit ≥30%, far gap ≥0.005, 주입 RMS/숨은 RMS 기록.

## 진단3종 실차 가정 (2027-01-02 20:36 KST Lee 지시)
- 진단3종(시맨틱·인스턴스·actor box)은 실차에서 얻을 수 있다고 가정해도 된다.
- 단, 가정이라는 표시는 유지한다. 진단 팔에서 좋아지면 실차 가정 하에 본선 후보로 올려볼 수 있으나, 가정 기반 결과임을 명시한다.
- 공간 채널 강제, 전용 인코더, remove/far-shuffle/perturbation 대조군 원칙은 그대로 적용한다.

## 모든 실험 진단3종 실차 가정 실험 추가 (2027-01-02 20:37 KST Lee 지시)
- 모든 실험에 본선(어안 RGB+깊이) 팔과 별도로, 진단3종(시맨틱·인스턴스·actor box)을 실차에서 얻을 수 있다고 가정하는 실험 팔을 추가한다. 가정 기반 결과임을 항상 명시한다.
- 진단3종은 각각 전용 인코더를 거쳐 공간 채널(위치 지도 형태)로 생성기 층에 직접 주입한다. 채널 concat은 대조군으로만 쓴다.
- 각 진단 입력마다 remove/far-shuffle/perturbation 대조군과 3종 동시 대조군을 둔다. 입력 증거는 fusion > remove AND fusion > far-shuffle일 때만 인정한다.
- 층 주입 ON/OFF, 관측 고정·구멍+경계만 생성·자차 분리·보간/feather 제거, 진단 게이트를 함께 적용한다.
- 정렬 캐시가 없으면 BLOCKED, 부분 대체 금지. 서브1 정렬 부분집합만 쓰고 서버 간 캐시를 섞지 않는다.
- 진단3종 가정 팔에서 좋아지면 실차 가정 하에 본선 후보로 올려볼 수 있으나 가정 표시를 유지한다. 실행 중 실험은 중단하지 않고 다음 팔/항목부터 적용한다.

## 핀홀 실험 이름 규칙 + Azzp 큐 (2027-01-02 20:54 KST Lee 지시)
- 핀홀 카메라로 하는 실험은 실험 이름 마지막에 p를 붙인다. 예: Azz안의 핀홀 재실험은 Azzp안.
- 큐·순위표·보고·결과 폴더 이름에도 p를 유지해 어안 본선 실험과 구분한다. 핀홀 결과와 어안 결과를 섞어 판정하지 않고, 센서 조건(핀홀/어안, 카메라 수·위치·시야각·해상도, 깊이 센서 유무)을 항상 명시한다.
- 기존 어안 실험 이름은 소급 변경하지 않는다. 같은 구조라도 센서가 다르면 별도 실험으로 취급한다.
- Azzp안 서브2 큐 등록: W 재실험 본선 뒤, AC 공간채널·타일경계 실험 앞(AC 맨 마지막 유지). Azz 구조 동일 유지·입력만 핀홀 RGB+깊이로 바꿔 원거리 뭉개짐이 병목인지 분리 검증. 핀홀 Tesla식 세팅/캐시 준비 전 BLOCKED, 어안 캐시 대체 금지. 공간 채널·층 ON/OFF·remove/far-shuffle·진단 게이트·진단3종 실차 가정 팔 적용, 원거리 sharpness·날씨별 분리 보고.
- 기록 위치: 메인·서브1·서브2 큐 파일과 이 장부.

## 2027-01-02 메인 F2 주입 후속 (geometry 주입 상한 sweep)
- 조건: 기하 전용 주입 상한(cap) 0.10/0.25/0.50, 층 주입 ON/OFF, 이전 화면 힌트는 분리 팔(생성기 시작에만, 어댑터 미통과), 관측 고정·구멍+경계만 생성·자차 분리. 앞선 F2 redo의 injection RMS/hidden e1 2.22258 과강 문제에 대한 후속.
- 점수/게이트: cap 0.25 ON 대표15 0.6219 최고, 게이트 0.6330 미달. 표시50/edge는 로컬 report에서 확인 못해 미기재.
- 입력 증거 있음(geometry): 기하 입력 증거 있음으로 기록됨. 단 remove/far-shuffle 개별 수치는 로컬 report에 없어 gap 크기는 미기재.
- 왜 미달: 상한을 낮춰 과주입은 완화됐고 geometry가 읽히기 시작했으나, 점수는 여전히 게이트 아래이고 기존 F2 대표 0.6230에도 못 미침. 주입 강도 조정만으로는 구멍 생성 품질 자체가 오르지 않음.
- 필요한 것: cap 축 추가 미세 탐색보다 공간 채널 강제·구멍 L1/gap 판정·prev_hint 분리(자기 롤아웃 학습 vs 제거)를 먼저 분리. geometry 증거가 있는 cap 구간은 유지 후보로 기록.
- 조치/다음: 같은 구조 반복 보류 원칙 유지, 재개 시 cap 0.25 부근을 출발점으로 하고 branch별 remove/far-shuffle 수치를 반드시 report에 남길 것.
- 남은 구멍 순위: 1 구멍 생성 품질, 2 prev_hint 학습/평가 분포 차이, 3 관측 고정 shortcut, 4 정렬 캐시 없음.
- 근거: results/2027-01-02_f2_t2_design_latest/report.md, results/2027-01-02_f2_redo/report.md.

## 2027-01-02 메인 C 3축 (three-axis)
- 조건: 축1 raw/geometry 전용 인코더 병렬 융합+branch dropout 0.25, 축2 contrastive margin 0.01 weight 1.0 far-shuffle hard negative+hard-scene oversampling, 축3 extra_scale 0.5/1.0/1.5 주입 강도 sweep, 층 주입 ON/OFF, SDXL 전체 화면 생성 768, 각 팔 2,424스텝, seed0/1, 구멍 보간 제거(w<0.05 zeroing). 한계: 화면 구멍 mask 없어 구멍 L1 대신 조건 격자 proxy gap, 관측 고정·ego 분리 없음, 시맨틱 없음.
- 점수/게이트: ON/OFF 대표15 수치는 로컬 report에서 확인 못해 미기재(확인 필요). 진단: cosine post-centering 통과, entropy 0.952, overfit 6.36%로 기준 미달.
- 입력 증거: ON 학습 gap_last100 ≈ 0으로 입력 사용 증거 약함(일일 단계 report). remove/far-shuffle 최종 수치는 로컬 report 부재로 미기재.
- 왜: 전체 화면 생성이라 관측 고정·ego 분리 shortcut 통제가 없고, overfit 진단부터 미달인 상태에서는 contrastive/dropout/강도 sweep 세 축을 동시에 바꿔도 어느 축이 병목인지 분리되지 않음. proxy gap으로는 구멍 안 입력 사용을 판정할 수 없음.
- 필요한 것: 관측 고정·구멍+경계만 생성·ego 분리 구조로 옮긴 뒤 축을 하나씩 분리, 실제 구멍 mask 기반 hole L1/gap, 진단 게이트(overfit 포함) 통과 후 본학습.
- 조치/다음: C 전체 화면 3축 반복 금지. 재개 시 공간 채널 강제+진단3종 실차 가정 팔(정렬 캐시 없으면 BLOCKED) 적용.
- 남은 구멍 순위: 1 adapter 입력 미반영, 2 전체 화면 생성의 shortcut/판정 불가, 3 overfit 진단 미달, 4 정렬 캐시 없음.
- 근거: results/2027-01-02_c_three_axis_diagram/report.md, results/2027-01-02_daily_step/report.md.

## 2027-01-02 메인 E 3축 (three-axis)
- 조건: hole harmonic 제거, w<0.05 조건 zeroing, whole-screen generation, ego separate 불가, train pairs 303, steps 2424, unet samples/step 2, encoder 40.9M.
- 점수/게이트: ON 대표15 seed0 0.4871/seed1 0.4875, 표시50 0.4171, edge F1 0.32/0.30. OFF 0.4823/0.4842, 표시50 0.4125. 기존 E 대표 0.5662에 대폭 미달, 채택 불가.
- 입력 증거 작은 신호: ON이 OFF보다 높고 remove 0.4804/far-shuffle 0.4858, fusion0.5 0.4836/fusion1.5 0.4872. 단 far-shuffle이 fusion에 근접해 강한 증거 아님. 진단 cosine base 0.364/extra 0.519 통과. 학습 correct MSE first100 0.1046→last100 0.1080 개선 없음, shuffled 0.1283 gap 0.0203, hinge active 25%(OFF gap 0, hinge 100%).
- 왜: 사진 관찰상 GT의 교차로/곡선/주차차량/횡단보도/젖은 반사를 직선 도로 평균 장면으로 대체 — 장면 구조를 읽지 못하고 평균 도로 prior 출력. 조건 변경(harmonic 제거·zeroing·whole-screen·ego 분리 불가)이 대표 점수 하락과 겹쳐 있고, 데이터/학습 부족 가능성도 기록됨. oversampling/contrastive가 구조 학습으로 이어지지 않음.
- 필요한 것: E whole-screen 반복보다 관측 고정+구멍만 생성 구조, 진단3종(실차 가정 팔, 정렬 캐시 없으면 BLOCKED), geometry forcing(공간 채널).
- 조치/다음: 채택 없음. cosine 통과만으로 입력 채널이 열렸다고 판정하지 말 것 — E가 그 반례.
- 남은 구멍 순위: 1 평균 prior 출력/장면 구조 미반영, 2 whole-screen 판정·shortcut, 3 데이터/학습 부족, 4 정렬 캐시 없음.
- 근거: results/2027-01-02_e_three_axis/report.md.

## 2027-01-02 서브1 AF안
- 조건: 로컬 results/2027-01-02_af/에는 미디어(contact_af_all_arms.jpg, contact_af_main_on.jpg, gt_vs_af_main_on.mp4)만 있고 report.md가 없어 세부 조건 미기재.
- 점수/게이트: 대표15 0.7213, 순위표 3위. 게이트·표시50·edge는 로컬 report에서 확인 못해 미기재.
- 입력 증거: remove/far-shuffle 수치가 로컬 report에 없어 증거 유무 판정을 이 장부에 확정 기재하지 않음(확인 필요).
- 왜/필요: 점수는 T 0.7285/T2 0.7220 다음 수준이나, 입력 사용 증거 수치가 없으면 shortcut 포함 점수인지 분리할 수 없음. AF 단독 반복보다 Azz/Zzz 결합 형태에서만 다루는 기존 방침과 함께, 다음 기록 시 branch별 remove/far-shuffle·구멍 L1·진단 수치를 report.md로 반드시 남길 것.
- 조치/다음: report 부재 자체를 기록 결함으로 남김. 미디어만으로 판정하지 말 것.
- 남은 구멍 순위: 1 입력 증거 수치 부재(기록), 2 shortcut 분리 불가, 3 정렬 캐시(서브1 부분집합만).
- 근거: results/2027-01-02_ranking_latest/report.md, results/2027-01-02_af/media/.

## 2027-01-02 서브2 X 최신 6팔 (X 보강 후속, feather 있던 앞선 X 보강과 별도)
- 조건: 기하 우선, RGB 가중치 0/0.25/1.0 축, 관측 고정·미관측 구멍+경계만 생성, 층 주입 ON/OFF. 앞선 2027-01-01 X 보강(feather48_a30, ON 0.6851) 항목과 구분되는 최신 6팔 결과.
- 점수/게이트: 최신 6팔 최고 대표15 0.6230, 게이트 0.6888 미달.
- 입력 증거 없음: RGB 축 평탄, 이전 화면 힌트 해로움으로 기록됨. branch별 remove/far-shuffle 개별 수치는 로컬 report에 없어 미기재.
- 왜: feather 제거 후 점수가 크게 낮아진 앞선 O2 보강 재실험(-0.0628)과 같은 방향 — 경계 섞기 shortcut이 빠지면 생성 자체 품질이 드러나고, RGB 가중치를 바꿔도 평탄하다는 것은 가중치가 아니라 읽히지 않는 구조 문제라는 앞선 결론 재확인.
- 필요한 것: RGB 축 추가 탐색 중단 유지. 공간 채널 강제 통로, prev 힌트 제거/분리, 구멍 L1/gap 판정.
- 조치/다음: X 단독 반복보다 진단3종 실차 가정 팔(서브2 정렬 캐시 없으면 BLOCKED) 확인 1회로 제한하는 기존 방침 유지.
- 남은 구멍 순위: 1 adapter 입력 미반영, 2 feather/관측 shortcut 제거 시 생성 품질, 3 prev 힌트 해로움, 4 정렬 캐시 없음.
- 근거: results/2027-01-02_x_design_latest/report.md, results/2027-01-02_o2_semantic_rerun/report.md.

## 2027-01-02 서브2 AD안
- 조건: 로컬 results/2027-01-02_ad/에는 미디어(contact_ad_on.jpg, gt_vs_ad_on.mp4)만 있고 report.md가 없어 세부 조건 미기재. 시작 기록상 2027-01-02 17:39 시작, ON 17:52/OFF 18:04 종료, RUNNER_DONE.
- 점수/게이트: 대표15 0.6539(순위표 15위), 표시50 0.6145. 게이트·edge는 로컬 report에서 확인 못해 미기재.
- 입력 증거: 메모리 신호·생성 해악으로 기록됨. 즉 메모리 쪽 입력은 읽히는 신호가 있으나 생성 쪽이 점수를 깎는 방향. remove/far-shuffle 개별 수치는 로컬 report 부재로 미기재.
- 왜/필요: 읽히는 입력과 해로운 생성이 한 구조에 섞여 있으면 전체 점수만으로 판정 불가. 메모리 신호를 살리려면 생성 통로를 분리해 메모리-only/생성-only/결합 팔로 나눠 판정해야 함.
- 조치/다음: 재실험 시 팔 분리+branch별 대조 수치를 report.md로 남길 것. 미디어만으로 판정하지 말 것.
- 남은 구멍 순위: 1 생성 통로 해악, 2 입력 증거 수치 부재(기록), 3 정렬 캐시 없음.
- 근거: results/2027-01-02_ranking_latest/report.md, results/2027-01-02_ac_redesign/start_report.md, results/2027-01-02_ad/media/.

## 2027-01-02 서브2 AC 재설계
- 조건: 유효배치16(micro8×accum2), lr probe 후 2e-3, stage0 8장면 overfit 300스텝 drop 90.2%(70% 게이트 통과), stage1 flow-matching 6000 → stage2 MeanFlow 6000, exact JVP, pseudo-Huber, warmup/cosine, EMA 0.998, clip 1.0, InfoNCE 분리 projection head, 384 전용(512/768 확장은 hole_l1<0.05 및 대표15>0.55 이후에만). 시작 전 수정 3건: geometry far-shuffle 시 정답 base/hole 누수(cosine 0.99998→src 장면 교체로 0.664), depth_small 이중 정규화로 신호 소멸 수정, InfoNCE mean-pooling ln32 고정→RMS pooling.
- 점수/게이트: 대표15 0.5615(순위표 27위), 표시50 0.6138. 앞선 AC 붕괴 0.2696에서 회복했으나 게이트 0.6888 미달. 타일 경계 관련 수치는 로컬 report에서 확인 못해 미기재(확인 필요).
- 입력 증거 없음: 붕괴 회복·입력 증거 없음으로 기록됨. 진단 게이트는 max cosine 0.924≤0.95, entropy 0.948≤0.95 통과 상태로 시작.
- 왜: 학습 재설계(lr/overfit 게이트/exact JVP/누수·정규화·pooling 버그 수정)로 붕괴는 회복됐으나, 진단 통과와 점수 회복이 입력 사용 증거로 이어지지 않음. 384 전용이라 해상도 축 판정도 아직 불가.
- 필요한 것: 공간 채널 강제, 타일 경계 문제의 실측 수치 기록, 해상도 사다리(384→512→768→1024)는 hole L1/점수 근거 있을 때만, branch별 remove/far-shuffle 수치 report 기록.
- 조치/다음: AC는 큐 맨 마지막 유지 방침과 함께, 같은 MeanFlow 구조 반복 시 입력 통로 재설계 없이는 무의미하다는 앞선 AC 판정 유지.
- 남은 구멍 순위: 1 adapter 입력 미반영, 2 해상도 384 한계, 3 타일 경계(미확인), 4 정렬 캐시 없음.
- 근거: results/2027-01-02_ranking_latest/report.md, results/2027-01-02_ac_redesign/start_report.md, results/2027-01-02_ac_meanflow/report.md.

## 2027-01-02 서브2 Azz안
- 조건: 로컬 results/2027-01-02_azz/에는 미디어(contact_azz_cap05_on.jpg, gt_vs_azz_cap05_on.mp4)만 있고 report.md가 없어 세부 조건 미기재. 핀홀 재실험 Azzp와 구분되는 어안 본선 결과.
- 점수/게이트: 대표15 0.6457(순위표 16위), 표시50 0.6113. 게이트·edge는 로컬 report에서 확인 못해 미기재.
- 입력 증거: 이전 Gaussian 증거 없음으로 기록됨. branch별 remove/far-shuffle 개별 수치는 로컬 report 부재로 미기재.
- 왜/필요: 이전 Gaussian 상태 입력이 AE 원본·재실험에서도 일관되게 약하거나 해로웠던 것과 같은 방향. 이전 상태 입력은 geometry cosine 붕괴를 먼저 고치지 않으면 반복해도 같은 결과 예상(AE 재실험 의견과 동일).
- 조치/다음: Azzp(핀홀)는 BLOCKED·어안 캐시 대체 금지 규칙 유지. 다음 기록 시 branch별 대조 수치를 report.md로 남길 것.
- 남은 구멍 순위: 1 이전 Gaussian 입력 미반영, 2 입력 증거 수치 부재(기록), 3 정렬 캐시 없음, 4 핀홀 캐시 부재(Azzp BLOCKED).
- 근거: results/2027-01-02_ranking_latest/report.md, results/2027-01-02_azz/media/, results/2027-01-02_ae_rerun/report.md.

## 2027-01-02 서브2 AE 재실험
- 조건: lifespan cap0.85 decay 강제, anchor 96x54, 공간 채널, 관측 고정·구멍+경계만 생성, feather/harmonic 제거, 층 주입 ON/OFF 각 1200스텝, pcache 768x432(native1920 아님), 시맨틱 진단 branch만·instance/actor BLOCKED(서브2 정렬 캐시 없음). 20:42-20:43 KST ON/OFF exit 0.
- 점수/게이트: ON 대표15 0.6140/표시50 0.6169/hole MAE 27.89, OFF 0.6196/0.6171/27.19. 게이트 0.6888 전 팔 미달, 입력 0.6973보다 낮고 기존 AE 대표 0.6216보다도 낮음.
- 입력 증거: OFF는 fusion>all_remove(0.4264) AND >all_shuffle(0.6141)로 전체 입력 신호 있음. ON은 all_shuffle 0.6169에 져 증거 없음. prev Gaussian 개별: ON remove_prev 0.6181>fusion(해악), OFF remove_prev 0.6174<fusion·shuffle_prev ON 0.6127/OFF 0.6151<fusion(OFF에서만 약한 신호).
- 토큰 진단: geometry cosine 0.99998 붕괴(기준 ≤0.95 미달), entropy 대부분 >0.95 미달, overfit 감소 ON 84.6%/OFF 83.7% 통과. 원본 AE에서는 lifespan 포화(lifespan_mean≈0.988, occupancy≈0.996, dynamic≈0.012로 감쇠 사실상 없음)가 기록됐고, 재실험은 cap0.85 decay 강제로 이를 막으려 했으나 점수·증거는 개선되지 않음(재실험 occupancy 실측치는 report에 없어 미기재).
- 왜 미달: lifespan 강제와 anchor 축소로도 구멍 채움이 평균에 가깝고, geometry 토큰 붕괴가 남아 조건을 장면 구조로 강제하지 못함. 층 주입 ON이 OFF보다 낮아 주입이 오히려 해악.
- 필요한 것: geometry cosine 붕괴 수정이 선행 조건. 앵커 해상도↑, lifespan 감쇠 실측 기록, 진단3종은 정렬 캐시 없으면 BLOCKED 유지.
- 조치/다음: AE 단독 재실험 채택 없음. Azz 결합에서도 prev Gaussian 증거 없었으므로, 붕괴 수정 없이 같은 구조 반복 금지.
- 남은 구멍 순위: 1 geometry 토큰 붕괴(0.99998), 2 이전 Gaussian 입력 약함/해악, 3 앵커 96x54 저해상도, 4 정렬 캐시 없음.
- 근거: results/2027-01-02_ae_rerun/report.md, results/2027-01-02_ae_gaussian_streaming/report.md.

## 2027-01-02 CodeDrive 부품 등록·Zzz2 반영 (Lee 지시 23:07 KST)
- 분류: 부품(새 대안 아님). CodeDrive arXiv:2612.48247v1 (2026-12-30): 실행 가능한 장면 코드(객체 위치·형태·움직임)+생성 렌더러 분리, 코드 편집으로 배치·경로·시점 반사실 상태, nuScenes FVD-16(우리 구멍 SSIM과 다른 지표).
- 부품 교체표에 행+기록 추가. 코드/가중치 공개 예정 미검증, 라이선스 미검증이라 외부 코드 사용 금지·개념만 차용, 어안190·깊이 입력 자리 미확인.
- 서브1 큐 Zzz 항목 수정: 기존 Zzz(장면 그래프 노드+점유 격자, 구멍+경계만, 진단3종 정렬 부분집합 30 runs·2,400프레임, 게이트 0.7385)와 Zzz2(CodeDrive 반영: 편집 가능한 장면 코드 상태 명시, 공간 채널 위치 지도 직접 주입·전역 토큰 금지·concat 대조군만, 코드 편집 perturbation 대조군 필수)를 동일 조건 나란히 비교, 같은 표로 보고.
- 증거 기준 강화: fusion>remove AND >far-shuffle AND perturbation 반응(코드에서 객체 위치·경로·시점 변경 시 출력이 따라 바뀜). 안 바뀌면 입력 증거 없음.
- 큐 순서 유지: F2+진단3종 → T 보강 재실험 → Zzz/Zzz2 → Y 진단 팔 이후 기존 순서. 실행 중 실험 중단 금지, 큐 히스토리 [x] 규칙 유지.
- 남은 구멍 순위: 1 adapter 입력 미반영(perturbation 반응으로 더 강하게 검증), 2 정렬 캐시, 3 외부 부품 라이선스 미검증.

## 공통 규칙 — 조건이 장면 구조를 실어 나르게 하는 네 가지 강제 방법 (Lee 지시 2027-01-02 23:22 KST, 모든 실험 적용)
- 배경: T2 재설계에 반영한 네 가지 강제 방법을 Lee 지시로 모든 실험 공통 규칙으로 승격한다. 실행 중인 실험은 중단하지 않고 다음 팔/항목부터 적용한다. 큐 순서는 바꾸지 않는다.
1. 공간 채널: 조건을 전역 요약 토큰/한 줄 요약으로 주지 말고, 위치 지도로 화면 좌표에 정렬해 생성기 층에 직접 주입한다. 시맨틱=위치 지도, 인스턴스=객체 구분 지도, actor box=객체 위치 상자 지도, 기하=출력 정렬 투영 지도. 어댑터를 거쳐도 위치를 뭉개면 안 된다. 채널 concat은 대조군으로만 쓴다. injection cap sweep과 층 주입 ON/OFF 팔을 둔다.
2. 지름길 제거: 관측 고정 복사, 구멍+경계만 생성, 자차 분리, harmonic 보간·feather·base fallback 점수 지탱 금지. fallback 합성 점수(예: rainfb)와 strict(fallback 없음) 점수를 둘 다 보고하되, 판정은 strict·구멍 지표 중심으로 한다.
3. 편집 검증 perturbation: 조건에서 객체 위치·배치·경로·시점을 바꾸면 출력도 따라 바뀌는지 측정한다. 안 바뀌면 입력 증거 없음으로 판정한다. 진단3종 각각 remove/far-shuffle/perturbation 대조군과 3종 동시 대조군을 둔다.
4. 학습 압력: far-shuffle 대조를 학습에 반영하고, 본학습 전 진단 게이트를 통과해야 한다 — cosine≤0.95, centering 순서 LayerNorm→centering→xy(content 토큰만, 임베딩 전후 cosine 기록), branch gradient 비율 0.2–5.0, attention entropy≤0.95, 8장면 overfit≥30%, far-shuffle gap≥0.005 L1, injection RMS를 hidden RMS 비율로 층별·branch별 기록. cosine≥0.99이면 본학습 금지.
- 진단3종 규칙과 함께 적용: 시맨틱·인스턴스·actor box 실차 가정 팔을 모든 실험에 추가하고 가정 표시를 유지한다. 각각 전용 인코더 공간 채널로 주입한다. 정렬 캐시가 없으면 BLOCKED로 기록하고, 시맨틱만으로 대체하거나 서버 간 캐시를 섞지 않는다.
- 증거 기준 강화: 입력 사용 증거는 fusion>remove AND fusion>far-shuffle AND perturbation 반응이 모두 성립할 때만 인정한다.

## 공통 규칙 — 생성 학습 전체 crop (Lee 지시 2027-01-02 23:24 KST, 모든 실험 적용)
- 배경: T2 재실험 아틀라스 1536×1536 ±15m, 생성 학습 crop1024 무작위 위치 20m 구간, crop768 비교 팔, 렌더 1920×1080, native 1920 생성 아님. 앞쪽 15m 밖은 셀 자체가 없고, 무작위 crop이라 앞쪽 먼 영역이 매 스텝 학습에 포함되지 않았다. Lee 지적: "생성학습을 왜 1024만 잘라서 했어 전체 다 해야지". 실행 중인 실험은 중단하지 않고 다음 팔/항목부터 적용한다. 큐 순서는 바꾸지 않는다.
1. 생성 학습은 아틀라스/작업 범위 전체를 한 번에 학습하는 것을 기본으로 한다. 무작위 crop으로 먼 영역·앞쪽 영역을 학습에서 빼는 방식은 금지한다.
2. crop 축 실험을 할 때는 전체 crop 팔을 반드시 기준 팔로 포함하고, crop 팔은 비교용으로만 둔다.
3. 메모리/시간 한계로 전체가 불가능하면 한계를 실측 기록하고 라벨링하며, 조용히 해상도/범위를 낮추지 않는다. 메인 8GB에서 불가능하면 서브 배정 규칙을 적용한다.
4. 범위 자체가 부족한 경우(예: ±15m 밖 셀 없음)는 범위 확장 축(±20m 등)을 별도로 기록하고, 범위 밖은 측정 없음으로 명시한다.
5. 원거리/앞쪽 영역 지표(반경 구간별 구멍 L1, 앞쪽 각도 구간)를 분리 보고한다.
- 서브1 T2 재설계 항목에 전체 1536 crop 기준 팔 vs crop1024 비교 팔, 앞쪽 먼 영역 지표, ±20m 범위 확장 검토를 명시한다.

## 2027-01-02 T2 재설계 아틀라스 범위 확장 축 (Lee 지시 23:25 KST)
- 배경: T2 재실험 아틀라스 1536×1536 ±15m 셀 1.95cm, 생성 crop1024 무작위, 앞쪽 15m 밖 셀 없음·측정 없음. Lee 지시: "아틀라스 범위를 15가 아니라 더 크게 잡아봐". 이전 range 실험: ±20m/2048 대표15 0.7302, base1536 0.7307 대비 -0.0005 (큐 기록, 조건 달라 직접 판정 근거 아님).
- 서브1 큐 T2 재설계 항목 내부 축으로 추가(큐 순서 변경 없음, T2 재설계는 서브1 맨 마지막 유지, 백업 .bak-20270102-2325-range-axis). 실행 중 실험 중단 금지.
- 범위 축: ±15m/1536 기준, ±20m/2048(셀 1.95cm 유지), ±25m/2560(셀 유지, 메모리·시간 실측, 불가능하면 한계 라벨·조용한 축소 금지). 같은 해상도로 범위만 넓혀 셀 굵어지는 방식은 별도 대조로 명시, 셀 유지 팔과 혼합 판정 금지.
- 각 범위 팔 전체 crop 학습(무작위 crop 금지), 공간 채널·지름길 제거·perturbation·학습 압력 네 가지, 진단3종 실차 가정 팔 전용 인코더, 층 ON/OFF, remove/far-shuffle 동일 적용.
- 지표: 대표15 rainfb·strict, 표시50, 게이트 0.7385, 구멍 L1/gap, 반경 구간별(0-5/5-10/10-15/15-20/20-25m) 구멍 L1, 앞쪽 각도 구간, 원거리 sharpness, 날씨별. 범위 밖은 측정 없음 명시.
- 판정 질문: 범위 확장이 가까운 곳을 해치는지, 앞쪽 먼 곳이 실제로 나아지는지를 같은 표로 보고.
- 남은 구멍 순위: 1 앞쪽 먼 영역 정보 부족(범위·어안·생성 중 무엇이 병목인지 미분리), 2 adapter 입력 미반영, 3 정렬 캐시.

## Y 진단 팔 어안 투영 지도 팔 추가 (Lee 지시 2027-01-02 23:28 KST)
- 배경: Y 본선 서브2 최고 additive cap0.05 ON 0.6628 게이트 0.6888 미달, 입력 증거 없음(all_shuffle 동률). raw dense 지도가 구멍 zeroing 지도라 구멍 안 어안 정보가 없던 것이 한계 — 공간 채널이어도 실어 나를 구조가 없으면 조건은 읽히지 않는다.
- 조치: 서브1 큐 Y 진단 팔(Zzz/Zzz2 뒤, 순서 유지)에 어안 투영 지도 팔 추가. 어안 RGB 4대 원본을 깊이/기하로 구멍 위치·출력 좌표에 투영한 위치 지도(유효 마스크·거리·카메라 출처 채널)를 전용 인코더 공간 채널로 주입, 구멍 zeroing 지도 팔과 나란히 비교.
- 팔: 본선 vs 투영 지도 vs 진단3종 실차 가정 vs 투영+진단3종, 각각 층 ON/OFF·cap sweep. 네 가지 강제(구멍 안 정보·공간 채널·지름길 제거·perturbation 편집 검증)+진단 게이트, 진단3종 각각 대조군, 정렬 부분집합 재검증·BLOCKED 규칙, 전체 범위 학습, 증거 fusion>remove AND >far-shuffle AND perturbation 반응.
- 교훈 체크포인트: 조건 지도를 만들 때 구멍 안 정보 유무를 먼저 확인한다. zeroing 지도는 정보 없는 조건이라 입력 증거 판정 자체가 무효에 가깝다.
