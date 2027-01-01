# Q14 카메라 시맨틱 재실험 보고서 (서브2, 2027-01-01)

## 실행 개요
- 서버: 서브2 (`sub2`, 계정 suhlee), PID 877321, 12:25경 시작 ~ 13:15 KST 완료 (학습·평가 2,988초).
- 지시 맥락: 깊이 재수집을 큐 맨 마지막으로 이동(12:22), true1920은 깊이/CARLA 의존이라 함께 뒤로, 다음 CARLA 불필요 항목인 Q14 재실험 실행. CARLA 수집 없음.
- 시작 VRAM torch free 96,172/97,238MiB (98.9%), 서브 30% 규칙 충족. 다른 사용자 작업 무간섭, 삭제 없음.
- 코드: 서브2 `/mnt/hdd/suhlee/o2-flux-queue-20261230/code/q14_rerun_20270101.py` (SHA-256 753226a4f28f5c2bc18fd39bb4909c7dd22fd5585980f055bc868cd3ecea242e)
- 출력: 서브2 `q14_rerun_20270101/` (`summary_q14_rerun.json`, 팔별 체크포인트·사진·동영상), 로그 `logs/q14_rerun_20270101.log`, 큐 `queue.md` 시작/완료 기록 append 완료.
- 해상도: 768×432 캐시, **native 1920 아님**. ego Model3 따로 합성 유지. 진단 상한(CARLA 시맨틱 GT, 실차 입력 아님).

## 캐시 확인과 3종 규칙
- 카메라 시맨틱 캐시 있음 (`q14_semantic/cache` + `sem_cache`, 학습 600프레임).
- **인스턴스/actor box 캐시는 서브2에 없음** (o2 폴더와 `q15_encoder_fusion/input_cache` 직접 확인, input_cache 비어 있음). 따라서 시맨틱·인스턴스·actor box 3종 동시 포함 규칙은 이 실행에서 충족 불가이며, 부분·대체 데이터로 만들지 않고 막힘으로 기록했다. Q14 본래 목적인 카메라 시맨틱 팔만 그 사실을 명시해 진행했고, 이 결과는 3종 판정으로 쓰지 않는다.

## Q15와 무엇이 다른가 (Q15 재실행 아님)
Q15 stage a는 FiLM 전용 인코더만이었다(fusion 0.6866, remove 0.6846, shuffle 0.6845). 이번 Q14 재실험은 2026-12-31 큐 설계대로 다음을 추가했다.
1. **hard-negative 대조**: 시맨틱 그룹 히스토그램이 가장 비슷한 다른 장면(근접 프레임 제외)을 hard negative로 삼아 margin 손실 `relu(0.005 + L1_correct − L1_hardneg)` + InfoNCE.
2. **초기·중간층 반복 주입**: FiLM e1~e4 + cross-attention e3/e4. 시맨틱 토큰은 내용 LayerNorm → token centering → xy embedding 순서.
3. **인코더 dropout**(가지 0.10, 채널 0.10) + **16ch bottleneck** 투영 후 주입.
4. **long-tail**: 차량/구조물 있는 프레임 샘플링 가중, 차선/차량/구조물 픽셀 손실 가중.
5. **목표 선명화**: Sobel gradient L1 손실.
- 팔 6개 × seed 0/1, 각 4,000스텝, BS8, crop256: channel(원본 채널 접합 대조), fusion, fusion_nocontrast(대조 손실만 제거한 ablation), fusion_remove(시맨틱 0), fusion_hardshuffle(시맨틱을 hard-negative 장면 것으로 교체해 학습), fusion_off(층 주입 OFF).
- 추가로 fusion 모델 평가 시 counterfactual(같은 모델에 remove/hardshuffle/farshuffle 시맨틱 투입) 측정.
- 관측 고정: composite feather48_a30(구멍 마스크 밖 alpha 0, 안쪽 최대 0.30)으로 Q14/Q15와 비교 가능하게 유지, hole/boundary 지표 별도 보고.

## 본학습 전 진단 (토큰 붕괴 방지)
- correct vs far-shuffle cosine: stage0 0.699, stage1 0.694, stage2 0.600, stage3 0.497 → 기준 ≤0.95 통과, 0.99 이상 아님.
- correct vs hard-negative cosine: 0.886~0.939 (비슷한 장면이라 높음).
- 8장면 overfit probe: 손실 감소 60.7% (기준 ≥30% 통과).
- far-shuffle gap L1 (probe 후): 0.0029 (기준 ≥0.005 미달).
- attention entropy 정규화: 초기 e3 0.999/e4 0.999, 학습 후 fusion_s1 e3 0.990/e4 0.957 → 기준 ≤0.95 미달, cross-attention이 거의 균일하게 퍼짐.
- gradient 비율: 초기 측정값 0은 출력층 zero-init 때문이라 진단 구현 한계였다(초기에는 인코더로 gradient가 흐르지 않음). 학습 후 재측정: 시맨틱 가지 gradient 0.061, 메인 인코더 0.457, 비율 0.134 → 기준 0.2~5 아래. 시맨틱 가지가 메인보다 약하게 학습됨.

## 결과 (seed 평균, 대표15 / 표시50 SSIM)
입력 O: 대표15 0.6788, 표시50 0.6891. 게이트: 대표15 ≥0.6888 (+0.01), edge 유지 ≥80%, 표시50 하락 없음.

| 팔 | 대표15 | 표시50 | edge F1(대표15) | hole SSIM | boundary SSIM |
|---|---|---|---|---|---|
| channel | 0.6850 | 0.6900 | 0.5200 | 0.6233 | 0.6857 |
| **fusion** | **0.6859** | **0.6900** | 0.5175 | 0.6241 | 0.6856 |
| fusion_nocontrast | 0.6864 | 0.6899 | 0.5187 | 0.6250 | 0.6864 |
| fusion_remove | 0.6861 | 0.6898 | 0.5148 | 0.6245 | 0.6855 |
| fusion_hardshuffle | 0.6845 | 0.6897 | 0.5194 | 0.6229 | 0.6849 |
| fusion_off (층 주입 OFF) | 0.6852 | 0.6899 | 0.5138 | 0.6239 | 0.6854 |

- **게이트 미달**: fusion +0.0071 (0.6888까지 0.0029 부족), 최고 팔 nocontrast도 +0.0076. edge 유지 약 0.99로 통과, 표시50 하락 없음(+0.0009).
- Q15 fusion 0.6866 대비 fusion −0.0007, nocontrast −0.0002. 즉 이번 보강 조합이 점수를 올리지는 못했다.
- 층 주입 ON(fusion 0.6859) vs OFF(0.6852): +0.0007, 주입 자체는 작게 기여.

## 입력 사용 증거 판정
- 학습 팔 기준: fusion > hardshuffle (+0.0014)이지만 **fusion < remove (−0.0002)**라서 "fusion이 remove와 shuffle 모두보다 높을 때만 입력 사용 증거" 기준 **미충족**.
- 평가 시 counterfactual (같은 fusion 모델, seed 평균 대표15): correct 0.6859, remove 0.6853 (−0.0006), hardshuffle 0.6760 (−0.0099), farshuffle 0.6786 (−0.0073). 틀린 시맨틱을 넣으면 크게 떨어지므로 **시맨틱을 읽기는 하지만, 맞는 시맨틱이 주는 이득이 remove 대비 +0.0006뿐**이다. 대조 손실이 "틀린 시맨틱에 민감하게"는 만들었지만 "맞는 시맨틱으로 더 잘 그리게"는 만들지 못했다(nocontrast가 오히려 최고점).
- 주입 강도: FiLM shift RMS 비율 0.10~0.22, cross-attention residual RMS 비율 e3 0.19~0.28/e4 0.20~0.37로 주입이 꺼져 있지는 않다. 병목은 주입 부재가 아니라 attention 균일(entropy 0.96~0.99)과 시맨틱 가지 gradient 약함(비율 0.134), 그리고 관측 시맨틱 자체가 구멍 영역에서는 비어 있다는 점(사진에서 시맨틱 패널 구멍이 검게 빔)이다. 즉 생성해야 할 구멍 안쪽에는 시맨틱 정보가 없고, 관측 영역 시맨틱은 이미 RGB/기하 화면에 들어 있어 추가 정보가 적다.

## 사진 확인
- 대표 사진 `media/media_fusion_s1_contact.jpg` (GT | 입력 O | 관측 시맨틱 | fusion_s1): 결과는 입력과 가깝고 구멍 영역은 흐릿하게 메워짐, ego 차량은 따로 합성돼 선명함. 시맨틱 패널에서 구멍(차량 주변·미관측)이 검게 비어 있어 위 해석과 일치.
- 동영상 `media/media_fusion_s1_video.mp4`: GT|결과, H.264 1024×288 yuv420p 10fps 50프레임, faststart. 로컬 해시가 서브2 원본과 일치함을 확인.
- 최고 팔 사진 `media/media_fusion_nocontrast_s0_contact.jpg`도 함께 가져옴.

## 왜 미달인가 / 무엇이 필요한가 / 다음 조치
1. **구멍 안쪽 시맨틱 전파가 핵심 부족분** (기대 효과 최대): 관측 시맨틱만으로는 생성 영역에 정보가 없다. Q15 보강 항목(지도/차선 topology/깊이 평면으로 semantic_completed 전파 + 불확실성 마스크)이 정확히 이 지점이다. 단 인스턴스/actor box 캐시가 없어 3종 동시 포함은 CARLA 복구 후 수집이 필요.
2. **cross-attention 균일 문제**: entropy 0.96~0.99. 토큰 수 축소, temperature/스케일 조정, 위치 bias 강화, 또는 FiLM만으로 단순화(Q15가 점수는 더 높았음) 중 택일해 ablation.
3. **대조 손실 가중 조정**: 현재 margin+InfoNCE는 shuffle 민감도만 키우고 점수는 낮춤. 가중을 줄이거나 margin만 남기는 쪽이 유리해 보임(nocontrast 최고).
4. **시맨틱 가지 gradient 강화**: 비율 0.134 → 가지 전용 학습률/손실 가중, bottleneck 폭 조정.
5. 데이터·해상도: 768×432 캐시 한계, native 1920은 깊이 재수집(CARLA 드라이버 복구) 의존이라 큐 맨 마지막 유지.

## 최종 의견
Q14 카메라 시맨틱 단독으로는 게이트 도달이 어렵다는 근거가 더 쌓였다(원본 sem−cond +0.0001 → Q15 +0.0020 remove 대비 → 이번 counterfactual +0.0006, 학습 팔 기준 미충족). 시맨틱을 "읽게" 만드는 문제는 상당 부분 풀렸고(shuffle 하락 −0.01), 남은 병목은 구멍 안쪽 정보 부재다. 따라서 다음은 Q14 반복이 아니라 **Q15 보강(시맨틱 전파)** 쪽이 맞고, 인스턴스/actor box는 CARLA 복구 후 수집해 3종을 채워야 한다. 보류가 아니라 방향 전환을 권한다.

## 다음 큐
- 서브2는 idle. 큐 파일 기준 남은 항목: Q15 보강(관측 고정·구멍/경계 평가·시맨틱 전파, 12:19), O2 FLUX 병렬 재실험(토큰 붕괴 방지, 큐 맨 뒤 쪽), V2 raw+geometry 재실험(그 뒤), 깊이 재수집+true1920은 맨 마지막(CARLA 드라이버 복구 전제). 순서는 Lee 판단 필요.
