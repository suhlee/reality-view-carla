# 서브2 Q15 실행 + geometry centering 구현 차이 확인 (2027-01-01 11:43~ KST)

## 결론 먼저
- 서브2 idle 확인(V2 raw+geometry 11:42 완료) 후 다음 큐 Q15 stage a(카메라 시맨틱 전용 인코더 융합, 진단 상한)를 실행했다. PID 864820, 2027-01-01 11:48 KST 시작, 학습 진입 검증(channel seed0 step500 loss 0.19303, step3500 loss 0.17419). 시작 VRAM torch 측정 free 96,172/97,238MiB(98.9%), 30% 규칙 충족.
- Q15는 이전에 한 번도 학습된 적이 없었다. 2026-12-31 13:43~13:48 러너 3회 시도 전부 `forward_arm`의 `torch` NameError로 첫 forward에서 실패(Q15_PHASE_FAILED). 이번에 수정했다.
- 단계 b/c/d(지도/인스턴스/액터 박스)는 입력 캐시와 READY 표식이 없어 실행하지 않았다. 부분/대체 데이터로 실행하지 않는다는 큐 규칙대로 막힘으로 기록한다. 러너 전체를 돌리면 b에서 무한 대기하므로 stage a만 직접 실행했다.

## geometry centering 구현 차이 확인
비교 대상: 서브1 진단 통과 조합(geometry_diag.py), V2 본실험(9d64777b, geometry cosine 0.99917/gradient 0.00084), V2 중복 구현(e27afec5, cosine 0.79176/gradient 0.00995, 코드는 덮어써져 직접 diff 불가), O2 FLUX 병렬/재투입(같은 패턴).

1. 진단 원본: geometry 토큰 = CNN 내용만 → LayerNorm → 토큰 평균 centering → xy 추가 → modality(초기 0.02) 추가. 단일 맵 토큰 집합(576), 시간/pose/ray 임베딩 없음.
2. V2/O2 구현: cam 깊이 토큰(이미 pose+xy+ray+modality+time 추가됨)과 맵 토큰(이미 xy+modality+time 추가됨)을 합친 뒤 LayerNorm → 결합 집합 전체 centering → xy+modality+time을 다시 추가. 즉 (a) 장면과 무관한 임베딩이 들어간 토큰을 centering하고, (b) centering 뒤에 장면 무관 임베딩(xy는 위치별이지만 장면 간 동일)을 다시 더해 correct vs far-shuffle cosine이 임베딩 성분에 지배될 수 있는 구조다. modality/time RMS는 약 0.02로 작지만 xy_mlp 출력은 그보다 크다.
3. init 차이도 있다: 본실험 init probe3_parallel(266텐서, geom_cnn 첫 층 5채널이라 8채널 입력과 shape 불일치로 미로드), 중복 init v_main/earlymid(282텐서, geom_cnn 8채널 로드). 두 체크포인트 모두 geom_norm은 없어 LayerNorm은 신규다. 따라서 cosine 차이 전부를 centering 순서 탓으로 단정할 수 없고, 중복 코드가 없어 정확한 구현 diff는 불가능하다.
4. 의견: 다음 adapter 실험에서는 진단 원본 순서(내용 토큰만 LN→centering→xy, modality/time 재추가 금지 또는 centering 뒤 최종 단계에서 한 번만)를 지키고, cosine 진단은 임베딩 추가 전 내용 토큰과 추가 후를 분리해 기록하는 것이 맞다.

## Q15에 적용한 것
- Q15는 토큰 어댑터가 아니라 dense FiLM 융합(시맨틱 전용 인코더 → UNet e1~e4 FiLM, zero-init)이라 토큰 centering이 그대로 적용되지 않는다. 대신:
  - `fusion_centered` 팔 추가: branch 특징을 FiLM 전에 공간 평균 centering(토큰 centering의 dense 대응).
  - `fusion_off` 팔 추가: FiLM 층 주입 OFF(용량/층 주입 ON·OFF 대조).
  - 본학습 전 진단 `Q15_CENTERING_DIAG`: 시맨틱 branch 특징 correct vs far-shuffle cosine을 raw/centered로 단계별 기록.
  - 원래 4팔(channel/fusion/fusion_remove/fusion_shuffle)은 Q14 비교를 위해 그대로 유지. 팔 6개 × seed 0/1, 각 4000스텝 crop256 BS8, feather48_a30, ego 따로 합성(apply_ego).
- 버그 수정: `forward_arm(torch, ...)` 시그니처, VRAM guard를 nvidia-smi(NVML mismatch rc=18로 실패) 대신 torch 측정으로 교체.
- 스크립트 서브2 `/mnt/hdd/suhlee/o2-flux-queue-20261230/code/q15_encoder_fusion.py` SHA-256 `46b06b3656803ae6cdb9a999c8f36ede8ca2e688cb7ec300e6749472d4239013`, 백업 `.bak-20270101-centeringcheck`(7d7f9c0a). 패치 스크립트 로컬 `patch_q15.py`.
- 로그 `/mnt/hdd/suhlee/o2-flux-queue-20261230/logs/q15_encoder_fusion.log`, 출력 `q15_encoder_fusion/`, PID 파일 `q15_encoder_fusion/q15_stage_a.pid`.
- 조건: 768x432 캐시 연속성(native 1920 아님), 카메라 시맨틱 GT 진단 상한이라 본선 채택 근거 아님. 게이트 대표15 ΔSSIM≥+0.01(input O 기준), edge retention≥80%, 표시50 하락 없음. 입력 사용 증거는 fusion>remove 이고 fusion>shuffle일 때만.
- 완료 시 팔마다 summary JSON·사진·GT|결과 영상이 `q15_encoder_fusion/`에 남는다. 단계 b/c/d는 캐시 준비 전까지 막힘.

## 중간 결과 (2027-01-01 11:54 KST)
- channel seed0: 대표15 0.6846 (input 대비 +0.0058), 표시50 0.6900 (+0.0009), edge retention 1.0013/0.9969. seed1: 대표15 0.6853 (+0.0065), 표시50 0.6897 (+0.0006). 채널 대조 팔은 게이트 +0.01 미달(Q14 sem 0.6850과 같은 수준, 재현 확인).
- Q15_CENTERING_DIAG (시맨틱 branch 특징 correct vs far-shuffle cosine): stage0 raw 0.67673 -> centered 0.30515, stage1 0.63238 -> 0.32616, stage2 0.52972 -> 0.20663, stage3 0.55934 -> 0.19033. 공간 평균 centering이 공통 성분을 제거해 장면 구분을 크게 살린다. fusion_centered 팔 결과가 이 구분이 점수로 이어지는지 판정한다.

## 최종 결과 stage a (2027-01-01 12:13 KST 완료, seed 평균)
입력 O 대표15 0.6788 / 표시50 0.6891. 게이트 대표15 0.6888, edge retention 80%, 표시50 하락 없음.

| 팔 | 대표15 | 표시50 |
|---|---|---|
| channel (Q14 채널 대조) | 0.6849 | 0.6898 |
| fusion (전용 인코더 FiLM) | 0.6866 | 0.6900 |
| fusion_remove | 0.6846 | 0.6897 |
| fusion_shuffle | 0.6845 | 0.6898 |
| fusion_centered | 0.6853 | 0.6899 |
| fusion_off (FiLM OFF) | 0.6848 | 0.6897 |

- 게이트 미달: fusion 대표15 +0.0078로 +0.01에 -0.0022 부족. edge retention 약 0.99 통과, 표시50 +0.0009 하락 없음.
- 입력 사용 증거 있음(작음): fusion이 remove(+0.0020)와 shuffle(+0.0021)을 대표15에서 모두 이기고 표시50에서도 +0.0003/+0.0002 앞선다. 전용 인코더 구조 기여 fusion-channel +0.0017.
- centering 판정: 진단 cosine은 centered가 훨씬 구분되지만(0.19~0.33 vs raw 0.53~0.68) 점수는 fusion_centered 0.6853으로 fusion 0.6866보다 -0.0013 낮다. dense FiLM에서는 공간 평균(장면 구성 정보)을 지우는 것이 손해였다. 토큰 어댑터의 centering과 dense FiLM의 공간 평균 제거는 다르게 봐야 한다.
- 왜 게이트 미달인가: 잔차 보정+feather 합성 구조의 상한 안에서 시맨틱 기여가 +0.002 수준이라, 전용 인코더로 읽히게 만들어도 +0.01에는 못 미친다. 진단 상한이라 본선 채택 근거도 아니다.
- 산출물: 서브2 q15_encoder_fusion/summary_q15_stagea.json, 팔별 summary/media contact+video 12쌍. 로컬 대표 사진 media/contact_stagea_fusion_s1.jpg.
- 다음: 단계 b/c/d는 map/instance/box 캐시 없어 막힘. 서브2 idle, 다음 큐(깊이 재수집 등) 진행 판단 필요.
