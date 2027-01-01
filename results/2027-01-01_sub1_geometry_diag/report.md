# 서브1 본학습 전 geometry 토큰 구분·branch gradient 진단 (Lee 지시 2027-01-01 07:55 KST)

## 결론 먼저

geometry 토큰 구분과 branch gradient를 살리는 조합을 찾았다. **base RGB 포함 geometry 입력 + xy 임베딩 + LayerNorm + 토큰 평균 제거(centering) + far-scene InfoNCE 대조 손실(가중 0.5)만** 쓴 `geom_contrastive_only`가 제안 통과 기준 5개를 모두 통과했다. 반대로 geometry 보조 복원(auxiliary reconstruction) 손실은 토큰을 다시 비슷하게 만들고 shuffle gap을 0으로 만들어 **넣지 않는 쪽이 맞다**.

단, 이것은 본학습이 아니고 W/V2 점수 실험도 아니다. 서브1 U 캐시(264프레임, atlas 유래 cond 384×384) 위 작은 대리 Spatial Adapter+디코더 진단이다. native 1920이 아니고, 출력 화면 정렬 깊이 투영 조건도 아니며, 카메라 pose/ray가 캐시에 없어 camera-index 임베딩으로 대체했다. 따라서 "이 조합을 다음 본학습 조건으로 가져갈 근거"이지 입력 사용 증거 자체는 아니다. 본학습에서는 fusion > remove 이고 fusion > far-shuffle을 다시 확인해야 한다.

## 실행 조건

- 서버: 서브1 `sub-server`, 계정 `suhlee`. 시작 VRAM free 74,582,130,688 / 102,012,944,384 bytes = 73.1%로 30% 규칙 충족. 우리 프로세스는 GPU 메모리 8% 상한을 걸었고 실제 peak allocated 1,005,452,800 bytes(약 0.94GiB). 다른 사용자 작업은 건드리지 않았다. `nvidia-smi`는 NVML driver/library version mismatch로 읽히지 않아 torch `cuda.mem_get_info`로 측정했다.
- 데이터: U 캐시 train 264프레임, 26개 run. cond atlas 유래 384×384×45, fisheye 4×144×256, DINOv2 토큰 4×18×24×384, GT 512×288을 대리 디코더용 256×144로 축소. diagnostic 채널 9:45(semantic/map/instance/box)와 이전 생성 화면은 사용하지 않았다.
- branch: raw(DINO+fisheye CNN, 432토큰) + geometry(576토큰) 두 개만. far-shuffle은 다른 run 장면.
- 변형 6개, 같은 seed/초기화, 각 400스텝 짧은 진단 학습(batch 8, branch dropout 0.25) + 별도 8장면 overfit probe 150스텝. 총 112.4초.
- 코드: `geometry_diag.py` SHA-256 `0f4fbaa6714c97151a409fd3dd0ac17d9dac2adc52284e7e00fffd92915ee089`, 서브1 `/mnt/data/suhlee/geometry-diag-20270101/` 사본과 일치. 요약 `summary.json` SHA-256 `b4029ed81338b7165a0c15432c625fc88fb834a6d74bc135c1a29b0888b81621`, 서브1 원본과 일치.

## 통과 기준 (assistant 제안, Lee가 정한 게이트 아님)

본학습 전에 다음 5개를 모두 만족하면 통과로 제안한다. 숫자는 이번 진단에서 정한 제안 기준이며, 미달이 곧 종료를 뜻하지 않는다.

1. correct vs far-shuffle geometry cosine ≤ 0.95 (32장면 평균, 400스텝 후)
2. geometry/raw branch gradient norm 비율 0.2–5.0 (주 손실만으로 측정한 값. 보조손실이 만든 gradient로 부풀리지 않기 위해)
3. attention entropy 정규화 값 ≤ 0.95 (최대 entropy 대비)
4. 8장면 overfit probe loss 감소 ≥ 30% (150스텝)
5. overfit 후 geometry far-shuffle gap ≥ 0.005 L1 (틀린 geometry를 넣으면 확실히 나빠져야 함)

## 결과 (400스텝 후, overfit은 별도 150스텝)

| 변형 | geometry cosine | raw cosine | adapter 출력 cosine | geometry/raw grad 비율(주손실) | entropy 정규화 | overfit 감소 | geometry shuffle gap | geometry remove gap | 판정 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline_maskonly (mask 등 6채널, RGB 없음, xy/정규화 없음) | 0.425 | 0.786 | 0.816 | 0.055 | 0.868 | 63.8% | 0.0297 | 0.0144 | gradient 미달 |
| geom_rgb_xy_norm_center (base RGB+xy+LayerNorm+centering) | 0.744 | 0.743 | 0.845 | 0.124 | 0.811 | 60.8% | 0.0136 | 0.0522 | gradient 미달 |
| geom_strengthened_aux_contrastive (aux 1.0 + InfoNCE 0.5) | 0.646 | 0.809 | 0.919 | 0.479 | 0.856 | 65.4% | 0.0043 | 0.0046 | shuffle gap 미달 |
| geom_aux03_con01 (aux 0.3 + InfoNCE 0.1) | 0.599 | 0.753 | 0.882 | 0.308 | 0.881 | 64.3% | 0.0048 | 0.0087 | shuffle gap 미달 |
| **geom_contrastive_only (InfoNCE 0.5만)** | **0.550** | 0.620 | 0.838 | **0.555** | **0.776** | **64.4%** | **0.0572** | **0.0897** | **전부 통과** |
| geom_aux_only03 (aux 0.3만) | 0.910 | 0.623 | 0.795 | 0.011 | 0.827 | 64.5% | 0.0000 | 0.0001 | gradient·gap 미달 |

초기화 시점도 중요하다. baseline geometry cosine은 0.997로 V 본실험의 0.9987과 같은 수준이었고 gradient 비율 0.065였다. base RGB+xy+LayerNorm+centering만으로 초기화 cosine 0.838, gradient 비율 0.396까지 올라갔다. 즉 토큰 구분 문제는 입력 채널(RGB 제외)과 공통 성분(common mode)이 컸다. 다만 400스텝 뒤에는 그 조합만으로는 gradient 비율이 0.124로 다시 떨어져, InfoNCE 없이는 geometry branch가 주 손실에 계속 쓰이지 않았다.

## 왜 이렇게 됐나 (측정 근거와 가설 분리)

- 측정: InfoNCE만 쓴 변형은 주 손실 기준 gradient 비율 0.555로 baseline 0.055의 약 10배, geometry cosine 0.550, shuffle gap 0.0572로 가장 컸다. 전체 손실 기준 geometry gradient는 대조 손실이 지배해 비율 29.7로 크므로, 본학습에서는 대조 가중치를 그대로 키우면 geometry 인코더가 장면 정체성(scene identity)만 배울 위험이 있다. 주 손실 비율이 균형 잡힌 것과 전체 gradient가 큰 것은 분리해서 봐야 한다.
- 측정: aux 복원만 쓴 변형은 cosine 0.910으로 다시 비슷해지고 shuffle gap 0.0000이었다. base RGB/마스크를 복원하는 보조 과제는 토큰을 "어느 장면이나 비슷한 지도"로 만들어 어댑터가 geometry를 무시하게 한 것으로 보인다. aux를 섞은 두 변형도 shuffle gap이 0.0043–0.0048로 기준에 못 미쳤다.
- 측정: attention entropy는 초기화 때 전 변형 0.994–0.998로 거의 균일했고, 400스텝 뒤 0.776–0.881로 내려갔다. entropy만으로는 입력 사용을 보장하지 않는다(aux 변형도 0.827).
- 주의: 대리 디코더의 주입 RMS 비율은 2.8–4.8로 실제 생성기 hidden 대비 비율과 비교할 수 없다. 본학습에서는 hidden 대비 주입 RMS 비율 기록과 0.15 cap 같은 기존 원칙을 그대로 적용해야 한다.
- 주의: InfoNCE는 전역 임베딩으로 장면을 구분하므로 위치 정보가 아니라 장면 정체성을 배웠을 가능성을 배제할 수 없다. 그래서 본학습 통과 조건은 이 진단이 아니라 대표15/표시50에서 fusion > remove 이고 fusion > far-shuffle인지로 다시 판정해야 한다.

## 다음 본학습에 가져갈 조건 (제안)

1. geometry 입력에 base RGB(출력 정렬 조건에서는 깊이 투영 RGB latent)를 포함하고 mask만으로 만들지 않는다.
2. 토큰 LayerNorm + 평균 제거 + xy 임베딩을 유지한다. camera ray/pose는 캐시에 정확한 값이 있을 때 exact로 넣고, 없으면 placeholder라고 라벨한다.
3. far-scene InfoNCE 대조 가중 0.5를 시작점으로 하되, 전체 gradient가 geometry 쪽으로 과도하게 쏠리는지 층별/branch별로 기록한다. 필요하면 0.1–0.5 사이를 본학습 초반에 비교한다.
4. geometry aux 복원 손실은 넣지 않는다.
5. 본학습 전 진단 5개 기준을 그대로 다시 측정하고, 하나라도 미달이면 본학습을 시작하지 않고 원인을 분리한다. 이 기준은 assistant 제안이므로 Lee가 조정할 수 있다.
6. 본학습 판정은 기존대로 대표15 ΔSSIM ≥ +0.01, 엣지 유지 ≥ 80%, 표시50 하락 없음, fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거로 인정한다.

## 남은 것

- 이 진단은 atlas 유래 cond 캐시로 했다. W안의 출력 화면 정렬 깊이 투영 RGB latent + 관측/구멍 마스크 조건에서도 같은 5개 기준을 통과하는지 본학습 직전에 다시 확인해야 한다.
- 서브1 큐에는 이 결과와 통과 조건을 기록했고, W 탐침 시작 여부는 Lee 결정으로 남아 있다. Space/커밋 동기화는 이번 진단 범위에서 하지 않았다.

## Lee 기억 지시 (2027-01-01 08:01 KST)

Lee가 이 통과 조합을 기억하라고 지시했다. 다음 어댑터 본학습에서는 geometry 입력에 base RGB를 포함하고, xy 임베딩, LayerNorm, 토큰 centering, far-scene InfoNCE 0.5만 적용한다. geometry aux 복원 손실은 넣지 않는다.
