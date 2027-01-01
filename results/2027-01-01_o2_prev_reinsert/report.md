## 큐 맨 앞 갱신 (Lee 지시 2027-01-01 08:05 KST, O2 이전 생성 화면 재투입 같이 실험)
1. 실행 중: O2 FLUX 병렬 raw+geometry (서브2 PID 792359). 중단하지 않는다.
2. 다음 실행(현재 O2 FLUX 병렬 결과 보고 직후): O2 이전 생성 화면 재투입 실험. O2는 O안 기하 화면(메시+텍스처)을 FLUX 생성기로 마지막 2D 픽셀 단계에서 보정하는 안이며, 여기에 마지막으로 생성한 사진을 다시 넣는다.
   - 이전 화면 경로(필수): 마지막 생성 화면을 ego-motion warp로 현재 시점에 정렬한 뒤 노이즈를 섞어 생성기 시작점/힌트로만 넣는다. 어댑터에는 절대 넣지 않는다. temporal adapter branch도 만들지 않는다.
   - 어댑터 branch는 raw(원본 어안 RGB DINOv2 토큰+RGB CNN)+geometry(출력 화면 정렬 깊이 투영 base RGB/관측·구멍 마스크) 두 개만. diagnostic branch 제거.
   - 어댑터 전달 원칙: 토큰마다 patch xy, camera ray, ego 카메라 위치/자세 yaw sin/cos, 시간, modality 임베딩; geometry는 기하 투영으로 출력 화면 정렬; branch dropout 0.25; far-shuffle 대조; hidden 대비 주입 RMS 비율 층별 기록+cap; 본학습 전 correct vs far-shuffle cosine, branch gradient, attention entropy, 8장면 overfit probe.
   - geometry 진단 통과 조합 적용(2027-01-01 서브1 진단, Lee 기억 지시): geometry 입력 base RGB 포함 + xy 임베딩 + LayerNorm + 토큰 centering + far-scene InfoNCE 0.5만. geometry aux 복원 손실은 넣지 않는다.
   - 비교 팔: (a) 현재 O2 FLUX 병렬과 같은 조건의 이전 화면 없음 기준, (b) 이전 1프레임 warp+노이즈 재투입, (c) 노이즈 비율 축(sigma 0.3/0.5 등 기록), 가능하면 (d) 이전 구간8 warp+노이즈를 별도 팔로 분리해 1프레임과 비교한다. 한 번에 바꾸는 변수를 분리한다.
   - 대조군 필수: prev remove(이전 화면 제거), prev far-shuffle(먼 장면 이전 화면 교체, 인접 프레임 shuffle 금지), prev nowarp(warp 없음), noise-only(이전 화면 없이 같은 노이즈), raw/geometry/all remove·far-shuffle. 이전 화면 사용 증거는 재투입 팔이 prev remove와 prev far-shuffle보다 모두 높을 때만 인정한다. branch 입력 사용 증거도 fusion>remove 이고 fusion>far-shuffle일 때만 인정한다.
   - 학습/평가 분포: 학습 때 이전 화면은 자기 생성 결과 분포를 쓰도록 하고(필요하면 scheduled sampling 비율 기록), GT 이전 화면은 oracle 진단으로만 라벨링해 본 결과와 섞지 않는다. 평가 첫 프레임 이전 화면 출처를 기록한다.
   - ego 차는 알려진 Model3 모델 렌더링을 따로 합성해 생성 보정이 ego를 뭉개지 않게 한다(파이프라인에서 가능한 범위와 합성 순서를 기록).
   - 게이트: 대표15 기준 O2 입력/현재 O2 기준 대비 ΔSSIM >= +0.01, 엣지 유지율 >= 80%, 표시50 하락 없음, 사진 확인. 감독/렌더/생성 해상도와 GT 출처를 점수 옆에 기록하고, 768 캐시 연속성이면 native 1920 아님으로 라벨링한다. 1920 제한 시 OOM/시간/붕괴를 측정해 기록한다.
   - 운영: VRAM 30% 이상 사용 가능할 때 시작, free<6GiB guard는 우리 작업만 대기/중단, 다른 사용자 작업 무간섭. 완료 시 대표15/표시50, 게이트, 왜 통과/미달인지, prev/branch 입력 사용 증거, 사진/동영상(GT|결과)을 따로 보고한다.
3. 그 다음: 기존 큐 V2 raw+geometry 재실험, Q15, 깊이 재수집, true1920, Q14 재실험, V 재실험(큐 맨 뒤) 순서를 따른다.


## 실행 시작 (2027-01-01 10:52 KST, 서브2)
- 직전 O2 FLUX 병렬 완료(대표15 fusion 0.6855/input 0.6788 +0.0067, 표시50 0.6892/0.6891, remove/shuffle 전부 0.6855 동일, 게이트 Δ+0.01 미달·입력 사용 증거 없음, edge 통과, 표시50 하락 없음) 후 서브2 idle 확인, PID 846646 시작, steps 500 accum 2.
- 스크립트 서브2 `/mnt/hdd/suhlee/o2-prev-reinsert-20270101/o2_prev_reinsert.py` SHA-256 `32d12dfab17d3d71e11ef71783f8318fab635a311607097d8919c2a86db070fa` 로컬 사본 일치, 로그 `o2_prev_reinsert_20270101.log`, 출력 `out/`(latent/prompt cache 직전 O2에서 복사 재사용). 큐 `/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md` 시작 기록 append 완료.
- 설계 반영: 이전 생성 화면 ECC ego-motion warp(기저 렌더 정합, cc<0.6 identity fallback)+노이즈 sigma 0.3/0.5를 생성기 시작점/힌트(inpaint init 마스크 안)만, 어댑터 금지·temporal 금지. raw+geometry+pose 별도 branch(pose 16 global, yaw sin/cos+plan, Lee 10:39-10:40), 관측 고정·구멍/경계만 생성, 조건 통로 분리, geometry 진단 통과 조합, 어댑터 전달 원칙, 층 주입 ON/OFF, ego Model3 따로 합성. 직전 O2 체크포인트 partial init(pose 신규).
- 비교/대조: prev_none(=prev remove, 직전 결과 병기), prev_warp sigma0.3/0.5, disp50 sequential+seg8, prev far-shuffle/nowarp/noise-only, raw/geometry/pose/all remove·far-shuffle, GT prev oracle 진단만. 학습 prev는 직전 O2 fusion 자기 생성 분포 665장 캐시(70% warp/10% remove/10% far-shuffle/10% nowarp).
- VRAM 시작 free 96,172/97,238MiB(98.9%, torch 측정) 30% 규칙 충족. warp 성공 591/657(90.0%, dx 평균 +3.28px, dy -0.24px, scale 0.989), prev 가능 train 598/600·eval15 10/15·disp50 49/50. 본학습 전 진단 cosine raw 0.998/geometry 1.0/pose 0.986, grad raw 0.0075/geometry 0.0145/pose 0.0018, overfit8 0.548→0.132.
- 학습 진입 확인(10:58 KST): step25 loss 0.43452, step50 0.44134, step75 0.47567, step100 0.45685, InfoNCE·RMS ratio·attention entropy 전부 유한. 768 캐시, native1920 아님. 완료 시 점수/게이트/사진/동영상 갱신 예정.

## 완료 (2027-01-01 11:08 KST, 서브2 PID 846646 종료)
- 대표15: input 0.6788, prev_none 0.6863, prev_warp_s03 0.6857(input +0.0069, prev_none -0.0006), prev_shuffle 0.6852, prev_nowarp 0.6855, noise_only 0.5222, gt_prev_oracle 0.6850(hole PSNR 19.24로 가장 높지만 SSIM은 낮음, 진단만), all_remove 0.6855, all_shuffle/raw·geometry·pose remove·shuffle 전부 0.6857. 층 주입 OFF prev_warp_no_adapter 0.6812, prev_none_no_adapter 0.6832.
- 표시50 sequential: input 0.6891, prev_none 0.6892, prev_warp_s03 0.6891, seg8 0.6890, prev_shuffle 0.6889, prev_nowarp 0.6891, noise_only 0.6536, all_remove 0.6894(최고), all_shuffle 0.6891, 층 OFF 0.6876. motion ratio prev_warp 0.8378(input 0.863).
- 게이트: ΔSSIM≥+0.01 미달(input 대비 +0.0069, prev_none 대비 -0.0006), edge 유지 통과(0.4907 vs input 0.5237, 93.7%), 표시50 하락 없음(0.6891=input). prev 사용 증거 없음(remove인 prev_none보다 낮음, far-shuffle보다 +0.0005뿐), branch 입력 사용 증거 없음(remove/shuffle 동일).
- 주의 sigma 축 붕괴: prev_warp_s03와 s05, prev_none과 prev_none_s05가 완전히 동일하다. FLUX schnell 4-step inpaint에서 strength 0.3/0.5가 같은 timestep 구간으로 잘려 추론 sigma가 실제로 달라지지 않았다. 학습 sigma는 0.3/0.5 jitter로 들어갔으나 추론 sigma 비교는 무효이며, 다음에는 timestep을 직접 지정해야 한다.
- 왜 미달인가: (1) feather48_a30 합성이 생성본을 30%까지만 섞어 prev 힌트 효과가 최종 점수에 작게 반영되고, (2) eval15 prev는 캐시 이전 프레임 간격이 커(10/15만 존재, 간격 중앙값 36) stale하며, (3) 어댑터 branch는 여전히 remove/shuffle 동일이라 조건이 읽히지 않고, (4) GT oracle조차 SSIM이 prev_none보다 낮아 prev 화면 자체가 SSIM 기준으로는 도움이 안 되는 구조다(hole PSNR은 오름). 사진에서도 arm 차이가 거의 없고 blur가 남는다.
- 파일: 서브2 `out/summary.json`(SHA-256 62918e48…), `out/finals/` 770장, `out/media/contact_o2_prev_reinsert.jpg`, GT|prev_warp/prev_none/seg8 동영상 3개(H.264 1024×288 yuv420p 10fps 50프레임 확인). 로컬 사본 같은 폴더 `summary.json`, `media/`. 768 캐시, native1920 아님.
- 의견: 이 형태로는 채택 불가. prev 재투입을 다시 하려면 feather alpha/합성 구조와 timestep 직접 지정 sigma, eval 연속 구간 확보가 선행돼야 한다.
