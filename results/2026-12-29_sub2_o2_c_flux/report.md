# 서브2 큐 재배열: H 일시정지, O2 FLUX → C FLUX (2026-12-29 23:02 KST Lee 지시)

## 한 일
- H 감독1024 감시자(run_h_vcam1024.sh) 정지 23:02:54 KST. clear30 수집은
  22:58 이미 실패 종료(frames=0, collect exit=1) 상태였다. 스크립트·로그 보존, 삭제 없음.
- 큐 순서 기록: 서브2 `/mnt/hdd/suhlee/c-flux-sd3-20261229/queue_order_20261229_2302.txt`
  1. O2 FLUX 2. C FLUX 3. H 재개(감독1024; clear30 재시도는 실패 원인 확인 후)
- 게이트 확인:
  - FLUX.1 schnell Apache-2.0, 공식 repo gated(토큰 없음, 파일 401).
    unsloth/FLUX.1-schnell 미러 LFS 11개 파일 SHA-256 전부 공식과 일치 확인 후 사용.
  - Fill-dev는 비영리라 제외. schnell + FluxInpaintPipeline, steps4/guidance0/max_seq256.
  - VRAM 피크 약 36GB bf16, 서브2 여유 안. 시작 규칙(사용 ≤48,943MiB) 대기 후 실행.
  - O 입력: o-pixel-texture out/img trilinear+raw(구멍 검정)+GT, 표시50+프로브6장.
    관측 마스크=raw 비검정, 후합성으로 관측 픽셀 보존.
  - C 어댑터: 68채널(68,72,128) CNN 토큰을 텍스트 토큰 뒤에 붙이고 인코더만 학습,
    schnell 동결, 800스텝 프로브, cond on/off 평가.
- 가중치 다운로드 시작(서브2 hf-cache), C 데이터 export(메인) 후 전송 예정.
- 큐 감시자 code/run_flux_queue.sh: VRAM 규칙 대기 → O2 → C → H 감독1024 재시작.

## 주의
- 대표15 전체 O 렌더 이미지는 저장돼 있지 않아 프로브6장+표시50으로 먼저 판정.
- C FLUX는 프로브(800스텝, 인코더만)라 본학습 판정이 아님. schnell 증류 붕괴 가능성 명시.
- 다른 사용자(gru) 작업 무간섭. VRAM 사용 56GB대로 시작 규칙 미달이라 대기 중.
- 23:06경 다른 H 작업이 감독1024 감시자를 재시작해 23:15 다시 정지함. 부모가 H 담당에게 일시정지 전달 필요.
- 큐 감시자 PID 1203458, 23:15:34 시작, wait_vram used=54780MiB.
- 정정: O2 입력 정본은 o-sdxl-repair cache npz 94장(base_pre+hole+gt)이며
  O2 SDXL과 같은 입력·마스크·합성·apply_ego로 대표15/표시50/검증29 평가하도록 스크립트 교체.
- sentencepiece 설치(venv-sdxl). C 데이터 전송 643M 도달, 가중치 22G 다운로드 중.
- 23:17 KST Lee VRAM 일회 예외 지시. 기존 대기 감시자(PID 1203458)만 정지하고
  code/run_flux_queue_override_20261229.sh(sha256 e96437f4…, 서브2 해시 일치)로 교체.
  상시 시작 규칙(사용 ≤48,943MiB) 불변, O2 단계만 예외 시작, 여유<6,144MiB면
  우리 단계 프로세스 그룹만 종료하는 가드 추가. C 단계는 정상 규칙 복귀,
  O2 실패 시 큐 중단(C/H 미시작).
- 가중치 다운로드 29/29 완료 후 23:24:07 KST O2 시작(PID 1223128,
  시작 시 사용 56,053MiB·여유 41,186MiB). 생성 진행 확인, 우리 GPU 점유
  약 37.4GB, 여유 약 9.8GB(가드 위).
- O2 부분 결과(대표15 강도 스윕 완료): 입력 0.6746 대비 강도0.7 0.6177
  (PSNR 19.1747, 엣지 0.5527), 강도0.85/1.0 각 0.4360으로 붕괴.
  입력 기준선 미달이라 O2 FLUX 채택 불가 방향.
- 23:35:20 KST 다른 사용자 신규 프로세스(약 21.5GB)로 여유 5,290MiB까지
  떨어져 가드 작동, 우리 O2 프로세스 그룹만 종료(rc=124). 표시50 36/50행까지
  진행, summary_o2_flux.json 미생성, 산출물 162파일 보존. 큐 중단으로
  C FLUX·H 재개 미시작. 다른 사용자 작업 무간섭, 삭제 없음.
- 주의: H vcam1024 감시자(PID 1224843)가 다시 살아 있음(23:36 실측).
  일시정지 전달 확인 필요.
