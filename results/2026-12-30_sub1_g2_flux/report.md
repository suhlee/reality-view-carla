# 서브1 G2 FLUX (Lee 지시 2026-12-30 02:36 KST)

G안 기본 렌더(base_s1, depth1920+alpha0+scale08+cap300k)에 FLUX.1 schnell
img2img 보정. O2 FLUX와 같은 구조를 G 입력으로 바꾼 것.
- 설계: 강도 0.15/0.3 대표15 → raw/blend25/blend50 합성, 자차 재합성,
  최고 강도 표시50. 게이트 ΔSSIM≥+0.01·엣지80%·표시50 하락 없음.
- 서브1 `/mnt/data/suhlee/g2-flux-20261230/` code/g2_flux.py, run_g2_queue.sh
  (VRAM 사용≤48,943MiB 시작, 여유<6,144MiB 가드 우리 작업만 종료).
- 02:38 큐 시작, SSL CA 번들(메인에서 복사) 적용 후 schnell 미러 가중치
  32GB 다운로드 완료, 파이프라인 로딩 중 VRAM 약 8.8GB 점유.
- 02:52 실측: 큐·본체 프로세스가 SIGSTOP(T) 상태. 한 번 재개했으나 다시
  정지됨 — 외부 조정으로 판단해 더 건드리지 않음. G안 data_weather_prop
  학습(s1 800/1000스텝, 02:55)이 먼저 도는 큐 순서로 보임.
- 재개: `kill -CONT 4034044 4034052` (PID는 재확인 필요).
  완료 시 out_g2_flux/summary_g2_flux.json, 사진·영상·의견 보고 필요.
- 2026-12-30 07:53 KST Lee 지시로 G2 종료해 VRAM 반환: 큐 4034044·본체
  4034052 SIGTERM+SIGCONT, 07:54 실측 VRAM 사용 6,529→183MiB·여유
  97,105MiB·GPU 계산 프로세스 없음. T안 3단계는 무간섭 계속 실행.
  삭제 없음, 가중치 hf-cache 32GB 유지. 재시작 기록 서브1
  `/mnt/data/suhlee/g2-flux-20261230/RESTART_G2.txt`:
  `nohup bash /mnt/data/suhlee/g2-flux-20261230/code/run_g2_queue.sh >/dev/null 2>&1 &`
  (T 완료 후 또는 Lee 명시 재개 시에만, 순서 G→T→G2 유지).
