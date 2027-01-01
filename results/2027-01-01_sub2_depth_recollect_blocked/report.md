# 서브2 다음 큐(깊이 재수집) 실행 시도·막힘 (2027-01-01 12:16~12:21 KST)

## 상태 확인
- Q15 stage a는 12:13 KST 완료(큐 689행 기록: fusion 대표15 0.6866/표시50 0.6900, 게이트 0.6888 미달, 입력 사용 증거 있음 fusion>remove +0.0020·>shuffle +0.0021). 서브2 idle 확인.
- 다음 큐 순서: 깊이 재수집 → true1920 → Q14 재실험 → V 재실험 → O2 부품 재실험 → 심층리서치 항목 → O3/V3/V4/X2 → O2 FLUX·V2 재실험(맨 뒤).
- 깊이 재수집 = 깊이1920 본수집(eval 6런 + train 2런, `q14_depth1920_nosem`, RGB1920·깊이1920·face768, 시맨틱 없음 본선). probe town10_disp 110프레임은 2026-12-31 완료 보존.
- 시작 조건: VRAM torch free 96,172/97,238MiB(98.9%)로 30% 규칙 충족, `/mnt/hdd` 여유 271G(예상 추가 약 30GB).

## 실행 시도와 수정
- 수집 스크립트 `code/sem_collect_depth1920_nosem_port2300.sh`의 `free_mib/total_mib`가 nvidia-smi 기반이라 NVML mismatch에서 빈 값이 되어 wait_ready 무한 대기 → torch.cuda.mem_get_info 측정으로 교체. 백업 `.bak-20270101-nvml`, bash -n 통과.
- 12:16 KST `all` 모드 시작(PID 872727), READY 확인. 그러나 CARLA가 기동 즉시 종료: DISPLAY=:0에서 "Authorization required"(실제 X는 :1 로그인 화면).
- start_carla를 xvfb-run으로 바꿔 12:18 KST 재시작(PID 873780)했으나 역시 즉시 종료.
- 직접 실행·vulkaninfo 확인: NVIDIA Vulkan ICD(libGLX_nvidia.so.0) vkCreateInstance 실패, nvidia-smi "NVML driver/library version mismatch"(library 580.196). torch CUDA는 동작하지만 UE5/Vulkan 렌더링은 드라이버 불일치로 불가.

## 판정·필요한 것
- 깊이 재수집과 뒤의 true1920은 서브2 재부팅 또는 드라이버 모듈 재로드 전에는 실행 불가. 재부팅은 공유 서버라 Lee 결정 필요(다른 사용자 작업 확인 후).
- 우리 수집 러너만 종료했고 다른 사용자 무간섭, 삭제 없음. 서브2 현재 idle.
- 선택지: (1) Lee 승인 후 서브2 재부팅 → 깊이 재수집 재개, (2) 재부팅 전까지 CARLA 불필요한 다음 항목(Q14 재실험 등)으로 건너뛰기(순서 변경이라 Lee 판단 필요), (3) 메인/서브1에서 수집(서버 배정 변경, Lee 판단 필요).
- 큐 파일 726행에 막힘 기록 append·grep 검증 완료. Space/Git 동기화 미실행.
