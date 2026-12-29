# H안 vcam768 맑음 5구역 30초 수집+재학습 설계 (2026-12-29)

Lee 승인 2026-12-29 21:52 KST: 수집+재학습으로 5개 30초 만들어줘.

## 조건
- 깊이센서 모드 어안4 RGB1920×1080 + 깊이1920×1080, 깊이만, 시맨틱 GT 금지.
- 맑음 ClearNoon 5개 다른 구역, 구역당 저장 300프레임
  (910틱, save-stride 3, skip-first 10 → 인덱스 10..907, 기존 규약 동일).
- 영상 10fps 300프레임 = 30.0초, GT|H 2분할 1024×288 H.264 yuv420p faststart.
- per-scene 재학습: vcam768 설정 그대로 (20,000스텝, 감독 768×432,
  가중치 0.5, 간격 4스텝, vcam-stride 2), 평가 프레임 겹침 100% 상한 조건 명시.
- 서브2 규칙: 시작 시 VRAM 여유 50% 이상(used≤48,943MiB) 대기,
  여유<6GB면 우리 실험만 종료. 다른 사용자(gru CARLA 4200) 방해 금지, 삭제 없음.
- 우리 CARLA는 포트 3200만 사용하고 종료 시 우리 것만 종료.

## 구역
| 런 | 맵 | 스폰 | 교통/씨앗 |
|---|---|---|---|
| clear30_town15_s0 | Town15 | 0 | 15, 반경150, seed46 |
| clear30_town10_s0 | Town10HD_Opt | 0 | 12, seed42 |
| clear30_town12_s100 | Town12 | 100 | 15, 반경150, seed44 |
| clear30_town10_s30 | Town10HD_Opt | 30 | 12, seed48 |
| clear30_town12_s5000 | Town12 | 5000 | 15, 반경150, seed61 |

## 경로
- 데이터: 서브2 /mnt/hdd/suhlee/n-lichtfeld-20261228/data_d1920_src/clear30_*
  (h_pvg_vcam2.py SRC 고정이라 같은 SRC 아래 새 런 이름 사용)
- 체크포인트/영상: /mnt/hdd/suhlee/h-drivestudio-20261229/out_clear30/
- 로그: /mnt/hdd/suhlee/h-drivestudio-20261229/logs/h_clear30.log
- 코드: code/run_clear30.sh, code/make_clear30_videos.py (서브2 code/ 해시 일치 확인)

## 주의
- 장면이 기존 97프레임보다 3배 길어 같은 20,000스텝이면 프레임당 학습량은
  줄어든다. 설정 동일성 우선으로 그대로 두고 결과에 명시한다.
- 지표는 영상 제작 중 10프레임 간격 30장 표본 SSIM/PSNR/엣지/커버리지.
