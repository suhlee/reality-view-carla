# Y안 본선 결과 (서브2, 2027-01-02 22:10~23:10 KST)

ControlNet식 additive dual branch. 어안 raw 토큰 + 출력 정렬 geometry, multi-scale additive dense residual 공간 채널 vs cross-attention vs FiLM 동일 인코더 대조, 층 ON/OFF, injection cap 0.05/0.15/0.30, 6팔×500스텝. 관측 고정, 구멍+경계만, 자차 분리, harmonic/feather 제거(runner 표기; eval 표 feather48 표기 불일치 기록). 768×432 cache, native 1920 아님. 진단3종 서브2 정렬 캐시 없어 BLOCKED, Y 진단 팔 서브1 유지.

| 팔 | 대표15 | 표시50 | hole PSNR(대표15) |
|---|---|---|---|
| additive_cap005_on | 0.6628 | 0.6439 | 18.7661 |
| additive_on (cap0.15) | 0.6626 | 0.6436 | 18.7794 |
| additive_cap030_on | 0.6623 | 0.6431 | 18.7624 |
| crossattn_on | 0.6601 | 0.6465 | 18.9505 |
| film_on | 0.6601 | 0.6433 | 18.8585 |
| additive_off | 0.6572 | 0.6453 | 18.6761 |
| 입력 | 0.6788 | 0.6891 | 18.51 |

게이트 대표15 0.6888 전 팔 미달, 입력보다 낮음. 증거: fusion이 all_remove보다 +0.026~0.027 높으나 all_shuffle과 동률(+0.0002 이내), remove_memory(0.6666~0.6668)가 fusion보다 높아 입력 증거 없음. cap 축 평탄(0.05~0.30 차이 0.0005), additive가 crossattn/FiLM보다 대표15 +0.0025이나 표시50은 crossattn 최고.

왜: 공간 채널로 바꿔도 조건 내용이 장면 구조를 실어 나르지 못함. shuffle해도 같은 점수라 생성기가 평균 구멍 채움으로 수렴. raw dense가 관측 base RGB 구멍 zeroing이라 어안 원본 정보가 구멍 안에 없음.

필요한 것: 진단3종 실차 가정 팔(서브1 Y 진단 팔), perturbation 편집 검증, 구멍 L1 중심 판정. 의견: Y 본선 단독은 접고 진단 팔 결과로 판단.

미디어: media/contact_y_additive_cap005_on.jpg, media/gt_vs_y_additive_cap005_on.mp4 (H.264 1024×288 yuv420p 10fps 50프레임 검증, 원본 크기 일치).

## U 재실험 본선 시작 (서브2, 2027-01-02 23:24:48 KST)
러너 PID 1726138, prev_on 학습 PID 1726152 step25 실측. 4팔(prev_on/prev_off/prev_cap005_on/prev_cap030_on)×500스텝, 출력 ~/suhlee/u-prev-20270102. 진단3종 BLOCKED.
