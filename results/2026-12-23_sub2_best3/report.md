# 서브2 최고안 3가지 복사·재실행 (2026-12-23)

## 한 줄 결론
서브2(sub2, RTX PRO 6000 Blackwell 97.9GB)에서 최고안 3가지를
전부 재실행했다. ① DA3+가우시안 헤드는 메인 0.6041을 **정확히
재현**(0.6041), ③ π³+SDXL은 0.5916(메인 0.5918, -0.0002),
② VGGT+SDXL은 0.5919(메인 0.5935, -0.0016)였다. 순위는 그대로다.

평가 조건은 메인과 동일: town10_day 표시 50프레임, 키프레임 26장,
자차 분리 합성(추출 Model3 에셋), slerp2 보간 + ema 평활
(①② ema0.5, ③ ema0.35). SSIM은 표시 50프레임 평균, 높을수록 좋다.

## 결과 표

| 최고안 | 메인 SSIM | 서브2 SSIM | 차이 | 엣지 F1 (메인→서브2) | 커버리지 (메인→서브2) |
|---|---|---|---|---|---|
| ① #2 DA3+3DGS 가우시안 헤드 (head_exp2400_amp025_reg003) | 0.6041 | **0.6041** | 0.0000 | 0.1184→0.1184 | 0.9041→0.9047 |
| ② #6 VGGT+Fisheye3R+SDXL dil15 | 0.5935 | **0.5919** | -0.0016 | 0.1075→0.1107 | 0.8533→0.8381 |
| ③ #12 π³+Fisheye3R+SDXL dil31 | 0.5918 | **0.5916** | -0.0002 | 0.1029→0.1022 | 0.8603→0.8604 |

베이스/증분 분해:
- ① 규칙 3DGS 0.5904(메인 0.5903) → 헤드 증분 +0.0137(메인 +0.0138).
  저장 가중치 평가 재실행이며 재학습이 아니다. DINO PCA는
  town15_clear 0,25,…,500 프레임(메인과 같은 20장 존재분)에서 맞춤.
- ② 베이스(#4) 0.5914(메인 재수집 0.5922) → SDXL 증분 +0.0005
  (메인 +0.0013). 빈곳 비율이 11.69%로 메인 9.78%보다 커서
  커버리지가 낮다. VGGT 깊이/신뢰도 순위가 환경(torch 2.11 vs
  메인 2.15, Blackwell vs Ampere)에서 조금 달라진 것으로 보인다.
  관측 영역 변형률 0.0% 가드레일 통과.
- ③ 베이스(#10) 0.5896(메인 0.5897) → SDXL 증분 +0.0020
  (메인 +0.0021). 빈곳 7.98%(메인 7.99%). 관측 변형률 0.0%.

속도(다른 사용자 GPU 경합 중 측정이라 참고값):
- ① 렌더 중앙값 70.4ms/키(메인 151.3ms), 수집(DA3 깊이+DINO
  특징) 평균 1562ms/키에는 컴파일·경합이 섞여 있어 속도 판정 불가.
- ② SDXL 복구 중앙값 7664ms/키(메인 10338ms).
- ③ SDXL 복구 중앙값 6884ms/키(메인 10342ms).
- ②③ 수집 단계는 각 47초/44초로 끝났다.

## 복사·셋업 기록
- 경로: 메인(main) → Mac 경유 tar 스트림 → 서브2(sub2).
  메인↔서브2 직접 SSH 인증이 없어 Mac 경유가 유일한 경로였고,
  합산 약 4.5MB/s로 총 약 19GB 복사에 16:37~18:04 KST가 걸렸다.
- 복사한 것: town10_day 프레임 0~118, town15_clear PCA용 21개
  지점(20장 존재), DA3-BASE, DINOv2 vits14, 가우시안 헤드 가중치,
  VGGT/π³ 모델+미세조정 토큰+Fisheye3R 코드, SDXL base,
  ControlNet canny, 메인 *.py 전체(197개; GitHub 클론 129개에는
  geo_gaussian_ceiling.py 등이 빠져 있었다), 추출 Model3 에셋
  meshes/materials/textures 226MB(로컬 개인 연구용, GitHub 제외 유지).
- 해시 대조(메인=서브2 일치): DA3, DINOv2, 헤드, VGGT/π³ 토큰,
  VGGT model.pt, π³ model.safetensors, SDXL unet, ControlNet.
- 패키지: 서브2 venv10(torch 2.11.0+cu128)에 depth-anything-3
  0.1.1, diffusers 0.43.0, transformers 5.27.1, accelerate, einops,
  omegaconf, hydra-core, safetensors, uniception 0.1.7, addict, peft,
  numpy 1.26.4, opencv-headless 4.11 설치. gsplat 1.5.3 기존.
- HF 직접 다운로드는 서브2에서 인증서 검증 실패로 막혀 쓰지 않았다
  (검증 우회하지 않음).

## 함정: 자차 에셋 누락 시 -0.012
첫 실행에서는 추출 Model3 에셋이 없어 절차적 자차로 폴백됐고,
세 실험 모두 SSIM이 약 -0.010~-0.013, 엣지가 크게 낮게 나왔다
(① 0.5918, ② 0.5803, ③ 0.5815). 에셋 복사 후 재평가에서
위 표대로 회복됐다. 서브2에서 Reality View를 돌릴 때는
~/carla-work/model3-extract 존재를 먼저 확인할 것.

## 서버 상태
- 시작 시점(16:35 KST) VRAM 사용 23.8/97.9GB, 여유 75%로
  Lee 규칙(VRAM 50% 이상 여유면 사용 가능) 충족. 실행 중 다른
  사용자 사용량이 오르내렸고(한때 여유 27%까지 하락, 그때는
  복사만 진행), 재실행 시작 시점마다 여유 70% 이상을 확인했다.
- 디스크: 시작 78GB 여유 → 도중 다른 사용자 정리로 364GB까지
  늘었고, 종료 시점 346GB 여유. carla-work 총 29GB.
- 종료 시점(18:19 KST) 우리 프로세스 없음. CARLA 미실행.

## 미디어
- 서브2: ~/carla-work/sub2-best1-out/{contact_sheet.jpg,
  gt_vs_head_best.mp4, summary.json},
  ~/carla-work/geo-vggt-sdxl-mask-out/{contact_sheet.jpg,
  gt_vs_vggt_sdxl_best.mp4, summary.json},
  ~/carla-work/geo-pi3-sdxl-mask-out/{contact_sheet.jpg,
  gt_vs_pi3_sdxl_best.mp4, summary.json}
- 워크스페이스: results/2026-12-23_sub2_best3/{best1,best2,best3}_contact.jpg,
  rerun_best1.py, report.md
- 사진 판단: ① 옆 SUV 번짐은 메인과 동일하게 남는다. 자차는
  추출 모델로 또렷하다.

## 판단
- 서브2는 최고안 3가지 재실행이 가능한 상태가 됐다. 이후 실험을
  서브2로 옮길 때 복사 비용은 이미 지불됐다.
- ②의 -0.0016은 빈곳 증가가 원인으로 보이며, 순위·결론을 바꿀
  크기가 아니다. SDXL 증분이 게이트(+0.01)에 못 미친다는 기존
  결론도 그대로다.
- 속도 우위는 경합 때문에 확정할 수 없다. 경합 없는 시간에
  ① 수집/렌더만 다시 재면 서브2 속도 판정이 가능하다.
