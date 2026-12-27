# (깊이센서) 메인 B안 핀홀 부품 비교 — ControlNet 0.4291 / T2I-Adapter 0.4087 / ControlNet-Union 실패 (2026-12-27, 메인)

## plain한 해석 먼저

B안(윤곽선만 조건으로 넣어 SDXL이 뒤에서 본 화면을 생성)의 입력을
어안4+깊이센서에서 핀홀 카메라 수집으로 바꾸고, 윤곽을 읽는 부품
3종(기존 ControlNet / T2I-Adapter / ControlNet-Union)을 같은
데이터·같은 예산으로 비교했다. **2종만 완료됐고 Union은 코드 오류로
실행 자체가 안 됐다.** 완료된 둘 중에서는 기존 ControlNet이
대표15 SSIM 0.4291로 T2I-Adapter 0.4087보다 +0.0204 높다.

어안 B안 기준 0.4283과 숫자만 보면 ControlNet 핀홀이 +0.0008
높지만, **같은 평가셋이 아니다**(핀홀은 신규 수집 train 342쌍,
평가 15쌍도 새 프레임). 그래서 "핀홀이 어안보다 낫다"는 결론은
아직 못 낸다 — 부품 간 비교(같은 데이터 안)만 유효하다.

## 조건과 방법

- 메인, 2026-12-27 05:28–09:12 KST 파이프라인
  (b-pin-pipeline.sh/.log). 종료 후 GPU 0%/563MiB, 09:16 확인 시
  실험 프로세스 없음(유휴).
- 데이터: pin8-data 신규 수집 7런, 쌍 581개
  (train 342 = Town10 맑음59+노을89, Town12 맑음97+흐림97 /
  eval Town15 76 + 비 53 / 표시 Town10 110).
  깊이 투영 방식은 평면(planar) 채택 — 정합 점수 평면 0.9697 vs
  광선(ray) 0.4094, 관측 커버리지 평균 0.4132. 시맨틱 GT 없음.
- 학습 공통: LoRA rank16, lr 2e-4, warmup100, 2epoch,
  2,736스텝(=342쌍×4조합×2), 512×288, seed0.
  손실 첫20→끝20: ControlNet 0.2112→0.0695,
  Adapter 0.2192→0.0687.
- 평가 공통: 대표15(Town15 6+비 6+train 3), 표시50 연속,
  cond-scale 0.6, 20스텝, seed0.

## 결과

| 부품 | 대표15 SSIM | PSNR | 엣지 F1 | 색상 상관 | 표시50 SSIM | 표시50 엣지 |
|---|---:|---:|---:|---:|---:|---:|
| ControlNet (기존) | **0.4291** | 16.21 | 0.3253 | 0.7298 | **0.3779** | 0.3842 |
| T2I-Adapter | 0.4087 | 15.60 | 0.2983 | 0.5836 | 0.3606 | 0.3889 |
| ControlNet-Union | 실패 | — | — | — | 실패 | — |
| (참고) 어안 B안 | 0.4283 | 15.63 | 0.3528 | 0.4821 | 0.3717 | — |

주의: 어안 B안은 train 303쌍·다른 평가 프레임이라 위 표의 핀홀
두 행과 직접 순위 비교 불가(진단용 참고값).

## Union 실패 원인 (미해결)

09:11 캐시 단계에서
`TypeError: ControlNetUnionModel.forward() got an unexpected
keyword argument 'control_mode'` — 설치된 diffusers 버전의 Union
모델이 control_mode 인자를 받지 않는다. 이후 train/eval/disp는
캐시·체크포인트 부재로 연쇄 실패(exit=1), 파이프라인은 09:12
종료. 부품 성능 판정이 아니라 배선 오류이므로, 인자 전달 방식을
버전에 맞게 고쳐 Union 팔만 재실행해야 부품 비교가 완성된다.

## 됐고/안됐고/보완/최종 의견

- 됐음: 핀홀 수집→윤곽 데이터셋→2부품 학습·평가까지 같은 예산
  쌍비교 완료. ControlNet이 Adapter보다 대표15 +0.0204,
  표시50 +0.0173 우세. Adapter는 표시50 엣지 F1만 0.3889로
  근소 우세(0.3842)이나 SSIM·PSNR·색상 전부 뒤진다.
  사진으로도 Adapter는 자차를 두 대로 복제하는 행이 잦고
  (contact sheet 6행 중 4행), ControlNet은 한 대로 유지된다.
- 안됐음: Union 미실행. 또 어안 대비 우열은 평가셋이 달라
  판정 불가 — 핀홀 입력 자체의 이득은 아직 증명 안 됐다.
- 보완: ① Union 배선 수정 후 동일 예산 재실행(캐시+학습+평가
  약 1.5시간) ② 어안 B안과 같은 평가 프레임으로 맞춘 비교
  ③ 그 다음 큐 C안 핀홀, C안 조건 강화(c_rich 코드만 작성,
  미실행), F안 마무리, G안.
- 최종: 부품은 기존 ControlNet 유지가 현재 근거로 맞다.
  Adapter 교체 근거 없음. Union은 판정 보류(실패 아님, 미실행).

## 기록

- 사진 contact_sheet.jpg (열 GT|BEV윤곽입력|ControlNet|Adapter,
  대표15 중 6행), 영상 gt_vs_bpin_{controlnet,adapter}.mp4
  (GT|결과 2분할 표시50, h264/yuv420p/faststart, 1024×288 5fps 10초)
- 서버 산출물 b-pin-{dataset,train-controlnet,train-adapter,
  eval-controlnet,eval-adapter,eval-*-disp50,media},
  b_pin_components.py, pin_collect.py, pin_b_dataset.py,
  pin_geom.py, b_pin_media.py, b-pin-pipeline.sh/.log

## Union 재평가 완료 (2026-12-27 13:44–14:41 KST, 메인)

plain 해석: Union(여러 조건 종류를 한 부품으로 받는 ControlNet 변형)은
기존 ControlNet보다 나빴다. 대표15 SSIM **0.3976**으로 ControlNet
0.4291보다 **−0.0315**, T2I-Adapter 0.4087보다도 −0.0111 낮다.
표시50도 0.3558로 ControlNet 0.3779보다 −0.0221 낮다.
부품 교체 근거 없음, 기존 ControlNet 유지가 확정됐다.

| 부품 | 대표15 SSIM | PSNR | 엣지 F1 | 색상 상관 | 표시50 SSIM | 표시50 엣지 |
|---|---:|---:|---:|---:|---:|---:|
| ControlNet (기존) | **0.4291** | 16.21 | 0.3253 | 0.7298 | **0.3779** | 0.3842 |
| T2I-Adapter | 0.4087 | 15.60 | 0.2983 | 0.5836 | 0.3606 | 0.3889 |
| ControlNet-Union | 0.3976 | 15.91 | 0.3539 | 0.7021 | 0.3558 | 0.3972 |

- 같은 데이터(train 342쌍)·같은 예산(2,736스텝, LoRA rank16 lr2e-4)·
  같은 평가(대표15/표시50, cond0.6, seed0, 20스텝). Union 학습은
  10:30–11:28 완료(loss 0.2254→0.0698), 평가는 장치 오류 수정 후
  13:44–14:41 재실행해 eval/disp/media 모두 exit=0.
- 사진으로도 Union은 자차 한 대는 유지하지만(Adapter의 복제 없음)
  도로 폭·차선 배치가 정답과 더 어긋나고, 엣지 F1만 셋 중 가장
  높다(선은 또렷한데 위치가 틀린 형태).
- 장치 오류 원인과 수정: sequential CPU offload에서 Union의
  transformer_layes 안 MultiheadAttention이 out_proj 서브모듈을
  직접 호출하지 않아 그 가중치가 meta 장치에 남았다
  (`Tensor on device meta is not on the expected device cuda:0`).
  model CPU offload는 controlnet+unet 동시 상주로 8GiB에서 OOM.
  수정은 sequential offload 후 작은(320차원) transformer 층과
  task_embedding만 저장 가중치로 복원해 GPU에 고정하는 방식
  (`b_pin_components.py` cmd_eval union 분기).
- 미디어: contact_sheet_union.jpg (GT|BEV윤곽|ControlNet|Adapter|
  Union, 6행), gt_vs_bpin_union.mp4 (GT|Union 2분할 표시50,
  h264 1024×288 5fps 50프레임), union_summary.json.
- 최종 의견: B안 핀홀 부품 비교는 ControlNet 유지로 종결.
  Union·Adapter 모두 교체 근거 없음. 남은 B안 보완은 색 조건
  (별도 실험)과 어안 동일 평가셋 비교뿐이다.
