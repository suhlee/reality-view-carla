# 메인 item4 E 전용 인코더 대조 · item5 F 어댑터 대조 최종 결과

## item4 E 전용 인코더 대조
- 대표15 seed0 0.4799, seed1 0.4805, 평균 0.4802. 표시50 0.4142.
- 게이트 0.4774(기존 E 0.4674+0.01)는 숫자상 넘었지만, shuffle15 0.4813이 fusion 평균보다 높고 zero15 0.4754와 차이도 작아 입력 사용 증거 없음. 채택 근거 아님.
- 학습 gap_last100 0.0189, hinge_active 0.36으로 대조 신호는 일부 있었으나 평가 shuffle을 이기지 못함.
- 생성 512x288, 지표 768x432. native 1920 아님.
- 사진 media/contact_04_e_dedicated.jpg, 동영상 media/gt_vs_04_e_dedicated.mp4 (H.264 1024x288 yuv420p 10fps 50프레임 검증).

## item5 F 어댑터 대조
- 대표15 0.6222, 표시50 0.5859.
- F2 기준선 대표15 0.6227, 게이트 0.6330에 미달. 표시50 기준 0.5881보다도 낮음.
- 대조군 표시50: depth zero 0.5863/shuffle 0.5860, semantic zero 0.5873/shuffle 0.5860, actor zero/shuffle 0.5860, map zero 0.5826/shuffle 0.5859. fusion 0.5859가 remove/shuffle을 이기지 못해 입력 사용 증거 없음.
- 학습 gap_last200 0.14576, hinge_active 0.015로 학습 대조는 강했지만 평가 입력 사용으로 이어지지 않음. 기하 화면이 점수를 지배한 것으로 판단.
- 사진 media/contact_05_f_adapter.jpg, 동영상 media/gt_vs_05_f_adapter.mp4 (H.264 1024x288 yuv420p 10fps 50프레임 검증).

## 의견
두 실험 모두 게이트/입력 사용 증거 미달이다. 학습 중 대조 gap이 있어도 평가 remove/shuffle이 같거나 높으면 어댑터 입력이 실제로 읽힌다고 볼 수 없다.
