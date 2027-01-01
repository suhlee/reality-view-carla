# SSIM·PSNR 의미 그림 (2027-01-01)

- SSIM(Structural Similarity, 구조 유사도): 밝기·대비·구조(윤곽·패턴)를 동네 단위로 비교. 보통 0~1, 1에 가까울수록 닮음. 흐려지면 떨어짐.
- PSNR(Peak Signal-to-Noise Ratio, 최대 신호 대 잡음비): 같은 위치 픽셀 차이의 MSE를 dB로 변환. 높을수록 픽셀 오차 적음. 위치 밀림에 민감하고, 흐릿한 평균색이 오히려 높을 수 있음.
- 판정: SSIM 게이트 Δ+0.01 + 엣지 유지 80% + 사진 확인, PSNR은 보조 기록. 그림은 개념 예시이며 실측 점수가 아님.

파일: ssim_psnr_diagram.png
