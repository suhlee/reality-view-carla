# O2와 O2 FLUX 병렬 차이 그림 (2027-01-01)

- O2는 대안 이름: O 기하 화면을 마지막 2D 픽셀 단계에서 생성으로 보정, ego 따로 합성. 최고 Q14 semlane 대표15 0.6864, 게이트 미달.
- O2 FLUX 병렬은 같은 O2의 구현 방식: raw+geometry 병렬 인코더 → Spatial Adapter → FLUX.1 schnell 층 주입(ON/OFF 비교). 서브2 학습 중, 점수 아직 없음, 768 캐시.
- 그림: o2_vs_o2_flux_parallel.png
