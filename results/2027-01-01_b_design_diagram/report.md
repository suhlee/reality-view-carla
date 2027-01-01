# B안 설계 그림

- 원래 B안: 어안 4장 + 깊이 센서를 위에서 본 지도(BEV)로 투영하고 윤곽선 그림 1~3채널로 렌더해 ControlNet이 읽고 SDXL이 뒤쪽 화면을 생성한다. 대표15 0.4283, 정보가 얇아 종료됐다.
- 지금 큐의 B 병렬 재실험: raw(원본 어안 RGB DINOv2+CNN 전용 인코더) + geometry(출력 화면 정렬 깊이 투영 base RGB+관측/구멍 마스크, xy 임베딩·LayerNorm·토큰 centering) 두 branch를 Spatial Adapter로 융합한다.
- 어댑터 전달 원칙: patch xy, camera ray, 카메라 위치·yaw sin/cos, 시간·modality 임베딩, branch dropout, far-shuffle, hidden 대비 주입 RMS 기록, 본학습 전 cosine·branch gradient·attention entropy·8장면 overfit 진단.
- geometry 진단 통과 조합: base RGB 포함 + xy 임베딩 + LayerNorm + 토큰 centering + far-scene InfoNCE 0.5만, aux 복원 손실 없음.
- 생성은 주변만 하고 ego 차는 Model3 모델로 따로 렌더링해 합성한다. 층 주입 ON/OFF 두 팔을 모두 실험한다.
- 판정: fusion > remove 이고 fusion > far-shuffle 일 때만 입력 사용 증거로 인정한다.
