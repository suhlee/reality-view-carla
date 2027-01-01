# X안 설계 — 기하 먼저, 카메라는 마지막 화면 노이즈로

- Lee 지시: 2027-01-01 08:45 KST. 카메라 이미지를 처음 입력단에 쓰지 않고 기하를 먼저 쓰며, 카메라 이미지는 마지막 생성 화면에 노이즈 섞어 생성기에 넣는 안을 X안으로 해보자고 했다.
- 구조: 깊이 센서·카메라 자세/ray·관측/구멍 마스크 → 출력 화면 정렬 기하 투영 latent 인코더(xy 임베딩·LayerNorm·토큰 centering) → Spatial Adapter(patch xy·camera ray·ego pose·yaw sin/cos·시간·modality) → 생성기 층 주입 ON/OFF 두 팔 모두 실험.
- 카메라 이미지 raw branch는 처음 입력단에 없음. 마지막 생성 화면은 ego-motion warp 정렬 후 노이즈를 섞어 생성기 시작점/힌트로만 넣고 어댑터에는 넣지 않음.
- 생성은 주변만, ego 차는 Model3 모델로 따로 렌더링해 합성.
- 학습 압력: far-scene InfoNCE 0.5만, geometry aux 복원 손실 없음. 단, 서브1 진단 통과 조합은 base RGB 포함 조건이었으므로 X안(base RGB 제외)에서는 본학습 전 cosine·branch gradient·attention entropy·8장면 overfit 진단을 재측정해야 함.
- 대조군: geometry remove/far-shuffle, prev remove/shuffle/nowarp, sigma 축, 층 주입 on/off. fusion > remove 이고 fusion > far-shuffle 일 때만 입력 사용 증거로 인정.
- 그림: x_design_diagram.png

## X안 정의 확정 (Lee, 2027-01-01 08:52 KST)

- X안은 **깊이(depth), 기하(geometry), 시간(time), 진단(diagnostic) 정보를 최대한 다 쓰고, 어안 RGB 비중은 꽤 낮추는 안**이다.
- 카메라를 처음 입력단에서 강하게 쓰는 기존 방식과 반대로, 앞단 정보 비중을 깊이·기하·시간·진단 쪽으로 최대한 몰아준다. 카메라를 안 쓰는 데서 착안했고, 완전히 빼지 않더라도 비중을 매우 낮추는 것이 핵심이다.
- 앞단에 최대한 넣을 정보: 깊이 센서 값과 거리, 출력 화면 정렬 기하 투영 latent, 관측/구멍 마스크, patch xy, camera ray, 카메라 위치/자세(ego pose, yaw sin/cos), 시간 정보, modality 임베딩, 본학습 전 진단값(correct vs far-shuffle cosine, branch gradient, attention entropy, 8장면 overfit probe, hidden 대비 주입 RMS 비율).
- 어안 RGB는 처음 입력단 raw branch 비중을 꽤 낮춘다. 색·질감은 마지막 생성 화면을 ego-motion warp 정렬 후 노이즈 섞어 생성기 시작점/힌트로 넣는 경로가 주로 담당하고, 이전 화면은 어댑터에 넣지 않는다.
- 진단 정보(semantic/map/waypoint/instance/actor box 등)는 최대한 활용하되, 기존 원칙대로 진단 팔에서만 쓰고 본선 채택 증거로 삼지 않는다. 진단 팔과 본선 팔을 분리해 기록한다.
- 생성은 주변만 하고 ego 차는 Model3 모델로 따로 렌더링해 합성한다. 생성 실험마다 층 주입 ON/OFF 두 팔을 모두 실험한다.
- 학습 압력: far-scene InfoNCE 0.5만, geometry aux 복원 손실 없음. X안은 어안 RGB 비중을 낮추므로 서브1 진단 통과 조합(base RGB 포함)을 그대로 가정하지 말고, 본학습 전 진단을 X 조건에서 재측정한다.
- 입력 사용 증거 기준: fusion > remove 이고 fusion > far-shuffle 일 때만 인정한다. 대조군은 geometry/diagnostic remove·far-shuffle, prev remove/shuffle/nowarp, sigma 축, 층 주입 on/off, 어안 RGB 비중 축(0 / 낮음 / 기존 비중)을 포함한다.

## 시간·진단 정보도 입력으로 (Lee, 2027-01-01 08:53 KST)

- Lee는 시간과 진단도 입력으로 넣자고 지시했다. X안에서는 시간 정보와 진단 정보를 단순 기록값이 아니라 실제 입력으로 넣는다.
- 시간 입력: 프레임 시간, 시간 간격, ego-motion/pose 변화처럼 현재 화면이 이전 화면에서 얼마나 이동했는지를 알려주는 정보를 앞단 토큰과 어댑터에 넣는다.
- 진단 입력: semantic/map/waypoint/instance/actor box 등 진단 정보를 전용 인코더를 거쳐 입력으로 넣는다. 단, 진단 입력은 진단 팔에서만 쓰고 본선 채택 증거로 삼지 않으며, 본선 팔과 분리해 기록한다.
- 본학습 전 진단값(correct vs far-shuffle cosine, branch gradient, attention entropy, 8장면 overfit probe, hidden 대비 주입 RMS 비율)은 입력 사용 여부를 판정하는 측정값으로 계속 기록한다.
- 대조군은 시간 remove/far-shuffle, 진단 remove/far-shuffle을 포함하고, fusion > remove 이고 fusion > far-shuffle 일 때만 시간·진단 입력 사용 증거로 인정한다.

- 그림 업데이트 (2027-01-01 08:53 KST 지시 반영): 시간 입력(프레임 시간·Δt·ego-motion/pose 변화·시간 임베딩 토큰)과 진단 입력(semantic/map/waypoint/instance/actor box, 전용 인코더, 진단 팔에서만 사용)을 실제 입력 상자로 그림에 추가했고, 어안 RGB는 낮은 비중(0/낮음/기존 축 비교)으로 표시했다. 대조군에 시간·진단 remove/far-shuffle을 포함했다.

- 그림 정정 (2027-01-01 08:55 KST Lee 지시): 어안 RGB도 비중이 낮더라도 전용 인코더(DINOv2 + RGB CNN)를 거쳐 입력한다. 그림에서 어안 RGB 화살표가 Spatial Adapter로 바로 가던 것을 전용 인코더 상자를 거치도록 고쳤고, 대조군에 어안 RGB remove/far-shuffle을 추가했다.
