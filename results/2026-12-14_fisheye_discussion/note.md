# 2026-12-14 저녁 어안 카메라 논의 기록

## 수집 이미지 확인
- 서버 ~/carla-work/collect-test/frame_000002의 GT + 어안 근사 4카메라(앞·뒤·좌·우) 콘택트 시트를 가져와 Lee에게 보여줌. 이미지: carla-cameras-2026-12-14.jpg (이 폴더)
- GT는 정상적인 3인칭 화면. 어안 근사 4카메라는 왜곡이 매우 심함: 지평선이 뒤집히고 건물·하늘이 아래쪽에 늘어짐.
- meta: frame 71, 차량 위치 x=-64.64 y=24.47 z=0.48, 정지 상태(스폰 직후), front/rear pitch -10°, left/right pitch -15°, GT 뒤 8m·높이 5m pitch -25°.

## 왜곡 원인 진단
- 일반 RGB 카메라(sensor.camera.rgb)는 핀홀 방식이라 fov 190도는 기하학적으로 성립하지 않음.
- lens_circle_multiplier 기본값 0(꺼짐)을 1.0으로 켜면서 lens_k=-1.0을 쓴 조합이라 지평선이 뒤집힘.
- 계수만 조정할 문제가 아님. 진단 문서: ~/workspace/proactivity/fisheye-diagnosis/fisheye-diagnosis-2026-12-14.md

## 핀홀 광각 vs 큐브맵 재투영 논의
- 핀홀 광각 120~140도: 빠르지만 190도 어안과 형태가 다르고 근거리 사각 트레이드오프 존재.
- 큐브맵 재투영: 카메라 위치에서 6방향(앞·뒤·좌·우·위·아래) 핀홀 90°로 찍어 등거리 어안 수식으로 재투영. rig.yaml·bev.py 수식과 일치. 단점은 카메라당 6회 렌더링으로 수집이 느려짐.
- 합성 프로토타입 검증: 직접 어안 렌더링과 비교 평균 픽셀 차이 2.68, 차이 8 이하 93.68%. 예제 이미지: cubemap_to_fisheye.png (이 폴더)
- Lee 결정: 카메라 방식은 실험을 더 해보고 정함. 내일(2026-12-15) 같은 장면으로 비교.

## CARLA 어안 공식 지원 확인
- Lee 정보: 0.9.10(UE4)에서는 fisheye 지원, 0.10.0(UE5)에서는 미지원, 1.0에서는 공식 지원·사용 중.
- 공식 문서 확인: 지금 설치된 0.9.16에도 공식 wide-angle/fisheye 블루프린트 sensor.camera.rgb.wide_angle_lens (depth/semantic/instance 변형 포함)가 있고 perspective/stereographic/equidistant/equisolid/orthographic 투영과 Kannala-Brandt(OpenCV 호환)를 지원함.
- 즉 왜곡의 본질은 공식 어안 카메라를 쓰지 않고 일반 RGB에 FOV 190+렌즈 왜곡을 억지로 적용한 것.
- CARLA 1.0은 2026-11-17 출시, UE5.8, fisheye 카메라와 ray-traced lens 카메라(sensor.camera.rt_lens, Kannala-Brandt 등) 공식 지원.
- 내일 비교 순서 갱신: (1) 0.9.16 공식 wide_angle_lens 어안 1순위, (2) 핀홀 광각 120~140도, (3) 큐브맵 재투영. 공식 어안이 제대로 나오면 큐브맵 재투영은 불필요할 가능성 큼. 1.0 업그레이드 여부는 비교 후 Lee 결정, 아직 설치하지 않음.

## 서버 RAM 활용 논의
- 서버 RAM 184GiB, VRAM 8GiB(RTX 3070 Ti). 렌더링 품질은 VRAM 병목이라 RAM으로 직접 대체 불가.
- RAM 활용처: 수집 프레임 버퍼링(1280x720 약 2.7MB/장, 5카메라 20FPS 초당 약 270MB), 전처리(재투영·BEV·증강), 데이터 캐싱.
- 내일 비교 실험 때 수집 속도도 함께 측정 예정.
