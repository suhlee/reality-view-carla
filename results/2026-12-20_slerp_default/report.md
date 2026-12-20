# slerp2+ema05 기본 확정 (2026-12-20, Lee 결정)

## 결정

영상 표시 기본 경로를 **slerp2+ema05로 확정**한다. 렌더는
표시 프레임의 절반(키프레임 2장 간격, 표시 10fps 중 5Hz)만
하고, 중간 프레임은 키프레임 렌더를 깊이 버퍼로 3D 점으로
되돌려 다음 키프레임 쪽으로 SLERP(Spherical Linear
Interpolation, 구면 선형 보간: 3D 회전을 일정한 각속도로
부드럽게 잇는 방식) 보간한 중간 자세 시점으로 전방 투영해
만든다. 표시 열 전체에는 ema05(현재 50% + 이전 출력 50%)
시간 평활을 얹는다.

**0.2초 지연이 전제다.** 다음 키프레임 자세를 알아야 중간
자세를 만들 수 있어, 표시 10fps 기준 키프레임 간격
2프레임만큼 표시가 늦어진다. Lee가 이 지연을 포함해
기본값 확정을 결정했다.

근거 (SLERP 자세 보간 실험, 고속 84.1km/h·급회전 요레이트
24.7도/s·18.1도/s 각 50장): slerp2+ema05는 렌더 절반으로
매 프레임 ema05와 SSIM(이미지 유사도, 정답 화면과의 전체
유사도 0~1, 높을수록 좋음) 동급이었다(급회전
0.5044/0.5381 vs 0.5057/0.5385, 고속 0.4978 vs 0.4902로
오히려 높음). 급회전 히치(프레임 간 변화 최대/중앙값)는
중간 프레임 반복 1.98/1.76에서 slerp2 1.33/1.30으로
내려갔다.

## 코드 반영

- `geo_slerp.DEFAULT_DISPLAY_MODE = "slerp2_ema05"`가 기본값의
  단일 출처다. `DISPLAY_DELAY_S = 0.2`(표시 10fps 기준),
  `RENDER_FRACTION = 0.5`, `display_mode_choice()`가
  인자 > `VIDEO_DISPLAY_MODE` 환경변수 > 기본값 순으로 확정한다.
  `slerp2_ema05_sequence()`가 기본 표시 열 진입점이다.
- 최신 영상 파이프라인 `geo_video.py`가 기본으로 이 경로를
  탄다. 키프레임(짝수 표시 프레임과 마지막)만 DA3 수집·
  렌더하고, 중간 프레임은 렌더 없이 SLERP 전방 워핑으로
  만든다. summary에 `display_mode`/`render_fraction`/
  `display_delay_s`/`keyframe_step`과 구간별
  `keyframes_rendered`를 기록한다.
- `geo_nosem.render(return_zbuf=True)`로 키프레임 깊이
  버퍼를 받아 워핑에 쓴다. 기본 반환 형태는 불변이다.
- 매 프레임 렌더하는 기존 경로는
  `--display-mode every_frame`으로 비교용 유지한다. 그때만
  `--smooth`/`VIDEO_SMOOTHING`으로 평활을 바꿀 수 있고,
  slerp2_ema05 경로에서 ema05가 아닌 평활을 지정하면
  오류로 막는다.
- 순환 임포트 해소를 위해 `label_frame`을 `geo_flicker`로
  옮기고 `geo_video`가 재수출한다. 기존 임포트 경로는
  그대로 동작한다.
- 과거 실험 스크립트의 명시적 변형 비교는 재현성을 위해
  그대로 뒀다. 단 `geo_video.py` 기본 재실행 수치는 이제
  slerp2_ema05 기준이다.

## 검증

- 단위 테스트: test_geo_slerp 8/8(기본값·지연·키프레임
  비율·키프레임만으로 표시 열 구성 검사 추가),
  test_geo_video 4/4, test_geo_flicker 8/8(fixture 2건 제외),
  test_geo_nosem 10/10 로컬 통과.
- 서버 동기화: 변경 8개 파일 md5 일치, 서버(venv-da3)에서
  test_geo_slerp 8/8 통과와
  `DEFAULT_DISPLAY_MODE=slerp2_ema05` 확인. CARLA 미실행,
  GPU 0%/295MiB, 디스크 여유 51G, 삭제 없음.
- 재렌더 검증은 하지 않았다. slerp2+ema05 표시 열 자체는
  SLERP 실험에서 같은 3구간으로 이미 측정됐고, 이번 변경은
  그 경로를 영상 기본 경로에 연결한 것이다.

## 미검증

- 실제 표시 주기(60Hz 등)에서의 서브프레임 수와 지연 체감
- 자세 추정 오차 하의 보간, 야간·비 구간
- 전방 워핑 구멍 축소(고속 구멍 약 51%, 스플랫 반경)
- UV 아틀라스·영속 텍스처와의 결합

## 다음 후보

1. UV 아틀라스·영속 텍스처 실험 (Lee 포함 지시)
2. ego 야간 밝기 조정
