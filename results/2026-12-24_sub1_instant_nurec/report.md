# 서브1 Instant NuRec 재설치 + 바뀐 카메라 세팅 실험 (2026-12-24 23:04 KST 지시)

## 결론 먼저
- 서브1에 Instant NuRec 저장소 클론까지는 했다(서브2와 같은 커밋 20a3678, 31MB).
  그러나 클론 결과가 실행 위험 검사(execution-risk check)에 걸려, 설치(uv 환경 구성)와
  `run_inference.py --help` 실행을 승인 없이 진행하지 않고 멈췄다.
  **Lee가 명시적으로 "그래도 진행해"라고 승인하면 그때 설치부터 재개한다.**
- 동시에 GPU도 막혀 있다: jk 작업이 VRAM 52,218MiB, 사용률 90~100%.
  Lee의 서브1 규칙(jk 우선, GPU 겹쳐 돌리지 않기)에 따라 수집/추론은 시작하지 않았다.
- 승인·GPU 중 하나만 풀려도 안 되고, 둘 다 풀려야 실험이 돈다.

## 실측 (서브1, 2026-12-24 23:05 KST, Mac SSH su_tesla 경유)
- hostname sub1, 계정 suhlee. Desktop Commander는 오프라인, SSH는 됨.
- GPU RTX PRO 6000 Blackwell 97,887MiB 중 52,411MiB 사용, 사용률 94%→90%.
  사용 프로세스는 jk의 python 하나(52,218MiB). VRAM 여유는 약 45GB로 추론 요구
  30GB를 넘지만, 사용률이 높아 Lee 규칙상 시작 조건이 아니다.
- CPU 32스레드, RAM 59GiB(available 14GiB), load 3.86.
- 디스크 1.8T 중 여유 277~278GB. `~/carla-work` 48GB. 삭제한 것 없음.
- CARLA 1.0 있음(`~/carla-1.0/Carla-1.0-Linux-Shipping`), venv10 Python 3.12.16.
  시스템 Python 3.14.8, uv는 `~/.local/bin/uv`에 이미 있음.

## 한 것
1. `~/carla-work/instant-nurec` 클론 완료. HEAD 20a3678로 서브2 설치본과 동일 커밋.
   여기서 실행 위험 검사가 걸려 이후 단계(패키지 설치, 코드 실행, import)는 중단.
2. 우리 준비물을 서브1 `~/carla-work/nurec-prep/`로 복사하고 해시 일치 확인:
   - `collect_nurec.py` (바뀐 카메라 5대 수집, sha256 f2983395…)
   - `probe_ncore_api.py` (57e68af4…), `rectify_ftheta.py` (f09fa424…)
   - 서브1에서 `py_compile` 통과(PY_COMPILE_OK). 실행은 안 함.

## 카메라 세팅 (Lee 승인안 그대로)
- 기본 3대: front_wide_120fov(0°) + cross_left_120fov(-66°) + cross_right_120fov(+66°),
  각 504x280, 카메라당 18프레임, 0.5초 간격.
- 수집은 후방 좌/우 70° 2대를 더한 5대라 같은 데이터로 3대 팔/5대 팔 모두 가능.
- 깊이/라이다 입력 채널 없음. 같은 자세 depth_fisheye는 감독/후처리/평가용으로만 수집.
- GT 관전(뒤 8m 위 5m)은 평가 전용.

## 무엇이 안 됐고 왜
1. **설치 미완**: 저장소 내용이 실행 위험 검사에 걸렸다. 서브2에서 같은 커밋을
   설치·실행한 전례가 있어도, 검사 결과를 임의로 예외 처리하지 않는다.
   Lee의 명시 승인이 필요하다.
2. **수집/추론 미실행**: jk GPU 사용률 90~100%. VRAM 여유만으로 시작하면
   jk 작업을 방해하고 측정값도 오염된다.
3. **변환기 미완**: CARLA→NCore V4 변환기는 설치된 ncore API를 실측(probe)한 뒤
   써야 하는데, 그 probe 실행 자체가 설치 승인 뒤에 있다. 또 새 리그의
   equidistant 504x280/fov120 캘리브레이션(f 값, 주점)은 수집본으로 검증해야 하며,
   기존 rectify_ftheta.py는 옛 어안190/1280x720용이라 그대로 못 쓴다.

## 다음 순서 (승인 + GPU 비면)
1. uv로 Python 3.11 격리 환경 설치, `run_inference.py --help` 검증.
2. GPU 사용률 0% 근처 + 다른 사용자 작업 없음 재확인.
3. `collect_nurec.py`로 town10 클립 수집(5대+깊이+GT), CARLA 종료 확인.
4. probe로 ncore writer API 실측 → CARLA→NCore V4 변환기(FTheta, 좌표 변환 검증).
5. pa-multiview 3대 zero-shot → PLY를 GT 시점 자체 렌더, SSIM/엣지/커버리지,
   기준 0.6061 비교. 이어서 5대 팔.
6. (깊이센서) Space 기록(사진+GT|결과 영상). 커밋 브랜치 후보는
   `sub1-depth-camera`를 제안한다. main/sub2-depth-camera에 섞지 않는다.

## 최종 의견
서브1은 사양(97.9GB)·디스크(277GB 여유)·CARLA·uv까지 갖춰져 있어 NuRec 실험지로는
충분하다. 지금 병목은 기술이 아니라 두 가지 게이트다: 실행 위험 검사 승인과 jk GPU.
승인만 주면 설치는 GPU와 무관하게 바로 끝낼 수 있고, 수집/추론은 GPU가 비는
시점에 맞춰 돌리는 게 맞다.

## 2026-12-24 23:09 Lee 승인 후 진행 결과

### 설치 완료
- `uv sync --frozen` 완료(INSTALL_OK), Python 3.11.18, `.venv` 6.8GB,
  `run_inference.py --help` 정상. 디스크 여유 277GB -> 271GB, carla-work 48GB -> 55GB.
  삭제한 것 없음.
- 가중치 pa-multiview(730,202,407 bytes): 서브1에서 huggingface.co SSL 인증서
  검증 실패(사내 프록시 추정)라 Mac에서 받아 `~/carla-work/nurec-prep/`로 복사,
  `INSTANT_NUREC_FULL_PT` 로컬 경로로 실행하게 스크립트에 반영.
- render extra: gsplat 1.5.3은 설치됐으나 nvdiffrast가 CUDA_HOME 없음으로 실패.
  시스템 CUDA/nvcc 없음, `nvidia-cuda-nvcc-cu12` 휠에도 nvcc 드라이버는 없고
  ptxas만 있음. GT 시점 렌더는 PLY를 받은 뒤 순수 PyTorch 스플랫 렌더러로
  하거나 CUDA 툴킷을 따로 깔아야 한다. 추론 자체에는 영향 없음.

### 변환기 완성 + 합성 검증
- probe로 ncore writer API 실측: CameraSensor/Poses/Intrinsics/Masks/Cuboids
  컴포넌트, 프레임 이름은 `<camera_id> -> rig`(정적), `rig -> world`(동적).
  마스크/큐보이드 컴포넌트도 group "default"로 필요해 빈 값으로 등록.
- 카메라 좌표 규약 실측(probe6): NCore 카메라 x 오른쪽/y 아래/z 전방,
  rig FLU(x 전방/y 왼쪽/z 위), world는 CARLA y 뒤집은 오른손계.
- 캘리브레이션 판단: 504x280 fov120 직접 수집은 등거리 f=133.7px라 학습
  카메라(f=251.9px, pp=(252.2,194.9))와 1.88배 차이. 그래서 수집은
  1280x720 fov190으로 넓게 받고 변환기가 FTheta 504x280으로 정류한다.
  둘 다 r=f*theta라 정류는 정확, 커버리지 100%(모서리 theta 72.3deg<95deg),
  인페인팅 불필요. collect_nurec.py를 그렇게 수정했다.
  후방 70fov 타깃(f=412.5px, pp=(252,140))은 공개값이 없어 추정임을 명시.
- `carla_to_ncore.py` 작성, 합성 클립(5대 x 18프레임)으로 왕복 검증 통과:
  SequenceLoaderV4가 5대 모두 18프레임/504x280/pp/poly/max_angle,
  T_sensor_rig 방향(전방 z=(1,0,0), cross-left z=(0.407,0.914,0)),
  rig->world 타임스탬프 [0, 8,999,999]까지 정확히 읽음(SYNTHETIC_OK).

### 남은 차단: jk GPU
- 23:05~23:29 내내 jk python이 VRAM 52,218MiB, 사용률 42~99%.
  Lee 규칙(jk 우선)상 수집/추론 시작 안 함.
- 준비 완료: `~/carla-work/nurec-prep/run_sub1_nurec.sh` 한 번 실행하면
  GPU 가드(사용률 5% 이하 + 다른 사용자 app 없음) -> CARLA 기동 ->
  수집(5대+깊이+GT) -> 변환(3대/5대) -> pa-multiview 3대 -> 5대 zero-shot
  순서로 돈다. GPU가 비는 시점에 이 스크립트만 돌리면 된다.
- 사진/영상/Space/커밋: 추론 결과 없음이라 아직 없음.
  커밋 브랜치 후보 `sub1-depth-camera` 유지.

## 2026-12-25 00:41 Lee 지시 실행 결과 (jk 경합 중 실행)

Lee가 jk GPU 사용 중임을 보고받은 뒤 실행을 지시해, 사용률 가드를 VRAM 여유
체크(32GB 이상)로 바꿔 실행했다. jk 프로세스는 건드리지 않았다.
시작 시점 GPU 사용률 100%, VRAM 사용 60,801/97,887MiB(jk 60,608MiB),
여유 36,487MiB.

### 단계별 실측 (경합 포함)
- CARLA 기동 대기 45초, 수집 5분 32초(18프레임 x 5대 + 깊이 + GT,
  Town10HD_Opt ClearNoon 교통 12). 수집 중 CARLA VRAM 피크 약 12GB.
- 수집 후 CARLA가 종료되지 않아 추론 전 우리 CARLA만 직접 종료해
  VRAM 여유를 28.5GB -> 34.9GB로 확보했다.
- NCore 변환 3대/5대 약 18초.
- pa-multiview zero-shot 추론: 3대 33.0초(가우시안 1,991,950개),
  5대 28.0초(1,892,313개). 예측 청크 자체는 15.2초/청크.
  공식 수치(10-20초 장면 약 1.5초, H100)와 비교하면 경합+로딩/병합/내보내기
  포함이라 직접 비교는 아니다.
- GT 시점 렌더: gsplat CUDA 확장이 서브1 두 venv 모두 없어(툴킷 없음)
  순수 PyTorch EWA 타일 스플랫 렌더러(render_gt.py)를 작성해
  18프레임 x 2팔 약 2분.

### 결과 (GT 시점 뒤8m 위5m, 18프레임 평균)
| 팔 | SSIM | 자차박스 GT채움 진단 | 엣지 유지 | 커버리지(alpha>0.5) |
|---|---|---|---|---|
| 3대 | 0.4183 | 0.4862 | 0.163 | 0.896 |
| 5대 | 0.4415 | 0.5051 | 0.116 | 0.841 |
| 기준(이전 조건 메인라인) | 0.6061 | - | - | 0.904 |

- 사진 판정: 도로·차선·그림자·건물 위치는 정확히 맞는다(좌표/자세 변환 옳음).
  그러나 전체가 뭉개지고 격자 무늬가 보이며 색이 씻겼고, 자차는 정적 PLY에
  없어 화면에 없다. 입력 카메라 시점 렌더도 뭉개져 있어 렌더러만이 아니라
  zero-shot 재구성 자체가 CARLA 도메인에서 약하다.
- 색 인코딩 감사: PLY rgb 필드와 f_dc(SH) 변환값 상관 1.0, MAE 0.002로
  색 필드 선택은 옳다. 투명도 중앙값 sigmoid 0.14로 낮아 배경색이 비친다.
- 5대가 3대보다 SSIM +0.0232 높지만 엣지는 더 낮다(후방 카메라 내부
  파라미터 추정값 영향 가능). 둘 다 채택 게이트
  (ΔSSIM +0.01, 엣지 80%, 커버리지 0.85) 미달이라 zero-shot 형태 기각.

### 해석과 다음 후보
- 된 것: 바뀐 카메라 리그 수집 -> FTheta 정류 -> NCore 변환 -> 추론 ->
  PLY -> GT 렌더까지 전 구간이 실제로 돈다. 기하 정렬은 맞다.
- 안 된 것: 화면 품질. 원인 후보는 (1) 실사 학습 도메인과 CARLA 합성
  도메인 차이, (2) 504x280 저해상도 입력, (3) GT 후방 시점이 입력에 없는
  외삽, (4) 자차/동적 객체가 정적 장면에 없음, (5) 하늘 큐브맵 미합성.
- 깊이센서 활용: NuRec 입력 채널이 없어 이번 실행에서 깊이는 쓰이지 않았다.
  정식 경로는 깊이 감독 fine-tune(TRAINING.md inverse-depth 손실)이다.
- 다음 후보 순서: (1) 자차 모델 합성 + 하늘 합성으로 구조적 벌점 제거 후
  재평가, (2) CARLA 쌍 깊이 감독 fine-tune, (3) 더 긴 클립/다중 클립.
  우선순위는 메인 깊이 재실험(B안부터) 이후 Lee 결정.
- 기록: (깊이센서) Space 로그 #3, 사진 2장 + GT|결과 영상 2개 첨부.
  커밋 브랜치 후보 sub1-depth-camera.
