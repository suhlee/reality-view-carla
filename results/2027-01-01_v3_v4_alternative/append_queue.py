import json, subprocess, pathlib

common = """공통 조건(T2/O3/G3 방식): 관측 영역 고정 복사·미관측 구멍+경계 띠만 생성(residual), 미관측에는 정보 최대한 입력하되 조건별 전용 통로 분리 — geometry(출력 정렬 깊이 투영 RGB+관측/구멍 마스크+거리+4DGS 커버리지 alpha, xy embedding+LayerNorm+token centering, far-scene InfoNCE 0.5만·geometry aux 복원 손실 없음) dense residual / raw 어안 RGB 전용 인코더(DINOv2+CNN) local·register / pose branch 별도(ego·카메라 자세, ray, yaw sin/cos, 전역 token) / 시간 branch(프레임 시각·Δt·ego-motion 변화, 전역 token) / 시맨틱·map·waypoint·instance·actor box 전용 인코더는 ★진단 arm 전용(본선 채택 근거 아님, 본선은 진단 제외 팔로 따로 판정, 시맨틱 포함 결과는 진단 상한). 층 주입 ON/OFF 둘 다, branch별 remove/far-shuffle, pose 교란(RoboGeo식), 관측 고정 ON/OFF 대조(기존 V/V2 전체 생성과 비교), fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거, 게이트 V/V2 최고 대표15 0.6802+0.01=0.6902·edge retention ≥ 80%·표시50 하락 없음, 대표15/표시50·구멍/경계 영역 SSIM/edge 분리·사진/동영상 보고, 해상도 축별 표기(native 1920 아니면 명시), 본학습 전 진단(correct vs far-shuffle cosine/branch gradient/attention entropy/8-scene overfit) 기록, 공식 MeanFlow 가중치 미확인 시 평균속도 목적함수 reduced로 표기, 서브 VRAM 30% 규칙·free<6GiB guard, 다른 사용자 작업 금지, ego Model3 따로 합성, 뒤 8m·높이 5m."""

text = f"""
## V3·V4 큐 투입 (Lee 지시 2027-01-01 11:06 KST)
V2를 미관측만 생성하고 미관측은 최대한 정보 받는 방식으로 만든 것이 V3, V도 같은 방식으로 만든 것이 V4다. 기존 큐(O3까지)를 먼저 끝낸 뒤 큐 맨 뒤에서 V3 → V4 순서로 실행한다. 실행 중 항목은 중단하지 않는다.
{common}

### V3안 (V2 기반 미관측 분리 + 정보 최대 입력) — 서브2
- 바탕 V2: ORV 구조 참고 병렬 인코더+Spatial Adapter → 공유 장면 표현 → MeanFlow 목적함수 생성 헤드 + 4DGS(gsplat) + Planner, 이전 생성 화면 있음.
- V3 차이: 전체 화면 생성이 아니라 관측/미관측을 나눈다. 실제로 본 관측 픽셀(geometry/4DGS 커버리지 높은 영역)은 고정 복사해 생성기가 건드리지 않고, 못 본 구멍+경계 띠만 생성 헤드가 residual로 채운다.
- 이전 생성 구간 8프레임은 ego-motion warp 정렬+노이즈 섞어 생성기 시작점만(adapter 아님). 비교 1프레임 vs 8프레임 vs 8프레임+최신 층 주입, 대조 prev remove/far-shuffle/nowarp, 노이즈 비율 축.
- 입력은 미관측에 최대한: geometry dense residual, raw 전용 인코더 local/register, pose 전역 token, 시간 전역 token, 시맨틱 진단 전용 인코더(진단 arm 전용).
- 대조: geometry만 / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란, 관측 고정 ON/OFF, 층 주입 ON/OFF, no-4DGS.
- 설계 기록: workspace results/2027-01-01_v3_v4_alternative/report.md, v3_v4_design_diagram.png.

### V4안 (V 기반 미관측 분리 + 정보 최대 입력) — 서브2
- 바탕 V: V3와 같은 ORV 구조 참고 병렬 인코더+Spatial Adapter → 공유 장면 표현 → MeanFlow 목적함수 생성 헤드 + 4DGS + Planner, 이전 생성 화면 없음.
- V4 차이: V3와 동일하게 관측 픽셀 고정 복사, 미관측 구멍+경계 띠만 residual 생성. V3와의 차이는 이전 생성 화면이 없다는 것뿐이며, 그 외 조건(정보 입력 통로, 층 주입 ON/OFF, 대조, 게이트)을 V3와 동일하게 맞춰 이전 화면 기여만 분리한다.
- 입력은 미관측에 최대한: geometry dense residual, raw 전용 인코더 local/register, pose 전역 token, 시간 전역 token, 시맨틱 진단 전용 인코더(진단 arm 전용).
- 대조: geometry만 / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란, 관측 고정 ON/OFF, 층 주입 ON/OFF, no-4DGS. V3 결과와 같은 조건으로 직접 비교해 이전 화면 효과 판정.
- 설계 기록: workspace results/2027-01-01_v3_v4_alternative/report.md, v3_v4_design_diagram.png.
"""

path = '/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md'
cmd = f"""ssh -o BatchMode=yes -o ConnectTimeout=10 sub2 bash -s <<'SSH_EOF'
if grep -q "V3·V4 큐 투입" "{path}" 2>/dev/null; then echo "ALREADY {path}"; else cat >> "{path}" <<'QUEUE_EOF_20270101_1106'
{text}
QUEUE_EOF_20270101_1106
echo "APPENDED {path}"; fi
grep -n "V3·V4 큐 투입\\|V3안 (V2\\|V4안 (V 기반\\|O3안 (O2" "{path}"
echo ---TAIL---; tail -n 5 "{path}"
SSH_EOF"""

args = {"deviceId": "3d5280c4-1d28-4832-b826-fbf8738a180b", "command": cmd, "timeout_ms": 60000}
p = pathlib.Path('/tmp/dc-queue-append-1106.json')
p.write_text(json.dumps(args, ensure_ascii=False))
out = subprocess.run(['python3', str(pathlib.Path.home()/'workspace/custom-connectors/custom.desktop-commander-remote/bin/client.py'),
                      'call-tool', '--name', 'start_process', '--arguments-file', str(p)],
                     capture_output=True, text=True, timeout=120)
print(out.stdout)
print(out.stderr)
