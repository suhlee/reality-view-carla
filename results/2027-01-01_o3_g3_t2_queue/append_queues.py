import json, subprocess, pathlib

common = """공통 조건(T2 방식): 관측 영역 고정 복사·구멍+경계 띠만 생성, 조건별 전용 통로 분리 — geometry(출력 정렬 투영 RGB+관측/구멍 마스크+거리, xy embedding+LayerNorm+token centering, far-scene InfoNCE 0.5만·geometry aux 복원 손실 없음) dense residual / raw 어안 RGB 전용 인코더(DINOv2+CNN) local·register / pose branch 별도(ego·카메라 자세, ray, yaw sin/cos, 전역 token) / 시간 branch(프레임 시각·Δt·ego-motion 변화·이전 화면 memory, 전역 token; 이전 생성 화면은 ego warp+노이즈로 생성기 시작점만, adapter 아님) / 시맨틱·map·waypoint·instance·actor box 전용 인코더는 ★진단 arm 전용(본선 채택 근거 아님, 본선은 진단 제외 팔로 따로 판정). 층 주입 ON/OFF 둘 다, branch별 remove/far-shuffle, pose 교란(RoboGeo식), 관측 고정 ON/OFF 대조, fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거, 게이트 ΔSSIM ≥ +0.01·edge retention ≥ 80%·표시50 하락 없음, 대표15/표시50·구멍/경계 영역 SSIM/edge 분리·사진/동영상 보고, 해상도 축별 표기(native 1920 아니면 명시), 본학습 전 진단(correct vs far-shuffle cosine/branch gradient/attention entropy/8-scene overfit) 기록, 서브 VRAM 30% 규칙·free<6GiB guard, 다른 사용자 작업 금지, ego Model3 따로 합성."""

sub1_text = f"""
## O3·G3·T2 큐 분배 (Lee 지시 2027-01-01 11:03 KST)
O2에서 미관측 나누는 것을 O3, G2에서 미관측 나누는 것을 G3라 하고 T2처럼 정보 많이 입력 가능하도록 설계했다. 기존 큐와 심층 리서치 항목을 먼저 끝낸 뒤 아래 순서로 실행한다. 실행 중 항목은 중단하지 않는다.
{common}

### T2안 (아틀라스 + 시맨틱 진단·시간·geometry) — 서브1
- 바탕 T안: 어안 RGB 4대+깊이 센서 → 아틀라스 1536×1536 ±15m 투영, 관측 칸 고정 복사, 구멍 칸만 비워 아틀라스 UNet이 구멍+경계 띠만 생성(집중 구멍·경계), 완성 아틀라스+ego Model3 따로 합성 → 뒤 8m·높이 5m 렌더링.
- geometry branch 아틀라스 정렬 dense residual, 시맨틱 진단 branch 전용 인코더 dense(진단 arm 전용), 시간 branch(시각·Δt·ego-motion·이전 아틀라스 memory) 전역 token, pose 전역 token.
- 대조: geometry만 / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란, 층 주입 ON/OFF. 게이트 T 대표15 0.7285+0.01·엣지 유지 80%·표시50 하락 없음. 본선 판정은 geometry+시간만, 시맨틱 포함은 진단 상한.
- 설계 기록: workspace results/2027-01-01_t2_alternative/report.md, t2_design_diagram.png.

### G3안 (G2에서 미관측 분리 + 정보 많이 입력) — 서브1
- 바탕 G2(G Gaussian 렌더 화면을 FLUX로 보정). G3는 전체 화면 보정이 아니라 관측/미관측을 나눈다: Gaussian 커버리지(alpha)·깊이로 관측 마스크를 만들어 커버리지 높은 관측 픽셀은 렌더 그대로 고정 복사, 커버리지 낮은 구멍+경계 띠만 FLUX 생성기가 residual로 채운다. 정적/동적 분리 검토 포함.
- 입력은 T2처럼 많이: geometry branch(G 렌더 RGB+alpha/커버리지+깊이+관측/구멍 마스크) dense residual, raw 어안 전용 인코더 local/register, 시맨틱 진단 전용 인코더(진단 arm 전용), 시간 branch 전역 token+이전 화면 생성기 시작점만, pose branch 전역 token.
- 대조: geometry만 / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란, 관측 고정 ON/OFF(G2식 전체 보정과 비교), 층 주입 ON/OFF. 게이트 기준 max(G 대표15 0.6778, G2 결과)+0.01·엣지 유지 80%·표시50 하락 없음(실행 시점 G2 결과로 확정해 기록).
- 설계 기록: workspace results/2027-01-01_o3_g3_t2_queue/report.md, o3_g3_design_diagram.png.
"""

sub2_text = f"""
## O3·G3·T2 큐 분배 (Lee 지시 2027-01-01 11:03 KST)
O2에서 미관측 나누는 것을 O3, G2에서 미관측 나누는 것을 G3라 하고 T2처럼 정보 많이 입력 가능하도록 설계했다. 기존 큐와 심층 리서치 항목을 먼저 끝낸 뒤 아래를 실행한다. 실행 중 항목은 중단하지 않는다.
{common}

### O3안 (O2에서 미관측 분리 + 정보 많이 입력) — 서브2
- 바탕 O2(O 기하 화면을 마지막 2D 픽셀 단계에서 생성 보정). O3는 전체 화면 보정이 아니라 관측/미관측을 나눈다: 실제로 본 관측 픽셀은 O 기하 화면 그대로 고정 복사해 생성기가 건드리지 않고, 못 본 구멍+경계 띠만 FLUX 생성기가 residual로 채운다. ego Model3 따로 합성.
- 입력은 T2처럼 많이: geometry branch(출력 정렬 깊이 투영 RGB+관측/구멍 마스크+거리) dense residual, raw 어안 전용 인코더(DINOv2+CNN) local/register, 시맨틱 진단 전용 인코더(진단 arm 전용), 시간 branch 전역 token+이전 생성 화면 warp+노이즈 생성기 시작점만, pose branch 전역 token. register token+조건 분리 부품 재실험과 연결하되 팔 분리.
- 대조: geometry만 / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란, 관측 고정 ON/OFF(O2식 전체 보정과 비교), 층 주입 ON/OFF. 게이트 O2 최고 대표15 0.6864+0.01·엣지 유지 80%·표시50 하락 없음.
- 설계 기록: workspace results/2027-01-01_o3_g3_t2_queue/report.md, o3_g3_design_diagram.png.
"""

def append_cmd(path, text, marker):
    return f"""if grep -q "{marker}" "{path}" 2>/dev/null; then echo "ALREADY {path}"; else cat >> "{path}" <<'QUEUE_EOF_20270101_1103'
{text}
QUEUE_EOF_20270101_1103
echo "APPENDED {path}"; fi; grep -n "O3·G3·T2 큐 분배\\|T2안 (아틀라스\\|G3안 (G2\\|O3안 (O2" "{path}" """

cmd = "\n".join([
    'echo ===SUB1===',
    "ssh -o BatchMode=yes -o ConnectTimeout=10 sub1 bash -s <<'SSH_EOF'\n" + append_cmd('/mnt/data/suhlee/t-3d-space-20261230/queue_stage4_onward.md', sub1_text, 'O3·G3·T2 큐 분배') + "\nSSH_EOF",
    'echo ===SUB2===',
    "ssh -o BatchMode=yes -o ConnectTimeout=10 sub2 bash -s <<'SSH_EOF'\n" + append_cmd('/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md', sub2_text, 'O3·G3·T2 큐 분배') + "\nSSH_EOF",
])

args = {"deviceId": "3d5280c4-1d28-4832-b826-fbf8738a180b", "command": cmd, "timeout_ms": 60000}
p = pathlib.Path('/tmp/dc-queue-append-1103.json')
p.write_text(json.dumps(args, ensure_ascii=False))
out = subprocess.run(['python3', str(pathlib.Path.home()/'workspace/custom-connectors/custom.desktop-commander-remote/bin/client.py'),
                      'call-tool', '--name', 'start_process', '--arguments-file', str(p)],
                     capture_output=True, text=True, timeout=120)
print(out.stdout)
print(out.stderr)
