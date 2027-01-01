import json, subprocess, pathlib

text = """
## W2안 추가 (Lee 지시 2027-01-01 11:07 KST)
### W2안 — W + 미관측 분리 · 정보 많이 입력 (T2/O3/G3/F3와 같은 기반)
- 바탕은 W: UVE식 시각 특징 생성(DINOv2 토큰+RGB CNN 다중 해상도+깊이 CNN+최근 시간 특징열), atlas 미사용, 이전 생성 구간8 ego warp+노이즈는 생성기 시작점만. 여기에 미관측 분리를 적용한다 — 출력 정렬 깊이 투영에서 만든 관측/구멍 마스크로 나눠 관측 영역은 고정 복사(생성기가 다시 안 만듦), 미관측 구멍+경계 띠만 생성기가 채운다. ego Model3 따로 합성, 최종 화면 뒤 8m·높이 5m.
- 정보 많이 입력, 조건별 전용 통로(조건 분리 주입): 시각 특징 branch(DINOv2+RGB CNN, patch xy·camera ray·카메라 위치/자세·시간·modality, rear yaw sin/cos) → Spatial Adapter local/register; geometry branch(출력 정렬 깊이 투영 RGB+관측/구멍 마스크+거리, xy·LayerNorm·centering, geometry 진단 통과 조합: base RGB+far-scene InfoNCE 0.5만, aux 복원 손실 없음) → dense residual; 시맨틱 진단(어디에 무엇이 있나: 차선·도로·차·보행자, map/waypoint/instance/actor box 포함 시 각각 전용 인코더) → 전용 인코더 dense, ★ 진단 arm 전용이라 본선 채택 근거 아님; pose branch 별도(카메라 자세·ray·yaw sin/cos)·시간 branch(프레임 시각·Δt·ego-motion) → 전역 token.
- 이전 생성 구간8은 ego warp+노이즈로 생성기 시작점만, adapter로 넣지 않는다. 1프레임 vs 구간8, 층 주입 ON/OFF 둘 다 비교. branch dropout 0.25, hard-negative far-shuffle, 본학습 전 correct vs far-shuffle cosine/branch gradient/attention entropy/8장면 overfit 진단, hidden 대비 주입 RMS 비율 기록.
- 대조: 시각 특징만 / +geometry / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란, prev remove/shuffle/nowarp, 관측 고정 ON/OFF, 층 주입 ON vs OFF.
- 판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 게이트 대표15 F2 0.6230+0.01, edge retention ≥ 80%, 표시50 하락 없음. W 탐침 대표15 0.3543 대비 개선도 함께 보고. 구멍·경계 영역 SSIM/edge 따로 보고, 대표15/표시50·사진/동영상 보고.
- 해상도 축(supervision/render/generation/semantic/instance/depth) 분리 표기, native 1920 아니면 명시. 서브 VRAM 30% 규칙, free<6GiB guard, 다른 사용자 작업 무간섭.
- 위치: 서브1 큐 맨 뒤 (기존 T 병렬→stage d→target-map→atlas range→G2→U 재실험→W 재실험→심층 리서치 항목→T2→G3 뒤). 기존 항목 중단·순서 변경 없음.
- 설계 그림/보고서: workspace/projects/reality-view-carla/results/2027-01-01_w2_alternative/
"""

queue = '/mnt/data/suhlee/t-3d-space-20261230/queue_stage4_onward.md'
marker = 'W2안 추가 (Lee 지시 2027-01-01 11:07 KST)'
remote = f"""if grep -q "{marker}" "{queue}" 2>/dev/null; then echo "ALREADY {queue}"; else cat >> "{queue}" <<'QUEUE_EOF_W2_20270101'
{text}
QUEUE_EOF_W2_20270101
echo "APPENDED {queue}"; fi; grep -n "W2안" "{queue}" | head; tail -n 3 "{queue}" """
import base64
b64 = base64.b64encode(remote.encode()).decode()
cmd = f"ssh -o BatchMode=yes -o ConnectTimeout=10 sub1 'echo {b64} | base64 -d | bash'"
args = {"deviceId": "3d5280c4-1d28-4832-b826-fbf8738a180b", "command": cmd, "timeout_ms": 60000}
p = pathlib.Path('/tmp/dc-queue-append-w2.json')
p.write_text(json.dumps(args, ensure_ascii=False))
out = subprocess.run(['python3', str(pathlib.Path.home()/'workspace/custom-connectors/custom.desktop-commander-remote/bin/client.py'),
                      'call-tool', '--name', 'start_process', '--arguments-file', str(p)],
                     capture_output=True, text=True, timeout=120)
print(out.stdout)
print(out.stderr)
