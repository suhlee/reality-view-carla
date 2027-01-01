import json, subprocess, pathlib

text = """
## F3안 추가 (Lee 지시 2027-01-01 11:04 KST)
### F3안 — F2 + 미관측 분리 · 정보 많이 입력 (T2/O3/G3와 같은 기반)
- 바탕은 F2: 이전 생성 화면 ego-motion warp + 현재 geometry. 여기에 미관측 분리를 적용한다 — 관측/구멍 마스크로 나눠 관측 영역은 고정 복사, 미관측 구멍+경계 띠만 생성기가 채운다. ego Model3 따로 합성.
- 정보 많이 입력, 조건별 전용 통로: geometry branch(출력 정렬 깊이 투영 RGB+관측/구멍 마스크+거리, xy·LayerNorm·centering, geometry 진단 통과 조합: base RGB+far-scene InfoNCE 0.5만, aux 복원 손실 없음) → dense residual; raw 어안 RGB → 전용 인코더(DINOv2+RGB CNN) local/register; 시맨틱 진단(어디에 무엇이 있나) → 전용 인코더 dense, ★ 진단 arm 전용이라 본선 채택 근거 아님; 시간(프레임 시각·Δt·ego-motion)·pose(카메라 자세·yaw sin/cos·ray) → 전역 token 별도 branch.
- 이전 생성 화면은 ego warp+노이즈로 생성기 시작점만, adapter로 넣지 않는다. 층 주입 ON/OFF 둘 다 비교.
- 대조: geometry만 / +시맨틱 / +시간 / 전부, branch별 remove·far-shuffle, pose 교란, prev remove/shuffle/nowarp, 층 주입 ON vs OFF.
- 판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 게이트 F2 대표15 0.6227+0.01, edge retention ≥ 80%, 표시50 하락 없음. 구멍·경계 영역 SSIM/edge 따로 보고, 대표15/표시50·사진/동영상 보고.
- 메인 규칙: 생성 768 먼저, 측정된 실패(OOM 등) 시에만 512 fallback 표기, native 1920 아니면 명시. 생성 해상도를 줄여야만 가능해지면 서브 재배정 검토.
- 위치: 메인 큐 맨 뒤 (기존 F2 adapter/redo/부품 재실험·F2 보강·Z·B/C/E 보강 뒤). 기존 항목 중단·순서 변경 없음.
- 설계 그림/보고서: workspace/projects/reality-view-carla/results/2027-01-01_f3_alternative/
"""

path = '/mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md'
marker = 'F3안 추가 (Lee 지시 2027-01-01 11:04 KST)'
cmd = f"""if grep -q "{marker}" "{path}" 2>/dev/null; then echo "ALREADY {path}"; else cat >> "{path}" <<'QUEUE_EOF_F3_20270101'
{text}
QUEUE_EOF_F3_20270101
echo "APPENDED {path}"; fi; grep -n "F3안" "{path}" | head; tail -n 3 "{path}" """

args = {"deviceId": "3d5280c4-1d28-4832-b826-fbf8738a180b", "command": cmd, "timeout_ms": 60000}
p = pathlib.Path('/tmp/dc-queue-append-f3.json')
p.write_text(json.dumps(args, ensure_ascii=False))
out = subprocess.run(['python3', str(pathlib.Path.home()/'workspace/custom-connectors/custom.desktop-commander-remote/bin/client.py'),
                      'call-tool', '--name', 'start_process', '--arguments-file', str(p)],
                     capture_output=True, text=True, timeout=120)
print(out.stdout)
print(out.stderr)
