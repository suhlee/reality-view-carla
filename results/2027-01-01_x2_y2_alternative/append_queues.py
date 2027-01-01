import base64, json, subprocess, pathlib

x2 = """
### X2안 — X + 미관측 분리 · 미관측에 정보 많이 입력 (Lee 지시 2027-01-01 11:11 KST)

- 바탕은 X안(깊이·기하·시간·진단 정보 최대, 어안 RGB 비중 꽤 낮음). X 보강이 서브2 큐에 있어 X2도 서브2 큐 맨 뒤에 둔다. 기존 항목 중단·순서 변경 없음.
- 미관측 분리: 출력 정렬 깊이 투영 관측/구멍 마스크로 나눠 관측 영역은 고정 복사해 생성기가 건드리지 않고, 미관측 구멍+경계 띠만 생성기가 채운다. ego Model3 따로 합성, 뒤 8m·높이 5m.
- 미관측에 정보 많이, 조건별 전용 통로: geometry·깊이 branch(출력 정렬 투영+관측/구멍 마스크+거리, xy embedding+LayerNorm+token centering, far-scene InfoNCE 0.5만, aux 복원 손실 없음) → dense residual / 시간·pose branch(프레임 시각·Δt·ego-motion·pose 변화, 카메라 자세·ray·yaw sin/cos) → 전역 token 별도 / 시맨틱 진단 branch(semantic/map/waypoint/instance/actor box, 어디에 무엇이 있나) → 전용 인코더 dense, ★진단 arm 전용이라 본선 채택 근거 아님, 본선 판정은 진단 제외 팔로 따로 / 어안 RGB 전용 인코더(DINOv2+RGB CNN) 낮은 비중 → local/register, 비중 축 0/낮음/기존 비교.
- 이전 생성 화면은 ego-motion warp+노이즈로 생성기 시작점만(구멍/경계 마스크 안), adapter 아님. 층 주입 ON/OFF 둘 다, branch dropout, hard-negative far-shuffle, 본학습 전 correct vs far-shuffle cosine/branch gradient/attention entropy/8장면 overfit 진단 재측정(어안 RGB 비중 낮아 base RGB 진단 통과 조합 가정 금지), hidden 대비 주입 RMS 비율 기록.
- 대조: geometry만/+시간/+시맨틱/전부, branch별 remove·far-shuffle, pose 교란(RoboGeo식), prev remove/shuffle/nowarp, 관측 고정 ON/OFF(기존 X와 비교), 층 주입 ON vs OFF.
- 판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 게이트 대표15 ΔSSIM ≥ +0.01, edge retention ≥ 80%, 표시50 하락 없음, 구멍·경계 영역 SSIM/edge 따로 보고, 대표15/표시50·사진/동영상 보고.
- 해상도 축(supervision/render/generation/semantic/instance/depth) 분리 표기, native 1920 아니면 명시. 서브 VRAM 30% 규칙, free<6GiB guard, 다른 사용자 작업 무간섭.
- 설계 기록: workspace/projects/reality-view-carla/results/2027-01-01_x2_y2_alternative/report.md, x2_y2_design_diagram.png
"""

y2 = """
### Y2안 — Y + 미관측 분리 · 미관측에 정보 많이 입력 (Lee 지시 2027-01-01 11:11 KST)

- 바탕은 Y안(ControlNet식 additive dual branch). Y안이 서브1 큐에 있어 Y2도 서브1 큐 맨 뒤에 둔다. 기존 항목 중단·순서 변경 없음.
- 미관측 분리: 출력 정렬 깊이 투영 관측/구멍 마스크로 나눠 관측 영역은 고정 복사해 생성기가 건드리지 않고, 미관측 구멍+경계 띠만 생성기가 채운다. ego Model3 따로 합성, 뒤 8m·높이 5m. Y의 관측 고정·구멍/경계 집중을 마스크 분리로 명시 강화한 판이다.
- 미관측에 정보 많이, 조건별 전용 통로: raw branch(원본 어안 RGB 출력 격자 warp/splat, DINOv2 토큰+RGB CNN 전용 인코더) → multi-scale additive residual / geometry branch(출력 정렬 깊이 투영 latent+관측/구멍 마스크+거리, geometry 진단 통과 조합: base RGB+xy embedding+LayerNorm+token centering+far-scene InfoNCE 0.5만, aux 복원 손실 없음) → additive residual / pose·시간 branch 추가(카메라 자세·ray·yaw sin/cos, 프레임 시각·Δt·ego-motion) → 전역 token 별도 / 시맨틱 진단 branch 추가(어디에 무엇이 있나) → 전용 인코더 dense, ★진단 arm 전용이라 본선 채택 근거 아님, 본선 판정은 진단 제외 팔로 따로.
- 이전 생성 화면은 쓰면 ego warp+노이즈로 생성기 시작점만, adapter 금지. 층 주입 ON/OFF 둘 다, 같은 인코더 cross-attention vs additive vs FiLM, condition scale sweep 0/0.5/1/2/4, branch dropout, hard-negative far-shuffle, 본학습 전 cosine/branch gradient/attention entropy/8장면 overfit 진단, gate·injection RMS/hidden RMS 기록.
- 대조: raw만/+geometry/+pose·시간/+시맨틱/전부, branch별 remove·far-shuffle·hard-shuffle, pose 교란(RoboGeo식), 관측 고정 ON/OFF(기존 Y와 비교), 층 주입 ON vs OFF.
- 판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거. 게이트 대표15 ΔSSIM ≥ +0.01, edge retention ≥ 80%, 표시50 하락 없음, 구멍·경계 영역 SSIM/edge 따로 보고, blur로 산 SSIM은 승리 아님, 대표15/표시50·사진/동영상 보고.
- 해상도 축(supervision/render/generation/semantic/instance/depth) 분리 표기, native 1920 아니면 명시. 서브 VRAM 30% 규칙, free<6GiB guard, 다른 사용자 작업 무간섭.
- 설계 기록: workspace/projects/reality-view-carla/results/2027-01-01_x2_y2_alternative/report.md, x2_y2_design_diagram.png
"""

def b64(s): return base64.b64encode(s.encode()).decode()
cmd = (
 "echo " + b64(y2) + " | base64 -d | ssh -o BatchMode=yes -o ConnectTimeout=10 sub1 'cat >> /mnt/data/suhlee/t-3d-space-20261230/queue_stage4_onward.md'; "
 "echo " + b64(x2) + " | base64 -d | ssh -o BatchMode=yes -o ConnectTimeout=10 sub2 'cat >> /mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md'; "
 "echo SUB1_VERIFY; ssh -o BatchMode=yes -o ConnectTimeout=10 sub1 'grep -n \"Y2안\" /mnt/data/suhlee/t-3d-space-20261230/queue_stage4_onward.md; wc -l /mnt/data/suhlee/t-3d-space-20261230/queue_stage4_onward.md; tail -n 3 /mnt/data/suhlee/t-3d-space-20261230/queue_stage4_onward.md'; "
 "echo SUB2_VERIFY; ssh -o BatchMode=yes -o ConnectTimeout=10 sub2 'grep -n \"X2안\" /mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md; wc -l /mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md; tail -n 3 /mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md'"
)
payload = {"deviceId":"3d5280c4-1d28-4832-b826-fbf8738a180b","command":cmd,"timeout_ms":3000}
pathlib.Path("/tmp/dc-x2y2-append.json").write_text(json.dumps(payload))
print("payload written", len(cmd))
