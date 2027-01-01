import json, subprocess, pathlib

common = """공통 조건: pose branch를 raw/geometry와 별도로 추가(ego·카메라 자세, yaw sin/cos, ego-motion 변화, 전역 token, pose remove/far-shuffle/자세 교란 대조), 관측 영역 고정, 구멍·경계만 생성, 조건별 통로 분리(geometry dense residual / raw local·register / pose global / 이전 화면은 생성기 시작점만 / 진단 semantic·map·waypoint·instance·actor box는 진단 arm 전용), 층 주입 ON/OFF 둘 다, branch별 remove/far-shuffle, fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거, 게이트 ΔSSIM ≥ +0.01·edge retention ≥ 80%·표시50 하락 없음, 대표15/표시50·구멍/경계 영역 지표·사진/동영상 보고, 해상도 축별 표기(native 1920 아니면 명시), 서브는 VRAM 30% 규칙·free<6GiB guard, 다른 사용자 작업 금지."""

main_text = f"""
## 심층 리서치 보강·추가 대안 큐 맨 뒤 추가 (Lee 지시 2027-01-01 10:46 KST)
기존 큐 항목을 먼저 끝낸 뒤 아래 순서로 하나씩 실행한다. 전체 우선순위 번호를 함께 적는다.
{common}
메인 규칙: B/C/E ego Model3 따로 렌더링·주변만 생성. 생성 해상도를 줄여야 하는 항목은 메인에서 하지 않고 서브로 넘긴다. B/C/E는 생성 768 먼저, 측정된 실패 시에만 512 fallback 표기.

### [우선순위 4-F2] F2 보강
- prev dropout 강화, 이전 화면은 ego warp+노이즈로 생성기 시작점만, hole loss weight, Self-Forcing 자기 생성 rollout 학습, register token+조건 분리 부품 재실험과 연결하되 팔 분리.
- 대조: prev remove/far-shuffle/nowarp, 부품 없음/register만/조건분리만/둘 다, 층 주입 ON/OFF.

### [우선순위 9] Z안 Spatial FiLM/adaLN
- 위치별 scale/shift/gate로 정렬 조건을 건다. 같은 인코더로 cross-attention vs additive(Y) vs FiLM(Z) 비교가 목적이라 인코더·데이터·스텝을 맞춘다.
- 메인 8GB에서 생성 해상도 축소가 필요해지면 중단하고 서브로 재배정한다(축소한 채 메인 실행 금지).

### [우선순위 14] B/C/E 보강
- B: ControlNet식 additive + Q LoRA. C: hard negative / tau sweep. E/E2: asymmetric branch dropout + gate/RMS logging + 작은 양수 gate init arm.
- ego 따로 합성 유지, geometry 진단 통과 조합(base RGB+xy+LayerNorm+centering+far-scene InfoNCE 0.5만, aux 복원 손실 없음) 적용 여부와 본학습 전 진단(cosine/gradient/entropy/overfit)을 기록.
"""

sub1_text = f"""
## 심층 리서치 보강·추가 대안 큐 맨 뒤 추가 (Lee 지시 2027-01-01 10:46 KST)
기존 큐(T 병렬 실행 중 → stage d → target-map → atlas range → G2 → U 재실험 → W 재실험)를 먼저 끝낸 뒤 아래 순서로 하나씩 실행한다. 전체 우선순위 번호를 함께 적는다.
{common}

### [우선순위 1] Y안 ControlNet식 additive dual branch
- raw branch(어안 RGB 출력 격자 warp/splat, DINOv2+RGB CNN)와 geometry branch(출력 정렬 깊이 투영+관측/구멍 마스크, geometry 진단 통과 조합)를 cross-attention이 아니라 multi-scale additive dense residual로 생성기 층에 직접 더한다.
- 같은 인코더 cross-attention vs additive vs FiLM 대조, ego 따로 합성.

### [우선순위 2] T 보강 (아틀라스 hole-only)
- 관측 칸 고정, hole+경계 띠만 residual 생성, BCC 보수적 완성, 동적 객체 분리/SVME 검증, hole-only SSIM/edge 분리 보고.
- 실행 중인 T 병렬은 중단하지 않고 그 결과를 기준선으로 쓴다.

### [우선순위 6] AA안 어안 BEV query deformable atlas
- BEV 셀 query가 camera ray로 직접 샘플링해 위치 주소를 구조에 박는다. pose/ray 교란(RoboGeo식) 대조 포함.

### [우선순위 10] AD안 관측 memory 우선, never-seen hole만 생성
- T 확장. 과거 관측 memory로 채우고 한 번도 본 적 없는 구멍만 생성한다. memory remove/far-shuffle 대조.

### [우선순위 12] W 보강
- 단독 전체 생성으로 키우지 말고 T/O2 base 위 raw residual로 축소. DINOv2-with-registers, Plücker ray, camera register, additive/FiLM/local-window 비교.
- 큐 맨 뒤 W 재실험과 별도 항목으로 유지한다.

### [우선순위 13] G/T-G 보강
- Gaussian 중심 깊이 고정·잔차만 예측, 3DGUT 어안 렌더링 검토(라이선스 확인), 정적/동적 층+lifespan, 과거 Gaussian amodal 집계 후 남는 구멍만 생성.
"""

sub2_text = f"""
## 심층 리서치 보강·추가 대안 큐 맨 뒤 추가 (Lee 지시 2027-01-01 10:46 KST)
기존 큐(O2 FLUX 병렬 실행 중 → O2 재투입 → V2 raw+geometry → Q15 → 깊이 재수집 → true1920 → Q14 재실험 → V 재실험 → O2 부품 재실험)를 먼저 끝낸 뒤 아래 순서로 하나씩 실행한다. 전체 우선순위 번호를 함께 적는다.
{common}

### [우선순위 3] V2 보강 (Self-Forcing)
- 자기 생성 rollout으로 재학습, 이전 화면 noise sigma sweep, frame별 최신 조건 재주입, frame index별 하락 측정, flow loss, RoboGeo pose 교란 대조.

### [우선순위 4-O2] O2 보강
- 아티팩트 한정 보정, Keep/Erase/Write 잔차 헤드, geometry dense/raw local/pose global 분리, 이전 화면 noise sweep+신뢰도 mask.
- register token+조건 분리 부품 재실험과 연결하되 팔 분리.

### [우선순위 5] X 보강 (WanDrive식 재정의)
- RGB 삭제가 아니라 통로 제한: geometry dense 강하게, pose global, 시간 frame register+flow, 어안 RGB 전용 인코더 local/register 낮은 가중치 축(0/low/기존), 진단 별도 arm, 이전 화면 생성기 시작점만.
- base RGB가 약해지므로 본학습 전 진단 재측정 필수.

### [우선순위 7] AB안 깊이 앵커링 feed-forward Gaussian+3DGUT
- Gaussian 중심 고정, 잔차만 예측, 정적/동적+lifespan. 3DGUT/gsplat 라이선스 확인 후 사용, INRIA 구현 금지.

### [우선순위 8] AC안 Pixel MeanFlow Hourglass DiT
- Plücker ray + DINOv2-registers, VAE 뭉개짐 회피. 공식 가중치 사용은 확인 전 주장 금지. 512/768 입력 사용 gate 통과 전 확장 금지.

### [우선순위 11] AE안 Gaussian occupancy streaming
- 이전 화면 shortcut을 이전 Gaussian으로 교체. 라이선스 미확인이라 코드/가중치 사용 전 감사 필수, 확인 전에는 구조 참고만.
"""

def append_cmd(path, text, marker):
    # heredoc with unique delimiter
    return f"""if grep -q "{marker}" "{path}" 2>/dev/null; then echo "ALREADY {path}"; else cat >> "{path}" <<'QUEUE_EOF_20270101'
{text}
QUEUE_EOF_20270101
echo "APPENDED {path}"; fi; tail -n 5 "{path}" """

cmd = "\n".join([
    'echo ===MAIN===',
    append_cmd('/mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md', main_text, '심층 리서치 보강·추가 대안 큐 맨 뒤 추가'),
    'echo ===SUB1===',
    "ssh -o BatchMode=yes -o ConnectTimeout=10 sub1 bash -s <<'SSH_EOF'\n" + append_cmd('/mnt/data/suhlee/t-3d-space-20261230/queue_stage4_onward.md', sub1_text, '심층 리서치 보강·추가 대안 큐 맨 뒤 추가') + "\nSSH_EOF",
    'echo ===SUB2===',
    "ssh -o BatchMode=yes -o ConnectTimeout=10 sub2 bash -s <<'SSH_EOF'\n" + append_cmd('/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md', sub2_text, '심층 리서치 보강·추가 대안 큐 맨 뒤 추가') + "\nSSH_EOF",
])

args = {"deviceId": "3d5280c4-1d28-4832-b826-fbf8738a180b", "command": cmd, "timeout_ms": 60000}
p = pathlib.Path('/tmp/dc-queue-append-1046.json')
p.write_text(json.dumps(args, ensure_ascii=False))
out = subprocess.run(['python3', str(pathlib.Path.home()/'workspace/custom-connectors/custom.desktop-commander-remote/bin/client.py'),
                      'call-tool', '--name', 'start_process', '--arguments-file', str(p)],
                     capture_output=True, text=True, timeout=120)
print(out.stdout)
print(out.stderr)
