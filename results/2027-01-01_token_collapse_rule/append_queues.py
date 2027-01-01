#!/usr/bin/env python3
"""Append condition-token-collapse prevention rule to main/sub1/sub2 queues.
Run on main server (main-server); subs reached via ssh aliases.
Idempotent: skips a queue if the marker already exists.
"""
import subprocess
import sys

MARKER = "조건 토큰 붕괴 방지 공통 규칙 (Lee 지시 2027-01-01 11:53 KST)"

TEXT = f"""

## {MARKER}

Lee 지시: 조건 토큰 붕괴 방지를 고려해서 앞으로 모든 실험을 한다. 실행 중인 팔은 중단하지 않고 다음 팔부터 적용한다.

배경: O2 FLUX 병렬(geometry cosine 1.0)과 V2 raw+geometry(geometry cosine 0.99917, pose cosine 0.99985, geometry/pose gradient가 raw의 약 1/17)에서 조건 토큰 구분이 붕괴해, 맞는 조건과 먼 장면 조건이 거의 같아졌고 remove/far-shuffle = fusion으로 입력 사용 증거가 없었다. 고치기로 한 보강이 반영된 실험에서도 발생했으므로, 구현이 실제로 토큰 구분을 살리는지 본학습 전에 반드시 확인한다.

필수 적용:
1. geometry 진단 통과 조합을 그대로 적용한다: base RGB 포함 + xy embedding + LayerNorm + token centering + far-scene InfoNCE 0.5만, geometry aux 재구성 손실 제외.
2. centering 적용 순서·범위를 구현에서 직접 확인한다. V2 중복 구현에서 geometry cosine 0.79176이 나온 사례가 있어, centering/LayerNorm/xy embedding 순서 차이가 붕괴 원인이 될 수 있다. 순서가 다르면 통과 조합 순서로 맞추고 재측정한다.
3. 본학습 전 진단을 모든 branch(raw/geometry/pose/시간/진단)에 대해 측정·기록한다: correct vs far-shuffle cosine, branch gradient 비율(주손실 기준), attention entropy, 8장면 overfit probe, far-shuffle gap.
   - 통과 기준(진단 기준, Lee 게이트 아님): cosine ≤ 0.95, branch gradient 비율 0.2~5.0, attention entropy 정규화 ≤ 0.95, overfit 손실 감소 ≥ 30%, far-shuffle gap ≥ 0.005 L1.
   - cosine이 0.99 이상이거나 gradient 비율이 기준 밖이면 그대로 본학습에 들어가지 않는다. centering 순서, xy embedding 위치, token 정규화, InfoNCE 적용 범위를 고쳐 토큰 구분을 살린 뒤 재측정하고, 그래도 안 되면 그 사실을 결과에 명시하고 진행 여부를 판단한다.
4. 모든 토큰에 위치 정보를 넣는다: patch xy, camera ray, 카메라 위치·자세, yaw sin/cos, 시간, modality embedding. geometry는 출력 화면(또는 아틀라스)에 정렬해 투영한다.
5. branch dropout과 far-shuffle hard-negative 대조를 유지하고, 주입 RMS/hidden RMS 비율을 층별로 기록한다. InfoNCE 가중치를 올릴 때는 장면 정체성만 배우지 않도록 branch gradient를 계속 기록한다.
6. 최종 판정은 변하지 않는다: fusion이 remove와 far-shuffle을 모두 이길 때만 입력 사용 증거로 인정한다. 게이트는 대표15 ΔSSIM ≥ +0.01, 엣지 유지 80%, 표시50 하락 없음.
7. base RGB가 없거나 비중이 낮은 안(X/X2 등)과 출력 정렬 조건이 바뀌는 안은 진단 통과 조합을 그대로 가정하지 말고 본학습 전 진단을 그 조건에서 재측정한다.
"""

MAIN_Q = "/mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md"
SUB1_Q = "/mnt/data/suhlee/t-3d-space-20261230/queue_stage4_onward.md"
SUB2_Q = "/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md"


def run(cmd, inp=None):
    r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=120)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def append_local(path):
    rc, out, _ = run(["grep", "-c", MARKER, path])
    if out and out != "0":
        print(f"MAIN SKIP already present count={out}")
    else:
        with open(path, "a", encoding="utf-8") as f:
            f.write(TEXT)
        print("MAIN APPENDED")
    rc, out, err = run(["grep", "-n", MARKER, path])
    print("MAIN grep:", out or err)
    rc, out, _ = run(["wc", "-l", path])
    print("MAIN lines:", out)


def append_remote(alias, path, label):
    rc, out, err = run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                        alias, f"grep -c '{MARKER}' {path} || true"])
    if out and out != "0":
        print(f"{label} SKIP already present count={out}")
    else:
        rc, out, err = run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                            alias, f"cat >> {path}"], inp=TEXT)
        if rc != 0:
            print(f"{label} APPEND FAILED rc={rc} err={err}")
            return
        print(f"{label} APPENDED")
    rc, out, err = run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                        alias, f"grep -n '{MARKER}' {path}; wc -l {path}"])
    print(f"{label} grep:", out or err)


append_local(MAIN_Q)
append_remote("sub1", SUB1_Q, "SUB1")
append_remote("sub2", SUB2_Q, "SUB2")
print("DONE")
