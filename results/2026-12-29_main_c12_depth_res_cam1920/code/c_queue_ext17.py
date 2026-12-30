#!/usr/bin/env python3
"""메인 큐 17번 확장 감시자 (2026-12-29 20:00 Lee 결정).

12번 깊이 해상도 검증 카메라1920 조건 재검증을 16번(시맨틱 GT 진단)
뒤 마지막(17번)에 등록하고 대기한다. 기존 12번 별도 실행은 RGB1280
조건이라 설계와 달라 미완료였다.

규칙:
- 상태 파일 백업 후 수정, 17번 멱등 등록(중복 방지), 16번 항목 무변경.
- 16번이 큐에서 done이고 16번 수집/파이프라인·CARLA 프로세스가 없고
  GPU 사용량 1500MiB 미만일 때만 17번 파이프라인을 시작한다.
  16번 blocked(정렬 수집 진행 중)는 종료 사유가 아니라 대기 사유다.
  16번 failed/held면 17번을 held로 두고 감시자를 종료한다.
- 삭제 금지. 사진·영상·의견 초안은 파이프라인이 자동 산출하고,
  의견 보고·깊이 Space 로그·main-depth-camera 커밋은 완료 후 수동
  체크리스트로 남긴다.
"""
import fcntl
import json
import os
import shutil
import subprocess
import time

HOME = os.path.expanduser("~/carla-work")
PY = os.path.join(HOME, "venv-sdxl/bin/python")
STATUS = os.path.join(HOME, "c-reinforce-queue-status.json")
BACKUP = STATUS + ".bak-20261229-2000-c12-depthres-rerun-queue"
ORDER_RULE_ADD = (" + 17번 12번 깊이 해상도 검증 카메라1920 조건 "
                  "재검증(2026-12-29 20:00 결정, 16번 뒤 마지막)")
REPORT = ["사진 GT|기준선|최선팔",
          "사진 GT|깊이640|깊이960|깊이1920 (보조)",
          "영상 GT|최선팔 H.264 1024x288 yuv420p 10fps faststart",
          "의견 보고",
          "깊이 Space 로그",
          "GitHub main-depth-camera 커밋",
          "배경 움직임 지표(프레임간 변화·처음-마지막 차이 GT 대비 %, "
          "판정 참고·게이트 아님)"]
SPEC = {"order": 17,
        "name": "12번 깊이 해상도 검증 카메라1920 조건 재검증 "
                "(640 vs 960 vs 1920)",
        "script": "c_depthres_cam1920_rerun_pipeline.py",
        "status_file": "c-depthres-cam1920-rerun-status.json",
        "state": "pending",
        "design_memo": [
            "Lee 2026-12-29 20:00 결정, 16번 뒤 마지막",
            "기존 12번 별도 실행은 RGB1280 조건이라 미완료: "
            "640 0.4893/960 0.4929/1920 0.4909, 교차 960/1920",
            "카메라1920 고정, DINO 입력 756x560 고정, 깊이만 "
            "640/960/1920 단일 변수, 640 팔은 cam1920 기준선 재사용",
            "기준선 대표15 0.4898, 조건이득 +0.0260, 엣지 0.2914, "
            "표시50 0.4194, 조건 68채널, 303쌍/2424스텝/seed0",
            "교차 640학습+1920조건 / 1920학습+640조건, "
            "대표15/표시50/배경움직임/엣지/PSNR",
            "게이트 ΔSSIM>=+0.01, 엣지유지 80%, 표시50 하락 없음",
            "시맨틱 GT 입력 금지, 삭제 금지, 16번 방해·GPU 경합 금지",
        ],
        "report_required": REPORT}
SPEC_KEYS = ("name", "script", "status_file", "design_memo",
             "report_required")


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def load():
    try:
        with open(STATUS) as f:
            return json.load(f)
    except Exception:
        return None


def save(d):
    tmp = STATUS + ".ext17.tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATUS)


def item(st, order):
    return next((x for x in st.get("items", [])
                 if x.get("order") == order), None)


def ensure_item17(st):
    """17번 멱등 등록. 다른 항목(특히 16번)은 건드리지 않는다."""
    items = st.setdefault("items", [])
    changed = False
    it = item(st, 17)
    if it is None:
        items.append(dict(SPEC))
        changed = True
    else:
        for key in SPEC_KEYS:
            if it.get(key) != SPEC[key]:
                it[key] = SPEC[key]
                changed = True
        if not it.get("state"):
            it["state"] = "pending"
            changed = True
    rule = st.get("order_rule", "")
    if "17번 12번 깊이 해상도" not in rule:
        st["order_rule"] = rule + ORDER_RULE_ADD
        changed = True
    return changed


def busy_processes():
    r = subprocess.run(
        ["pgrep", "-af",
         "CarlaUnreal|c_gtsem_|c_gtsem_pipeline.py|"
         "c_queue_supervisor.py|c_predsem_pipeline.py|"
         "c_viewnext_pipeline.py|c_depthres_cam1920_rerun_pipeline.py"],
        capture_output=True, text=True)
    lines = [ln for ln in r.stdout.strip().splitlines()
             if ln and "c_queue_ext17.py" not in ln]
    return lines


def gpu_used_mib():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True)
    try:
        return int(r.stdout.strip())
    except Exception:
        return 99999


def predecessor_state(st):
    it16 = item(st, 16)
    if it16 is None:
        return "waiting_16_missing"
    state = it16.get("state", "")
    if state == "done":
        return "ready"
    if state in ("failed", "held_supervisor_failed") or \
            state.startswith("held"):
        return "held_16_failed"
    # blocked_pending_aligned_semantic_collection 등: 수집 진행 중 대기
    return f"waiting_16_{state or 'unknown'}"


def main():
    lock = open(os.path.join(HOME, "c-queue-ext17.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("ext17 already running, exit")
        return
    log("ext17 watcher start: item17 after item16, last")
    last_reason = None
    while True:
        st = load()
        if st is None:
            time.sleep(5)
            continue
        if ensure_item17(st):
            if not os.path.exists(BACKUP):
                shutil.copyfile(STATUS, BACKUP)
                log("status backup", BACKUP)
            # 다른 작성자의 전이 저장과 경합 방지
            if time.time() - os.path.getmtime(STATUS) < 1:
                time.sleep(1)
                continue
            save(st)
            log("item17 registered (idempotent)")
            st = load() or st
            ensure_item17(st)
        it17 = item(st, 17)
        if it17.get("state") == "done":
            log("item17 already done, exit")
            return
        pred = predecessor_state(st)
        if pred == "held_16_failed":
            if it17.get("state") not in ("done",):
                it17["state"] = "held_16_failed"
                it17["waiting_reason"] = pred
                save(st)
            log("predecessor held, exit", pred)
            return
        if pred != "ready":
            reason = pred
            if reason != last_reason:
                it17["waiting_reason"] = reason
                save(st)
                log("waiting", reason)
                last_reason = reason
            time.sleep(30)
            continue
        busy = busy_processes()
        used = gpu_used_mib()
        if busy or used >= 1500:
            reason = f"waiting_gpu used={used}MiB busy={len(busy)}"
            if reason != last_reason:
                it17["waiting_reason"] = reason
                save(st)
                log("waiting", reason, busy[:3])
                last_reason = reason
            time.sleep(60)
            continue
        # --- 17번 실행 ---
        st["state"] = "running"
        st["current"] = 17
        it17["state"] = "running"
        it17["started"] = time.strftime("%F %T KST")
        it17.pop("waiting_reason", None)
        save(st)
        log("START 17", SPEC["name"], SPEC["script"])
        r = subprocess.run([PY, SPEC["script"]], cwd=HOME)
        st2 = load() or st
        ensure_item17(st2)
        it17 = item(st2, 17)
        it17["exit_code"] = r.returncode
        it17["finished"] = time.strftime("%F %T KST")
        try:
            with open(os.path.join(HOME, SPEC["status_file"])) as f:
                pipe = json.load(f)
            it17["pipeline_state"] = pipe.get("state")
            if pipe.get("best_arm") is not None:
                it17["best_arm"] = pipe["best_arm"]
            if pipe.get("gate_vs_640") is not None:
                it17["gate_vs_640"] = pipe["gate_vs_640"]
            if pipe.get("report_checklist") is not None:
                it17["report_checklist"] = pipe["report_checklist"]
            if pipe.get("media") is not None:
                it17["media"] = pipe["media"]
        except Exception as e:
            it17["pipeline_state"] = f"unreadable:{e}"
        if r.returncode == 0 and it17["pipeline_state"] == "done":
            it17["state"] = "done"
            st2["state"] = "done"
            st2["current"] = None
            result = "done"
        else:
            it17["state"] = "failed"
            st2["state"] = "stopped_on_failure"
            st2["current"] = 17
            result = "failed"
        save(st2)
        log("FINISH 17", result, r.returncode, it17["pipeline_state"],
            "manual follow-up: opinion report, Space log, "
            "main-depth-camera commit")
        return


if __name__ == "__main__":
    main()
