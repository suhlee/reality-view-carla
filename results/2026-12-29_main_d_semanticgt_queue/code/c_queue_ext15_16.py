#!/usr/bin/env python3
"""메인 큐 15·16번 확장 감시자 (2026-12-29 17:32 Lee 결정).

순서: C안 13번 예측 시맨틱 완료 + 14번 ViewNeXt 게이트 종료 뒤
15번 D안 재점검 -> 16번 시맨틱 GT 주는 실험.
15·16번은 진단 전용이다. 시맨틱 GT 결과가 좋아도 본선 후보로
승격하지 않는다. 삭제는 하지 않는다.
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
BACKUP = STATUS + ".bak-20261229-1732-d-semanticgt-queue"
REPORT = ["사진 GT|기준선|결과",
          "영상 GT|결과 H.264 1024x288 yuv420p 10fps faststart",
          "의견 보고", "깊이 Space 로그",
          "GitHub main-depth-camera 커밋",
          "배경 움직임 지표(프레임간 변화·처음-마지막 차이 GT 대비 %, 판정 참고·게이트 아님)",
          "진단 전용 명시, 채택·기본값 교체 금지"]
ITEMS = [
    {"order": 15,
     "name": "D안 재점검 (진단 전용)",
     "script": "d_recheck_pipeline.py",
     "status_file": "d-recheck-status.json",
     "state": "pending",
     "diagnostic_only": True,
     "design_memo": [
         "기존 D안 깊이센서 재실험 수치·조건·산출물 감사",
         "cond0 대조와 조건 강도 스윕 재계산",
         "기존 D안 라벨과 현재 cam1920 쌍 정렬 검사",
         "새 학습 없음, 삭제 없음",
     ],
     "report_required": REPORT},
    {"order": 16,
     "name": "시맨틱 GT 주는 실험 (진단 전용)",
     "script": "c_gtsem_pipeline.py",
     "status_file": "c-gtsem76-status.json",
     "state": "pending",
     "diagnostic_only": True,
     "design_memo": [
         "13번 예측 시맨틱의 GT 대응 실험: cam1920 68채널 + 시맨틱 GT 8그룹 = 76채널",
         "기준선 대표15 0.4898, 13번 예측 시맨틱 0.4881과 진단 비교",
         "정렬된 시맨틱 GT 수집이 없으면 blocked 게이트에서 정지",
         "실차 입력 불가, 채택·기본값 교체·본선 승격 금지",
     ],
     "report_required": REPORT},
]


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def load():
    try:
        with open(STATUS) as f:
            return json.load(f)
    except Exception:
        return None


def save(d):
    tmp = STATUS + ".ext15_16.tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATUS)


def ensure_items(st):
    items = st.setdefault("items", [])
    changed = False
    for spec in ITEMS:
        it = next((x for x in items if x.get("order") == spec["order"]),
                  None)
        if it is None:
            items.append(dict(spec))
            changed = True
            continue
        for key in ("name", "script", "status_file", "diagnostic_only",
                    "design_memo", "report_required"):
            if it.get(key) != spec[key]:
                it[key] = spec[key]
                changed = True
        if not it.get("state"):
            it["state"] = "pending"
            changed = True
    return changed


def item(st, order):
    return next((x for x in st.get("items", [])
                 if x.get("order") == order), None)


def predecessor_state(st):
    it13 = item(st, 13)
    it14 = item(st, 14)
    if not it13 or not it14:
        return "waiting"
    if it13.get("state") == "failed":
        return "held_13_failed"
    if it13.get("state") != "done":
        return "waiting"
    if it14.get("state") == "done":
        return "ready"
    if it14.get("state") == "failed" and \
            it14.get("pipeline_state") == "blocked_pending_checks":
        return "ready"
    if it14.get("state") in ("failed", "held_supervisor_failed"):
        return "held_14_failed"
    return "waiting"


def run_item(st, spec):
    it = item(st, spec["order"])
    if it.get("state") == "done":
        log("SKIP done", spec["order"], spec["name"])
        return "done"
    st["state"] = "running"
    st["current"] = spec["order"]
    it["state"] = "running"
    it["started"] = time.strftime("%F %T KST")
    save(st)
    log("START", spec["order"], spec["name"], spec["script"])
    r = subprocess.run([PY, spec["script"]], cwd=HOME)
    st2 = load() or st
    ensure_items(st2)
    it = item(st2, spec["order"])
    it["exit_code"] = r.returncode
    it["finished"] = time.strftime("%F %T KST")
    try:
        with open(os.path.join(HOME, spec["status_file"])) as f:
            it["pipeline_state"] = json.load(f).get("state")
    except Exception as e:
        it["pipeline_state"] = f"unreadable:{e}"
    if r.returncode == 0 and it["pipeline_state"] == "done":
        it["state"] = "done"
        result = "done"
    elif str(it["pipeline_state"]).startswith("blocked"):
        it["state"] = it["pipeline_state"]
        result = "blocked"
    else:
        it["state"] = "failed"
        result = "failed"
    st2["current"] = spec["order"] if result != "done" else None
    save(st2)
    st.clear()
    st.update(st2)
    log("FINISH", spec["order"], result, r.returncode,
        it["pipeline_state"])
    return result


def main():
    lock = open(os.path.join(HOME, "c-queue-ext15-16.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("ext15_16 already running, exit")
        return
    log("ext15_16 watcher start")
    while True:
        st = load()
        if st is None:
            time.sleep(5)
            continue
        changed = ensure_items(st)
        if changed:
            if not os.path.exists(BACKUP):
                shutil.copyfile(STATUS, BACKUP)
                log("status backup", BACKUP)
            # 앞 감독/감시자의 전이 저장과 경합 방지
            if time.time() - os.path.getmtime(STATUS) < 1:
                time.sleep(1)
                continue
            save(st)
            log("status15_16 pending ensured")
            st = load() or st
            ensure_items(st)
        pred = predecessor_state(st)
        if pred == "waiting":
            time.sleep(5)
            continue
        if pred.startswith("held"):
            for spec in ITEMS:
                it = item(st, spec["order"])
                if it.get("state") not in ("done",):
                    it["state"] = pred
            st["state"] = "stopped_on_failure"
            save(st)
            log("predecessor held", pred)
            return
        result15 = run_item(st, ITEMS[0])
        if result15 != "done":
            it16 = item(st, 16)
            if it16.get("state") not in ("done",):
                it16["state"] = "held_15_not_done"
            st["state"] = ("stopped_on_blocker" if result15 == "blocked"
                           else "stopped_on_failure")
            st["current"] = 15
            save(st)
            return
        result16 = run_item(st, ITEMS[1])
        if result16 == "done":
            st["state"] = "done"
            st["current"] = None
        elif result16 == "blocked":
            st["state"] = "stopped_on_blocker"
            st["current"] = 16
        else:
            st["state"] = "stopped_on_failure"
            st["current"] = 16
        save(st)
        log("ext15_16 finished", result16)
        return


if __name__ == "__main__":
    main()
