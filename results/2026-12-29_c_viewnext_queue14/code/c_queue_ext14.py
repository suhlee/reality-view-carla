#!/usr/bin/env python3
"""C안 보강 큐 14번 ViewNeXt 확장 감시자 (2026-12-29 08:41 Lee 결정).

실행 중인 감독(c_queue_supervisor.py, 1~13번)은 메모리 안 QUEUE로
돌고 있어 파일 수정만으로는 14번이 안 붙는다. 이 감시자는
1) 상태 파일에 14번 pending을 유지하고(감독이 전이 시 덮어쓰면
   다시 붙임, 파일이 5초 이상 안정됐을 때만),
2) 감독이 done으로 끝나면(13번 완료 후) 14번 파이프라인을 실행해
   상태 파일에 running/결과를 기록하고,
3) 감독이 실패로 멈추면 14번을 실행하지 않고 held로 기록한다.
14번은 큐 맨 마지막이다. 남은 순서 6,7,8,9,10,11,13,14.
"""
import fcntl
import json
import os
import subprocess
import time

HOME = os.path.expanduser("~/carla-work")
PY = os.path.join(HOME, "venv-sdxl/bin/python")
STATUS = os.path.join(HOME, "c-reinforce-queue-status.json")
ITEM14 = {"order": 14,
          "name": "ViewNeXt 카메라 가지 (MiniMax-H3 본체 동결, LoRA+카메라 가지)",
          "script": "c_viewnext_pipeline.py",
          "status_file": "c-viewnext-status.json",
          "state": "pending",
          "design_memo": [
              "MiniMax-H3 본체 동결, LoRA+카메라 가지 학습",
              "가중치 라이선스 미표기 확인 필요",
              "어안·깊이 조건 입력 자리 확인 필요",
              "기준선 cam1920 대표15 SSIM 0.4898",
              "게이트 대표15 ΔSSIM >= +0.01, 엣지 유지 80% 이상, 표시50 하락 없음",
          ],
          "report_required": ["사진 GT|기준선|결과",
                              "영상 GT|결과 H.264 1024x288 yuv420p faststart",
                              "의견 보고", "깊이 Space 로그",
                              "GitHub main-depth-camera 커밋",
                              "배경 움직임 지표(프레임간 변화·처음-마지막 차이 GT 대비 %, 판정 참고·게이트 아님)"]}


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def load():
    try:
        return json.load(open(STATUS))
    except Exception:
        return None


def save(d):
    tmp = STATUS + ".ext14.tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATUS)


def ensure14(state=None):
    st = load()
    if st is None:
        return None
    items = st.get("items", [])
    it = next((x for x in items if x.get("order") == 14), None)
    changed = False
    if it is None:
        it = dict(ITEM14)
        items.append(it)
        st["items"] = items
        changed = True
    else:
        for k in ("name", "script", "status_file", "design_memo",
                  "report_required"):
            if it.get(k) != ITEM14[k]:
                it[k] = ITEM14[k]
                changed = True
    if state and it.get("state") != state:
        it["state"] = state
        changed = True
    if changed:
        # 감독 전이 저장과 경합 방지: 파일이 안정됐을 때만 쓴다
        if time.time() - os.path.getmtime(STATUS) < 1:
            return st
        save(st)
        log("status14", it["state"])
    return st


def main():
    lock = open(os.path.join(HOME, "c-queue-ext14.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("ext14 already running, exit")
        return
    log("ext14 watcher start")
    while True:
        st = ensure14()
        if st is None:
            time.sleep(5)
            continue
        state = st.get("state")
        if state == "stopped_on_failure":
            ensure14("held_supervisor_failed")
            log("supervisor failed, 14 held")
            return
        if state == "done":
            it = next(x for x in st["items"] if x.get("order") == 14)
            if it.get("state") == "done":
                log("14 already done")
                return
            st["state"] = "running"
            st["current"] = 14
            it["state"] = "running"
            it["started"] = time.strftime("%F %T KST")
            save(st)
            log("START 14 viewnext")
            r = subprocess.run([PY, "c_viewnext_pipeline.py"], cwd=HOME)
            st = load() or st
            it = next(x for x in st["items"] if x.get("order") == 14)
            it["exit_code"] = r.returncode
            it["finished"] = time.strftime("%F %T KST")
            try:
                d = json.load(open(os.path.join(HOME,
                                                "c-viewnext-status.json")))
                it["pipeline_state"] = d.get("state")
            except Exception as e:
                it["pipeline_state"] = f"unreadable:{e}"
            ok = r.returncode == 0 and it["pipeline_state"] == "done"
            it["state"] = "done" if ok else "failed"
            st["state"] = "done" if ok else "stopped_on_failure"
            st["current"] = None if ok else 14
            save(st)
            log("14 finished", it["state"], r.returncode,
                it["pipeline_state"])
            return
        time.sleep(5)


if __name__ == "__main__":
    main()
