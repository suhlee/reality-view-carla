#!/usr/bin/env python3
"""메인 C안 보강 큐 감독 (2026-12-28 순서 수정).

Lee 승인 10개 항목 + 11번째 전면 보강 144채널(2026-12-28 18:14 Lee 결정)을 엄격히 하나씩 순서대로 실행한다.
다음 항목 프로세스는 앞 항목이 종료(done)한 뒤에만 생성된다.
전면 보강 144채널은 10번 완료 후에만, 깊이 해상도 검증 카메라1920 조건(12번, 2026-12-28 18:31 Lee 결정)은
11번 완료 후에만 시작한다. 13번 예측 시맨틱(2026-12-28 19:41 Lee 결정)은 12번 완료 후에만 시작하며, 실행 중인 감독에는 c_queue_ext13.py 감시자가 붙인다. 앞 항목 실패 시 감독이 멈추고 뒤 항목도 시작하지 않는다.
기존 c512 학습은 건드리지 않는다: 1번 파이프라인 자체 게이트가
c512 프로세스 종료 + GPU<1500MiB를 기다린다.
조건: 깊이센서 모드, 어안4+깊이센서, 의미 정답 사용 금지,
Model3 자차, 후방 8m/상방 5m (각 파이프라인 기존 조건 그대로).
각 항목 완료 시 보고 의무(사진 GT|기준선|결과, 영상 GT|결과
H.264 1024x288, 의견, 깊이 Space 로그, GitHub main-depth-camera
커밋)는 에이전트 담당이며 status의 report_required에 남긴다.
"""
import fcntl, json, os, subprocess, sys, time

HOME = os.path.expanduser("~/carla-work")
PY = os.path.join(HOME, "venv-sdxl/bin/python")
STATUS = os.path.join(HOME, "c-reinforce-queue-status.json")
QUEUE = [
    (1, "색 지도 채널 추가", "c_color_pipeline.py", "c-color72-status.json"),
    (2, "과거 프레임 누적", "c_temporal_accum_pipeline.py", "c-accum4-status.json"),
    (3, "깊이 지도 채널 추가", "c_depthmap_pipeline.py", "c-depthmap75-status.json"),
    (4, "데이터·스텝 확장(cam1920 조건 스텝2배)", "c_cam1920_step2x_pipeline.py", "c-cam1920-step2x-status.json"),
    ("5-6", "시간 입력 5a/5b/5c -> DINO 입력 축소 안 하기", "c_time_dino_pipeline.py", "c-time-dino-status.json"),
    ("7-8", "PCA 압축 안 하기 -> DINO 중간 모델", "c_nopca_vitb_pipeline.py", "c-nopca-vitb-status.json"),
    (9, "DINO 큰 모델", "c_dinol_pipeline.py", "c-dinol-status.json"),
    (10, "DINO 아주 큰 모델", "c_dinog_pipeline.py", "c-dinog-status.json"),
    (11, "전면 보강 144채널", "c_reinforce_pipeline.py", "c-reinforce144-status.json"),
    (12, "깊이 해상도 검증 카메라1920 조건(640 vs 960 vs 1920)", "c_depthres_cam1920_pipeline.py", "c-depthres-status.json"),
    (13, "예측 시맨틱 지도 채널 추가", "c_predsem_pipeline.py", "c-predsem76-status.json"),
]
REPORT = ["사진 GT|기준선|결과", "영상 GT|결과 H.264 1024x288 yuv420p faststart",
          "의견 보고", "깊이 Space 로그", "GitHub main-depth-camera 커밋", "배경 움직임 지표(프레임간 변화·처음-마지막 차이 GT 대비 %, 판정 참고·게이트 아님)"]
REPORT12 = ["사진 GT|깊이640|깊이960|깊이1920", "영상 GT|결과 H.264 1024x288 yuv420p 10fps faststart",
            "의견 보고", "깊이 Space 로그", "GitHub main-depth-camera 커밋", "배경 움직임 지표(프레임간 변화·처음-마지막 차이 GT 대비 %, 판정 참고·게이트 아님)"]

def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)

def save(d):
    tmp = STATUS + ".supervisor.tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATUS)

def main():
    lock = open(os.path.join(HOME, "c-reinforce-queue.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("supervisor already running, exit"); return
    # 재개 정합(2026-12-29 복구): 기존 상태 파일이 있으면 done 항목을
    # 보존하고 건너뛴다. 상태 초기화로 완료 항목이 중복 실행되는 것을 막는다.
    try:
        prev = json.load(open(STATUS))
    except Exception:
        prev = {}
    prev_items = {str(x.get("order")): x for x in prev.get("items", [])}
    items = []
    for o, n, s, sf in QUEUE:
        old = dict(prev_items.get(str(o), {}))
        rr = list(REPORT12 if o == 12 else REPORT)
        for x in old.get("report_required", []):
            if x not in rr:
                rr.append(x)
        it = dict(old)
        it.update({"order": o, "name": n, "script": s, "status_file": sf,
                   "report_required": rr})
        if old.get("state") != "done":
            it["state"] = "pending"
            for k in ("exit_code", "finished", "pipeline_state"):
                it.pop(k, None)
        items.append(it)
    st = dict(prev)
    st.update({"state": "running",
               "started": prev.get("started") or time.strftime("%F %T KST"),
               "recovered_at": time.strftime("%F %T KST"),
               "order_rule": "Lee 2026-12-28 승인 10개 항목 + 11번 전면 보강 144채널(18:14 결정) + 12번 깊이 해상도 검증 카메라1920 조건(18:31 결정) + 13번 예측 시맨틱 지도 채널 추가(19:41 결정) 엄격 순서, 앞 항목 done 전 다음 시작 금지, 실패 시 감독 정지",
               "held": prev.get("held", []),
               "items": items})
    save(st)
    for it, (o, n, script, sf) in zip(st["items"], QUEUE):
        if it.get("state") == "done":
            log("SKIP done", o, n)
            continue
        it["state"] = "running"
        it["started"] = time.strftime("%F %T KST")
        st["current"] = o
        save(st)
        log("START", o, n, script)
        cmd = ["bash", script] if script.endswith(".sh") else [PY, script]
        r = subprocess.run(cmd, cwd=HOME)
        it["exit_code"] = r.returncode
        it["finished"] = time.strftime("%F %T KST")
        try:
            _d = json.load(open(os.path.join(HOME, sf)))
            it["pipeline_state"] = _d.get("state") or _d.get("stage")
        except Exception as e:
            it["pipeline_state"] = f"unreadable:{e}"
        if r.returncode != 0 or it["pipeline_state"] != "done":
            it["state"] = "failed"
            st["state"] = "stopped_on_failure"
            save(st)
            log("STOP failure", o, "exit", r.returncode, it["pipeline_state"])
            return
        it["state"] = "done"
        save(st)
        log("DONE", o, n)
    st["state"] = "done"
    st["current"] = None
    save(st)
    log("QUEUE ALL DONE")

if __name__ == "__main__":
    main()
