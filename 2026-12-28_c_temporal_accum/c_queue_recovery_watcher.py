#!/usr/bin/env python3
"""메인 C안 보강 큐 감독 정합 복구 감시자 (2026-12-29).

상황: 감독은 2번 최초 실행 CUDA OOM(12-28 22:51)으로
stopped_on_failure 정지. 2번 파이프라인은 23:42 별도 재시작돼
실행 중. 12번 깊이 해상도는 별도 실행돼 01:52 완료됐으나
카메라1920 설계가 아닌 구 조건(RGB1280 축소 DINO, c-direct 재사용,
전 팔 학습, 교차 960/1920)이었다. 13번은 held 기록 후 감시자 종료.

이 감시자는 실행 중 2번을 방해하지 않고:
1) 상태에 12번 done(설계 불일치 기록), 13번 pending을 반영하고
2) 2번 파이프라인 완료(state=done + summary)를 기다려
   전 팔 결과를 큐 상태에 반영한 뒤
3) 감독을 재시작해 3번부터 순서대로 자동 전이시킨다.
감독은 재개 정합 패치로 done 항목(1,2,12)을 건너뛴다.
"""
import fcntl, json, os, subprocess, time

HOME = os.path.expanduser("~/carla-work")
PY = os.path.join(HOME, "venv-sdxl/bin/python")
STATUS = os.path.join(HOME, "c-reinforce-queue-status.json")
REPORT = ["사진 GT|기준선|결과",
          "영상 GT|결과 H.264 1024x288 yuv420p faststart",
          "의견 보고", "깊이 Space 로그",
          "GitHub main-depth-camera 커밋",
          "배경 움직임 지표(프레임간 변화·처음-마지막 차이 GT 대비 %, 판정 참고·게이트 아님)"]
ITEM13 = {"order": 13, "name": "예측 시맨틱 지도 채널 추가",
          "script": "c_predsem_pipeline.py",
          "status_file": "c-predsem76-status.json",
          "state": "pending", "report_required": list(REPORT)}
NOTE12 = ("별도 실행 완료(2026-12-29 01:52)이나 카메라1920 설계와 "
          "조건이 다름: RGB를 1280으로 축소해 DINO/조건 입력, "
          "DINO raw/PCA는 c-direct 재사용, 640 팔도 새로 학습, "
          "교차 스왑은 960학습+1920조건/1920학습+960조건. "
          "설계(c-depthres-cam1920-design.md)는 카메라1920 고정, "
          "DINO 입력 756x560, 640 팔은 cam1920 기준선 재사용, "
          "교차 640/1920이었다. 중복 실행 방지를 위해 done으로 "
          "반영하되 카메라1920 조건 검증으로는 미완료로 기록한다.")

def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)

def load(path=STATUS):
    try:
        return json.load(open(path))
    except Exception:
        return None

def save(d):
    tmp = STATUS + ".recovery.tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATUS)

def item(st, order):
    return next((x for x in st.get("items", [])
                 if str(x.get("order")) == str(order)), None)

def reconcile_initial():
    st = load()
    if st is None:
        raise RuntimeError("queue status unreadable")
    st["state"] = "waiting_recovery_item2"
    st["current"] = 2
    st["held"] = []
    st["recovery"] = {
        "started": time.strftime("%F %T KST"),
        "reason": "supervisor stopped_on_failure at item2 CUDA OOM "
                  "2026-12-28 22:51; item2 rerun separately from "
                  "23:42; item12 completed separately 2026-12-29 "
                  "01:52 under old condition; item13 held",
    }
    it2 = item(st, 2)
    if it2 is not None and it2.get("state") != "done":
        it2["state"] = "running_recovery"
        it2["recovery_note"] = ("최초 실행 CUDA OOM 실패 후 23:42 "
                                "별도 재실행 중, 완료 대기")
        it2.pop("exit_code", None)
        it2.pop("finished", None)
    it12 = item(st, 12)
    if it12 is not None:
        summ = load(os.path.join(HOME, "c-depthres-summary.json")) or {}
        it12["state"] = "done"
        it12["finished"] = "2026-12-29 01:52:05 KST"
        it12["pipeline_state"] = "done"
        it12["exit_code"] = 0
        it12["design_mismatch_note"] = NOTE12
        it12["result_summary"] = {
            k: ({"rep15_cond0.6": v.get("rep15_cond0.6"),
                 "cond_gain": v.get("cond_gain"),
                 "edge_cond0.6": v.get("edge_cond0.6"),
                 "disp50_ssim": (v.get("disp50") or {}).get("ssim")}
                if isinstance(v, dict) else v)
            for k, v in summ.items()
            if k in ("depth640", "depth960", "depth1920",
                     "cross_960train_1920cond",
                     "cross_1920train_960cond")}
        it12["summary_file"] = "c-depthres-summary.json"
        it12["media_dir"] = "c-depthres-media"
    if item(st, 13) is None:
        st["items"].append(dict(ITEM13))
    else:
        it13 = item(st, 13)
        if it13.get("state") != "done":
            it13["state"] = "pending"
            rr = it13.setdefault("report_required", [])
            for x in REPORT:
                if x not in rr:
                    rr.append(x)
    save(st)
    log("reconciled initial: 2 running_recovery, 12 done(mismatch), "
        "13 pending")
    return st

def item2_done():
    d = load(os.path.join(HOME, "c-accum4-status.json"))
    summ = load(os.path.join(HOME, "c-accum4-summary.json"))
    return d, summ, bool(d and d.get("state") == "done" and summ)

def main():
    lock = open(os.path.join(HOME, "c-queue-recovery.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("recovery watcher already running, exit")
        return
    log("recovery watcher start")
    reconcile_initial()
    while True:
        d, summ, done = item2_done()
        if done:
            break
        # 파이프라인 프로세스가 사라졌는데 done이 아니면 실패로 기록
        r = subprocess.run(["pgrep", "-f", "c_temporal_accum_pipeline.py"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            time.sleep(30)
            d, summ, done = item2_done()
            if done:
                break
            r = subprocess.run(
                ["pgrep", "-f", "c_temporal_accum_pipeline.py"],
                capture_output=True, text=True)
            if r.returncode != 0:
                st = load()
                it2 = item(st, 2)
                it2["state"] = "failed"
                it2["pipeline_state"] = (d or {}).get("state")
                st["state"] = "stopped_on_failure"
                st["current"] = 2
                save(st)
                log("item2 process gone without done, queue stopped")
                return
        time.sleep(60)
    st = load()
    it2 = item(st, 2)
    arms = {}
    for name, arm in (summ.get("arms") or {}).items():
        if isinstance(arm, dict):
            arms[name] = {
                "rep15_cond0": arm.get("rep15_cond0"),
                "rep15_cond0.6": arm.get("rep15_cond0.6"),
                "cond_gain": arm.get("cond_gain"),
                "edge_cond0.6": arm.get("edge_cond0.6"),
                "psnr_cond0.6": arm.get("psnr_cond0.6"),
                "disp50_ssim": (arm.get("disp50") or {}).get("ssim"),
                "delta_vs_cam1920": arm.get("delta_vs_cam1920"),
                "gate_pass": arm.get("gate_pass"),
                "adopt_pass": arm.get("adopt_pass"),
                "background_motion": arm.get("background_motion"),
            }
    it2["state"] = "done"
    it2["pipeline_state"] = "done"
    it2["exit_code"] = 0
    it2["finished"] = time.strftime("%F %T KST")
    it2["result_summary"] = {
        "baseline_cam1920": summ.get("baseline_cam1920"),
        "arms": arms,
        "cross_cam1920train": summ.get("cross_cam1920train"),
        "background_motion": summ.get("background_motion"),
    }
    it2["summary_file"] = "c-accum4-summary.json"
    st["state"] = "running"
    st["current"] = 3
    save(st)
    log("item2 done reflected, restarting supervisor from item3")
    with open(os.path.join(HOME, "c-reinforce-queue.log"), "a") as lf:
        p = subprocess.Popen([PY, "c_queue_supervisor.py"], cwd=HOME,
                             stdout=lf, stderr=subprocess.STDOUT,
                             start_new_session=True)
    log("supervisor restarted pid", p.pid)
    with open(os.path.join(HOME, "c-queue-recovery-supervisor.pid"),
              "w") as f:
        f.write(str(p.pid))

if __name__ == "__main__":
    main()
