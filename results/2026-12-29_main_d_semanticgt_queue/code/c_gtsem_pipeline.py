#!/usr/bin/env python3
"""메인 큐 16번 시맨틱 GT 주는 실험 (2026-12-29 Lee 결정).

13번 예측 시맨틱의 GT 대응 진단 실험이다. cam1920 C안 68채널에
CARLA 시맨틱 GT 8그룹 one-hot을 추가해 76채널로 학습한다.
실차에서는 얻을 수 없는 입력이므로 진단 전용이며, 결과가 좋아도
채택·기본값 교체·본선 승격을 하지 않는다.

정렬된 시맨틱 수집이 없으면 잘못된 비교를 막기 위해
blocked_pending_aligned_semantic_collection으로 종료한다.
삭제는 하지 않는다.
"""
import fcntl
import json
import math
import os
import statistics as st
import subprocess
import time

HOME = os.path.expanduser("~/carla-work")
PY = os.path.join(HOME, "venv-sdxl/bin/python")
DS = "b-depth1920-dataset"
CACHE = "c-cam1920-cache"
DATA_ROOT = "/mnt/data/c-depth1920-data"
SEMANTIC_ROOT = "/mnt/data/c-gtsem1920-data"
PREP = "/mnt/data/c-gtsem1920-prep"
ARM = "gtsem76"
STATUS = os.path.join(HOME, "c-gtsem76-status.json")
IDS = ("town15_clear_frame_000010,town15_clear_frame_000082,"
       "town15_clear_frame_000124,town15_clear_frame_000163,"
       "town15_clear_frame_000205,town15_clear_frame_000247,"
       "town10_rain_frame_000010,town10_rain_frame_000037,"
       "town10_rain_frame_000064,town10_rain_frame_000094,"
       "town10_rain_frame_000121,town10_rain_frame_000154,"
       "town10_clear_frame_000010,town12_clear_frame_000034,"
       "town12_cloudy_frame_000199")
BASELINE = {"rep15_cond0": 0.4638, "rep15_cond0.6": 0.4898,
            "cond_gain": 0.0260, "edge_cond0.6": 0.2914,
            "psnr_cond0.6": 17.46, "disp50_ssim": 0.4194}
PREDSEM13 = {"rep15_cond0": 0.4690, "rep15_cond0.6": 0.4881,
             "cond_gain": 0.0191, "edge_cond0.6": 0.3019,
             "psnr_cond0.6": 17.689, "disp50_ssim": 0.4117}
CAMERAS = ("front", "left", "right", "rear")


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def save_status(d):
    tmp = STATUS + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATUS)


def run(cmd, tag):
    log("RUN", tag)
    r = subprocess.run(cmd, cwd=HOME)
    log("EXIT", tag, r.returncode)
    if r.returncode != 0:
        raise RuntimeError(f"{tag} failed exit={r.returncode}")


def yaw_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def alignment_gate():
    pairs = json.load(open(os.path.join(HOME, DS,
                                        "manifest.json")))["pairs"]
    missing = []
    max_pos = 0.0
    max_yaw = 0.0
    checked = 0
    for q in pairs:
        frame = "frame_%06d" % q["source_frame_index"]
        sem_dir = os.path.join(SEMANTIC_ROOT, q["run"], frame)
        cur_dir = os.path.join(DATA_ROOT, q["run"], frame)
        needed = [os.path.join(sem_dir, name + "_semantic.png")
                  for name in CAMERAS]
        needed.append(os.path.join(sem_dir, "meta.json"))
        if not all(os.path.exists(p) for p in needed):
            missing.append(q["id"])
            continue
        try:
            a = json.load(open(os.path.join(cur_dir, "meta.json")))
            b = json.load(open(os.path.join(sem_dir, "meta.json")))
            pos = math.hypot(
                a["ego_location"]["x"] - b["ego_location"]["x"],
                a["ego_location"]["y"] - b["ego_location"]["y"])
            yaw = yaw_diff(a["ego_rotation"]["yaw"],
                           b["ego_rotation"]["yaw"])
        except Exception:
            missing.append(q["id"])
            continue
        checked += 1
        max_pos = max(max_pos, pos)
        max_yaw = max(max_yaw, yaw)
    ok = not missing and checked == len(pairs) and max_pos <= 0.1 \
        and max_yaw <= 0.1
    return {
        "ok": ok,
        "semantic_root": SEMANTIC_ROOT,
        "pairs": len(pairs),
        "checked": checked,
        "missing_count": len(missing),
        "missing_first20": missing[:20],
        "max_pos_diff_m": round(max_pos, 4),
        "max_yaw_diff_deg": round(max_yaw, 4),
        "tolerance": {"pos_m": 0.1, "yaw_deg": 0.1},
    }


def disp_ids():
    m = json.load(open(os.path.join(HOME, DS, "manifest.json")))["pairs"]
    return ",".join([p["id"] for p in m if p["split"] == "disp"][30:80])


def agg_file(path):
    import sys
    sys.path.insert(0, HOME)
    from c_reverify import agg
    return agg(json.load(open(path)))


def ev(out, train_out, cond, seed, ids):
    if not os.path.exists(os.path.join(HOME, out, "metrics.json")):
        run([PY, "c_predsem_reverify.py", "eval", "--dataset", DS,
             "--prep", PREP, "--cache", CACHE, "--train-out", train_out,
             "--out", out, "--pair-ids", ids, "--cond-scale", str(cond),
             "--guidance", "3.0", "--seed", str(seed), "--res", "512x288",
             "--cond-mode", "stretch", "--inject", "all"], f"eval {out}")
    return agg_file(os.path.join(HOME, out, "metrics.json"))


def wait_gpu(status):
    waited = 0
    while True:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True)
        used = int(r.stdout.strip() or 99999)
        busy = subprocess.run(
            ["pgrep", "-f",
             "c_queue_supervisor.py|c_predsem_pipeline.py|"
             "c_viewnext_pipeline.py|c_predsem_reverify.py"],
            capture_output=True, text=True).stdout.strip()
        log("gpu used MiB", used, "queue_busy", bool(busy))
        if used < 1500 and not busy:
            break
        status["state"] = "waiting_gpu"
        status["gpu_used_mib"] = used
        status["waited_s"] = waited
        save_status(status)
        if waited > 18 * 3600:
            raise RuntimeError("gpu wait timeout 18h")
        time.sleep(60)
        waited += 60
    status["waited_s"] = waited


def main():
    lock = open(os.path.join(HOME, "c-gtsem76.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("already running, exit")
        return 2
    status = {
        "state": "starting", "item": 16,
        "name": "시맨틱 GT 주는 실험 (진단 전용)",
        "diagnostic_only": True,
        "started": time.strftime("%F %T KST"),
        "baseline_cam1920": BASELINE,
        "queue13_predsem": PREDSEM13,
    }
    save_status(status)
    gate = alignment_gate()
    status["alignment_gate"] = gate
    if not gate["ok"]:
        status["state"] = "blocked_pending_aligned_semantic_collection"
        status["blockers"] = [
            "현재 cam1920 530쌍과 정렬된 CARLA 시맨틱 GT 수집 없음",
            "기존 D안 라벨은 일부 궤적이 달라 그대로 붙이면 안 됨",
            f"{SEMANTIC_ROOT}에 같은 run/frame 시맨틱 4대와 meta 필요",
            "자차 위치 차이 최대 0.1m, yaw 차이 최대 0.1도 필요",
        ]
        status["finished"] = time.strftime("%F %T KST")
        save_status(status)
        log("BLOCKED aligned semantic collection", gate)
        return 2
    wait_gpu(status)
    if not os.path.exists(os.path.join(PREP, "prep_meta.json")):
        status["state"] = "prep"
        save_status(status)
        run([PY, "c_gtsem_prep.py", "--dataset", DS,
             "--data-root", DATA_ROOT,
             "--semantic-root", SEMANTIC_ROOT,
             "--base-prep", "/mnt/data/c-cam1920-prep",
             "--out", PREP], "gtsem prep")
    status["state"] = "running"
    save_status(status)
    disp = disp_ids()
    train_out = f"c-{ARM}-train"
    if not os.path.exists(os.path.join(HOME, train_out,
                                       "train_summary.json")):
        run([PY, "c_predsem_reverify.py", "train", "--prep", PREP,
             "--cache", CACHE, "--out", train_out,
             "--steps", "2424", "--lr-lora", "2e-4",
             "--lr-enc", "5e-4", "--warmup", "100", "--seed", "0",
             "--cond-mode", "stretch", "--inject", "all",
             "--head-init", "zero"], f"train {ARM}")
    e = {(cs, s): ev(f"c-{ARM}-eval15-cond{cs}-seed{s}",
                     train_out, cs, s, IDS)
         for cs in (0.0, 0.6) for s in (0, 1)}
    s0 = st.mean(e[(0.0, s)]["ssim"] for s in (0, 1))
    s6 = st.mean(e[(0.6, s)]["ssim"] for s in (0, 1))
    edge = st.mean(e[(0.6, s)]["edge_f1"] for s in (0, 1))
    disp_r = ev(f"c-{ARM}-eval-disp50", train_out, 0.6, 0, disp)
    result = {
        "rep15_cond0": round(s0, 4),
        "rep15_cond0.6": round(s6, 4),
        "cond_gain": round(s6 - s0, 4),
        "edge_cond0.6": round(edge, 4),
        "psnr_cond0.6": round(st.mean(
            e[(0.6, s)]["psnr"] for s in (0, 1)), 4),
        "disp50": disp_r,
        "evals": {f"cond{cs}_seed{s}": e[(cs, s)]
                  for cs in (0.0, 0.6) for s in (0, 1)},
        "delta_vs_cam1920": {
            "rep15_cond0.6": round(s6 - BASELINE["rep15_cond0.6"], 4),
            "cond_gain": round((s6 - s0) - BASELINE["cond_gain"], 4),
            "edge": round(edge - BASELINE["edge_cond0.6"], 4),
            "disp50": round(disp_r["ssim"] - BASELINE["disp50_ssim"], 4)},
        "delta_vs_queue13_predsem": {
            "rep15_cond0.6": round(s6 - PREDSEM13["rep15_cond0.6"], 4),
            "cond_gain": round((s6 - s0) - PREDSEM13["cond_gain"], 4),
            "edge": round(edge - PREDSEM13["edge_cond0.6"], 4),
            "disp50": round(disp_r["ssim"] -
                            PREDSEM13["disp50_ssim"], 4)},
        "diagnostic_only": True,
        "adopt_pass": None,
        "train": json.load(open(os.path.join(
            HOME, train_out, "train_summary.json"))),
        "prep_gtsem_coverage": json.load(open(os.path.join(
            PREP, "prep_meta.json")))["gtsem_coverage_observed"],
    }
    status["result"] = result
    save_status(status)
    log("VERDICT diagnostic", ARM, result["rep15_cond0.6"],
        result["cond_gain"], result["delta_vs_cam1920"],
        result["delta_vs_queue13_predsem"])
    media_out = os.path.join(HOME, f"c-{ARM}-media")
    run([PY, "c_predsem_reverify.py", "media", "--out", media_out,
         "--cols",
         f"cam1920:{HOME}/c-cam1920-eval15-cond0.6-seed0,"
         f"{ARM}:{HOME}/c-{ARM}-eval15-cond0.6-seed0",
         "--disp", os.path.join(HOME, f"c-{ARM}-eval-disp50"),
         "--label", f"C {ARM} diagnostic"], f"media {ARM}")
    frames = os.path.join(media_out, "frames")
    run(["ffmpeg", "-y", "-v", "error", "-framerate", "10",
         "-i", os.path.join(frames, "f%03d.png"),
         "-vf", "scale=1024:288", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-r", "10",
         "-movflags", "+faststart",
         os.path.join(media_out, f"gt_vs_c_{ARM}.mp4")],
        f"ffmpeg {ARM}")
    r2 = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries",
         "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames",
         "-of", "default=noprint_wrappers=1",
         os.path.join(media_out, f"gt_vs_c_{ARM}.mp4")],
        capture_output=True, text=True)
    status["result"]["video_probe"] = r2.stdout.strip()
    status["state"] = "done"
    status["finished"] = time.strftime("%F %T KST")
    save_status(status)
    with open(os.path.join(HOME, "c-gtsem76-summary.json"), "w") as f:
        json.dump(status, f, ensure_ascii=False, indent=1)
    log("ALL DONE diagnostic")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
