#!/usr/bin/env python3
"""메인 C안 과거 프레임 누적 학습/평가 파이프라인 (2026-12-28 Lee 지시).

대조 = cam1920 팔 (대표15 0.4898, 조건이득 +0.0260, 엣지 0.2914,
표시50 0.4194). 단일 변수: 조건에 과거 4장(0.6초 창) 누적 추가.
- accum4-ground: 지면(높이<0.3m) 셀만 누적 (잔상 방지, 본 팔)
- accum4-all: 높이 무관 전부 누적 (대조 팔)
학습 레시피 cam1920과 동일: 303쌍, 2424스텝, LoRA lr2e-4, 인코더
lr5e-4, warmup100, seed0, 생성 512x288. 평가 대표15 cond0/0.6 x
seed0/1 guidance3, 표시50 cond0.6 seed0.
진단: cam1920 체크포인트에 누적 조건만 넣어 교차 평가(학습 없음).
GPU는 앞선 c512 파이프라인이 끝날 때까지 대기한다(건드리지 않음).
"""
import fcntl
import json
import os
import statistics as st
import subprocess
import sys
import time

HOME = os.path.expanduser("~/carla-work")
PY = os.path.join(HOME, "venv-sdxl/bin/python")
DS = "b-depth1920-dataset"
CACHE = "c-cam1920-cache"
STATUS = os.path.join(HOME, "c-accum4-status.json")
IDS = ("town15_clear_frame_000010,town15_clear_frame_000082,"
       "town15_clear_frame_000124,town15_clear_frame_000163,"
       "town15_clear_frame_000205,town15_clear_frame_000247,"
       "town10_rain_frame_000010,town10_rain_frame_000037,"
       "town10_rain_frame_000064,town10_rain_frame_000094,"
       "town10_rain_frame_000121,town10_rain_frame_000154,"
       "town10_clear_frame_000010,town12_clear_frame_000034,"
       "town12_cloudy_frame_000199")
PREP = {"accum4-ground": "/mnt/data/c-accum4-ground-prep",
        "accum4-all": "/mnt/data/c-accum4-all-prep"}
BASELINE = {"rep15_cond0": 0.4638, "rep15_cond0.6": 0.4898,
            "cond_gain": 0.0260, "edge_cond0.6": 0.2914,
            "psnr_cond0.6": 17.46, "disp50_ssim": 0.4194}


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def save_status(d):
    with open(STATUS, "w") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def run(cmd, tag):
    log("RUN", tag)
    r = subprocess.run(cmd, cwd=HOME)
    log("EXIT", tag, r.returncode)
    if r.returncode != 0:
        raise RuntimeError(f"{tag} failed exit={r.returncode}")


def disp_ids():
    m = json.load(open(os.path.join(HOME, DS, "manifest.json")))["pairs"]
    return ",".join([p["id"] for p in m if p["split"] == "disp"][30:80])


def agg_file(path):
    sys.path.insert(0, HOME)
    from c_reverify import agg
    return agg(json.load(open(path)))


def ev(out, prep, train_out, cond, seed, ids):
    if not os.path.exists(os.path.join(HOME, out, "metrics.json")):
        run([PY, "c_reverify.py", "eval", "--dataset", DS, "--prep", prep,
             "--cache", CACHE, "--train-out", train_out, "--out", out,
             "--pair-ids", ids, "--cond-scale", str(cond),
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
            ["pgrep", "-f", "c512_fix_pipeline.py|c_reverify.py"],
            capture_output=True, text=True).stdout.strip()
        log("gpu used MiB", used, "c512_or_reverify_busy", bool(busy))
        if used < 1500 and not busy:
            break
        status["state"] = "waiting_gpu"
        status["gpu_used_mib"] = used
        status["waited_s"] = waited
        save_status(status)
        if waited > 12 * 3600:
            raise RuntimeError("gpu wait timeout 12h")
        time.sleep(60)
        waited += 60
    status["waited_s"] = waited


def eval_arm(arm, prep, train_out, disp):
    e = {(cs, s): ev(f"c-{arm}-eval15-cond{cs}-seed{s}",
                     prep, train_out, cs, s, IDS)
         for cs in (0.0, 0.6) for s in (0, 1)}
    s0 = st.mean(e[(0.0, s)]["ssim"] for s in (0, 1))
    s6 = st.mean(e[(0.6, s)]["ssim"] for s in (0, 1))
    out = {
        "rep15_cond0": round(s0, 4),
        "rep15_cond0.6": round(s6, 4),
        "cond_gain": round(s6 - s0, 4),
        "edge_cond0.6": round(st.mean(
            e[(0.6, s)]["edge_f1"] for s in (0, 1)), 4),
        "psnr_cond0.6": round(st.mean(
            e[(0.6, s)]["psnr"] for s in (0, 1)), 4),
        "disp50": ev(f"c-{arm}-eval-disp50", prep, train_out, 0.6, 0,
                     disp),
        "evals": {f"cond{cs}_seed{s}": e[(cs, s)]
                  for cs in (0.0, 0.6) for s in (0, 1)},
        "delta_vs_cam1920": {
            "rep15_cond0.6": round(s6 - BASELINE["rep15_cond0.6"], 4),
            "cond_gain": round((s6 - s0) - BASELINE["cond_gain"], 4),
            "edge": round(st.mean(e[(0.6, s)]["edge_f1"]
                                  for s in (0, 1))
                          - BASELINE["edge_cond0.6"], 4)},
    }
    out["delta_vs_cam1920"]["disp50"] = round(
        out["disp50"]["ssim"] - BASELINE["disp50_ssim"], 4)
    out["gate_pass"] = bool(s6 >= 0.4383
                            and out["edge_cond0.6"] >= 0.2822
                            and s6 - s0 > 0)
    out["adopt_pass"] = bool(
        out["delta_vs_cam1920"]["rep15_cond0.6"] >= 0.01
        and out["edge_cond0.6"] >= 0.8 * BASELINE["edge_cond0.6"]
        and out["delta_vs_cam1920"]["disp50"] >= 0)
    return out


def main():
    lock = open(os.path.join(HOME, "c-accum4.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("already running, exit")
        return
    status = {"state": "starting",
              "started": time.strftime("%F %T KST"),
              "baseline_cam1920": BASELINE, "arms": {}}
    save_status(status)
    wait_gpu(status)
    status["state"] = "running"
    save_status(status)
    disp = disp_ids()
    # 진단: cam1920 체크포인트 + 누적 조건 (학습 없음)
    cross = {}
    for arm, prep in PREP.items():
        vals = [ev(f"c-cam1920train-{arm}cond-eval15-cond0.6-seed{s}",
                   prep, "c-cam1920-train", 0.6, s, IDS)
                for s in (0, 1)]
        cross[arm] = {"rep15_cond0.6": round(
            st.mean(v["ssim"] for v in vals), 4),
            "edge": round(st.mean(v["edge_f1"] for v in vals), 4),
            "evals": vals}
        log("CROSS", arm, cross[arm]["rep15_cond0.6"])
    status["cross_cam1920train"] = cross
    save_status(status)
    for arm, prep in PREP.items():
        train_out = f"c-{arm}-train"
        if not os.path.exists(os.path.join(HOME, train_out,
                                           "train_summary.json")):
            run([PY, "c_reverify.py", "train", "--prep", prep,
                 "--cache", CACHE, "--out", train_out,
                 "--steps", "2424", "--lr-lora", "2e-4",
                 "--lr-enc", "5e-4", "--warmup", "100", "--seed", "0",
                 "--cond-mode", "stretch", "--inject", "all",
                 "--head-init", "zero"], f"train {arm}")
        r = eval_arm(arm, prep, train_out, disp)
        r["train"] = json.load(open(os.path.join(
            HOME, train_out, "train_summary.json")))
        r["prep_accum"] = json.load(open(os.path.join(
            prep, "prep_meta.json")))["accum"]
        status["arms"][arm] = r
        save_status(status)
        log("VERDICT", arm, r["rep15_cond0.6"], r["cond_gain"],
            r["delta_vs_cam1920"])
        # 팔별 미디어: GT|cam1920|accum 사진 + accum 영상
        media_out = os.path.join(HOME, f"c-{arm}-media")
        run([PY, "c_reverify.py", "media", "--out", media_out,
             "--cols",
             f"cam1920:{HOME}/c-cam1920-eval15-cond0.6-seed0,"
             f"{arm}:{HOME}/c-{arm}-eval15-cond0.6-seed0",
             "--disp", os.path.join(HOME, f"c-{arm}-eval-disp50"),
             "--label", f"C {arm}"], f"media {arm}")
        frames = os.path.join(media_out, "frames")
        run(["ffmpeg", "-y", "-v", "error", "-framerate", "10",
             "-i", os.path.join(frames, "f%03d.png"),
             "-vf", "scale=1024:288", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-r", "10",
             "-movflags", "+faststart",
             os.path.join(media_out, f"gt_vs_c_{arm}.mp4")],
            f"ffmpeg {arm}")
        r2 = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries",
             "stream=codec_name,width,height,pix_fmt,r_frame_rate,"
             "nb_frames",
             "-of", "default=noprint_wrappers=1",
             os.path.join(media_out, f"gt_vs_c_{arm}.mp4")],
            capture_output=True, text=True)
        status["arms"][arm]["video_probe"] = r2.stdout.strip()
        save_status(status)
    status["state"] = "done"
    status["finished"] = time.strftime("%F %T KST")
    save_status(status)
    with open(os.path.join(HOME, "c-accum4-summary.json"), "w") as f:
        json.dump(status, f, ensure_ascii=False, indent=1)
    log("ALL DONE")


if __name__ == "__main__":
    main()
