#!/usr/bin/env python3
"""메인 C안 카메라 1280 vs 1920 학습/평가 파이프라인 (2026-12-28 Lee 지시).

- cam1280: RGB1280(1920에서 축소)+DINO 504x378, 깊이640 고정 (대조)
- cam1920: RGB1920 원본+DINO 756x560, 깊이640 고정
- cam1920d504: RGB1920+DINO 504, 학습 없이 cam1280 체크포인트 교차 평가만
학습 레시피 기존 C직접 동일: 303쌍, 2424스텝, LoRA lr2e-4, 인코더 lr5e-4,
warmup100, seed0 고정, 생성 512x288. 평가 대표15 cond0/0.6 x seed0/1
guidance3, 표시50 cond0.6 seed0, 교차 스왑 cond0.6 seed0/1.
GPU 점유(동영상 플레이어 등)가 풀릴 때까지 대기. Lee 지시로 카메라
실험이 먼저라, GPU 대기 중인 c512 파이프라인은 SIGSTOP으로 잠시 멈추고
끝나면 SIGCONT로 재개한다(진행분 손실 없음, 대기 상태였음).
"""
import fcntl
import json
import os
import signal
import statistics as st
import subprocess
import sys
import time

HOME = os.path.expanduser("~/carla-work")
PY = os.path.join(HOME, "venv-sdxl/bin/python")
DS = "b-depth1920-dataset"
CACHE = "c-cam1920-cache"
STATUS = os.path.join(HOME, "c-cam1920-status.json")
IDS = ("town15_clear_frame_000010,town15_clear_frame_000082,"
       "town15_clear_frame_000124,town15_clear_frame_000163,"
       "town15_clear_frame_000205,town15_clear_frame_000247,"
       "town10_rain_frame_000010,town10_rain_frame_000037,"
       "town10_rain_frame_000064,town10_rain_frame_000094,"
       "town10_rain_frame_000121,town10_rain_frame_000154,"
       "town10_clear_frame_000010,town12_clear_frame_000034,"
       "town12_cloudy_frame_000199")
PREP = {"cam1280": "/mnt/data/c-cam1280-prep",
        "cam1920": "/mnt/data/c-cam1920-prep",
        "cam1920d504": "/mnt/data/c-cam1920d504-prep"}
paused_pid = None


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


def pause_c512():
    global paused_pid
    try:
        stj = json.load(open(os.path.join(HOME, "c512-fix-status.json")))
    except Exception:
        return
    if stj.get("state") != "waiting_gpu":
        return
    r = subprocess.run(["pgrep", "-f", "c512_fix_pipeline.py"],
                       capture_output=True, text=True)
    pids = [int(x) for x in r.stdout.split() if int(x) != os.getpid()]
    if pids:
        paused_pid = pids[0]
        os.kill(paused_pid, signal.SIGSTOP)
        log("paused c512 pipeline pid", paused_pid,
            "(camera-first per Lee, was waiting_gpu)")


def resume_c512():
    global paused_pid
    if paused_pid:
        try:
            os.kill(paused_pid, signal.SIGCONT)
            log("resumed c512 pipeline pid", paused_pid)
        except ProcessLookupError:
            log("c512 pid gone", paused_pid)
        paused_pid = None


def wait_gpu(status):
    pause_c512()
    waited = 0
    while True:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True)
        used = int(r.stdout.strip() or 99999)
        # prep(DINO) 프로세스가 돌면 그만큼은 우리 것이라 제외하고 판단
        prep = subprocess.run(["pgrep", "-f", "c_cam1920_prep.py"],
                              capture_output=True, text=True).stdout.strip()
        log("gpu used MiB", used, "prep_running", bool(prep))
        if used < 1500 and not prep:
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


def cond_diff():
    import numpy as np
    def load(prep):
        meta = json.load(open(os.path.join(prep, "prep_meta.json")))
        n = len(meta["pairs"])
        return meta, np.memmap(os.path.join(prep, "bev_feat.f16"),
                               dtype=np.float16, mode="r",
                               shape=(n, 120, 120, 64)), \
            np.memmap(os.path.join(prep, "bev_weight.f16"),
                      dtype=np.float16, mode="r", shape=(n, 120, 120))
    out = {}
    metas, feats, weights = {}, {}, {}
    for arm, prep in PREP.items():
        metas[arm], feats[arm], weights[arm] = load(prep)
        out[arm + "_meta"] = {k: metas[arm][k] for k in metas[arm]
                              if k not in ("pairs", "feat_mean",
                                           "feat_std")}
    idx = list(range(0, 530, 5))
    for a, b in (("cam1280", "cam1920"), ("cam1280", "cam1920d504")):
        fd = np.abs(np.asarray(feats[a][idx], dtype=np.float32)
                    - np.asarray(feats[b][idx], dtype=np.float32))
        out[f"{a}_vs_{b}"] = {
            "feat_mean_abs_diff": round(float(fd.mean()), 4),
            "feat_cell_changed_frac": round(
                float((fd.max(axis=-1) > 0.01).mean()), 4),
            "coverage_a": round(float(
                (np.asarray(weights[a][idx]) > 0.01).mean()), 4),
            "coverage_b": round(float(
                (np.asarray(weights[b][idx]) > 0.01).mean()), 4),
        }
    return out


def main():
    lock = open(os.path.join(HOME, "c-cam1920.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("already running, exit")
        return
    status = {"state": "starting",
              "started": time.strftime("%F %T KST"), "arms": {}}
    save_status(status)
    try:
        # prep 완료 대기 (별도 프로세스)
        while not all(os.path.exists(os.path.join(p, "prep_meta.json"))
                      for p in PREP.values()):
            status["state"] = "waiting_prep"
            save_status(status)
            log("waiting prep")
            time.sleep(60)
        status["cond_diff"] = cond_diff()
        save_status(status)
        wait_gpu(status)
        status["state"] = "running"
        save_status(status)
        if not os.path.exists(os.path.join(HOME, CACHE, "latents.pt")):
            run([PY, "c_depthres_dataset.py", "cache", "--dataset", DS,
                 "--old-cache", "c-depth-cache",
                 "--model", os.path.join(HOME, "sdxl-base-1.0"),
                 "--out", CACHE], "cache")
        disp = disp_ids()
        for arm in ("cam1280", "cam1920"):
            train_out = f"c-{arm}-train"
            if not os.path.exists(os.path.join(
                    HOME, train_out, "train_summary.json")):
                run([PY, "c_reverify.py", "train", "--prep", PREP[arm],
                     "--cache", CACHE, "--out", train_out,
                     "--steps", "2424", "--lr-lora", "2e-4",
                     "--lr-enc", "5e-4", "--warmup", "100", "--seed", "0",
                     "--cond-mode", "stretch", "--inject", "all",
                     "--head-init", "zero"], f"train {arm}")
            e = {(cs, s): ev(f"c-{arm}-eval15-cond{cs}-seed{s}",
                             PREP[arm], train_out, cs, s, IDS)
                 for cs in (0.0, 0.6) for s in (0, 1)}
            s0 = st.mean(e[(0.0, s)]["ssim"] for s in (0, 1))
            s6 = st.mean(e[(0.6, s)]["ssim"] for s in (0, 1))
            status["arms"][arm] = {
                "rep15_cond0": round(s0, 4),
                "rep15_cond0.6": round(s6, 4),
                "cond_gain": round(s6 - s0, 4),
                "edge_cond0.6": round(st.mean(
                    e[(0.6, s)]["edge_f1"] for s in (0, 1)), 4),
                "psnr_cond0.6": round(st.mean(
                    e[(0.6, s)]["psnr"] for s in (0, 1)), 4),
                "disp50": ev(f"c-{arm}-eval-disp50", PREP[arm],
                             train_out, 0.6, 0, disp),
                "evals": {f"cond{cs}_seed{s}": e[(cs, s)]
                          for cs in (0.0, 0.6) for s in (0, 1)},
                "train": json.load(open(os.path.join(
                    HOME, train_out, "train_summary.json"))),
            }
            status["arms"][arm]["gate_pass"] = bool(
                s6 >= 0.4383
                and status["arms"][arm]["edge_cond0.6"] >= 0.2822
                and s6 - s0 > 0)
            save_status(status)
            log("VERDICT", arm, status["arms"][arm]["rep15_cond0.6"],
                status["arms"][arm]["cond_gain"])
        # 교차 스왑 + 센서만 상향 진단
        cross = {}
        for tag, prep, train_out in (
                ("cam1280train_cam1920cond", PREP["cam1920"],
                 "c-cam1280-train"),
                ("cam1920train_cam1280cond", PREP["cam1280"],
                 "c-cam1920-train"),
                ("cam1280train_cam1920d504cond", PREP["cam1920d504"],
                 "c-cam1280-train")):
            vals = [ev(f"c-{tag}-eval15-cond0.6-seed{s}", prep,
                       train_out, 0.6, s, IDS) for s in (0, 1)]
            cross[tag] = {
                "rep15_cond0.6": round(st.mean(v["ssim"] for v in vals), 4),
                "edge": round(st.mean(v["edge_f1"] for v in vals), 4),
                "evals": vals}
        status["cross"] = cross
        save_status(status)
        # 미디어: GT|cam1280|cam1920 사진 + cam1920 영상
        media_out = os.path.join(HOME, "c-cam1920-media")
        run([PY, "c_reverify.py", "media", "--out", media_out,
             "--cols",
             f"cam1280:{HOME}/c-cam1280-eval15-cond0.6-seed0,"
             f"cam1920:{HOME}/c-cam1920-eval15-cond0.6-seed0",
             "--disp", os.path.join(HOME, "c-cam1920-eval-disp50"),
             "--label", "C cam1920"], "media")
        frames = os.path.join(media_out, "frames")
        run(["ffmpeg", "-y", "-v", "error", "-framerate", "10",
             "-i", os.path.join(frames, "f%03d.png"),
             "-vf", "scale=1024:288", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-r", "10",
             "-movflags", "+faststart",
             os.path.join(media_out, "gt_vs_c_cam1920.mp4")], "ffmpeg")
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries",
             "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames",
             "-of", "default=noprint_wrappers=1",
             os.path.join(media_out, "gt_vs_c_cam1920.mp4")],
            capture_output=True, text=True)
        status["video_probe"] = r.stdout.strip()
        status["state"] = "done"
        status["finished"] = time.strftime("%F %T KST")
        save_status(status)
        with open(os.path.join(HOME, "c-cam1920-summary.json"), "w") as f:
            json.dump(status, f, ensure_ascii=False, indent=1)
        log("ALL DONE")
    finally:
        resume_c512()


if __name__ == "__main__":
    main()
