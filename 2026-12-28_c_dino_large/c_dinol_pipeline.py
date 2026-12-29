#!/usr/bin/env python3
"""메인 C안 DINO 큰 모델(ViT-L) 실험 파이프라인 (2026-12-28 Lee 지시).

단일 변수: DINOv2 vits14(dim384, 작은 모델) -> vitl14(dim1024, 큰 모델).
나머지는 cam1920 기준선과 동일: RGB 어안1920x1080, DINO 입력 756x560
(54x40=2160패치/카메라), 깊이센서 640x360 고정, PCA64, 조건 68채널,
학습 303쌍 2424스텝 seed0, LoRA lr2e-4, 인코더 lr5e-4, warmup100,
생성 512x288. 평가 대표15 cond0/0.6 x seed0/1 guidance3, 표시50.
기준선 cam1920: 대표15 0.4898, 조건이득 +0.0260, 엣지 0.2914, 표시50 0.4194.
GPU가 빌 때까지 대기(다른 큐 방해 안 함). 가중치 다운로드 완료도 대기.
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
PREP = "/mnt/data/c-dinol1920-prep"
TRAIN_OUT = "c-dinol1920-train"
STATUS = os.path.join(HOME, "c-dinol-status.json")
WEIGHTS = os.path.join(HOME, "dinov2-weights/dinov2_vitl14_pretrain.pth")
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


def gpu_used():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    try:
        return int(r.stdout.strip())
    except ValueError:
        return 99999


def wait_ready(status):
    waited = 0
    while True:
        w_ok = os.path.exists(WEIGHTS) and os.path.getsize(WEIGHTS) > 10**9
        used = gpu_used()
        log("wait weights_ok", w_ok, "gpu_used_mib", used)
        if w_ok and used < 1500:
            break
        status["state"] = "waiting_gpu" if w_ok else "waiting_weights"
        status["gpu_used_mib"] = used
        status["waited_s"] = waited
        save_status(status)
        if waited > 24 * 3600:
            raise RuntimeError("wait timeout 24h")
        time.sleep(60)
        waited += 60
    status["waited_s"] = waited


def disp_ids():
    m = json.load(open(os.path.join(HOME, DS, "manifest.json")))["pairs"]
    return ",".join([p["id"] for p in m if p["split"] == "disp"][30:80])


def ev(out, cond, seed, ids):
    if not os.path.exists(os.path.join(HOME, out, "metrics.json")):
        run([PY, "c_reverify.py", "eval", "--dataset", DS, "--prep", PREP,
             "--cache", CACHE, "--train-out", TRAIN_OUT, "--out", out,
             "--pair-ids", ids, "--cond-scale", str(cond),
             "--guidance", "3.0", "--seed", str(seed), "--res", "512x288",
             "--cond-mode", "stretch", "--inject", "all"], f"eval {out}")
    sys.path.insert(0, HOME)
    from c_reverify import agg
    return agg(json.load(open(os.path.join(HOME, out, "metrics.json"))))


def main():
    lock = open(os.path.join(HOME, "c-dinol.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("already running, exit")
        return
    status = {"state": "starting", "started": time.strftime("%F %T KST"),
              "baseline_cam1920_vits14": BASELINE}
    save_status(status)
    wait_ready(status)
    status["state"] = "running"
    save_status(status)
    if not os.path.exists(os.path.join(PREP, "prep_meta.json")):
        run([PY, "c_dinol_prep.py", "--dataset", DS,
             "--data-root", "/mnt/data/c-depth1920-data",
             "--arm", "dinol1920", "--out", PREP,
             "--shared-extra-from", "/mnt/data/c-cam1920-prep"], "prep dinol")
    meta = json.load(open(os.path.join(PREP, "prep_meta.json")))
    status["prep_meta"] = {k: meta[k] for k in meta
                           if k not in ("pairs", "feat_mean", "feat_std")}
    save_status(status)
    if not os.path.exists(os.path.join(HOME, TRAIN_OUT, "train_summary.json")):
        run([PY, "c_reverify.py", "train", "--prep", PREP,
             "--cache", CACHE, "--out", TRAIN_OUT,
             "--steps", "2424", "--lr-lora", "2e-4",
             "--lr-enc", "5e-4", "--warmup", "100", "--seed", "0",
             "--cond-mode", "stretch", "--inject", "all",
             "--head-init", "zero"], "train dinol1920")
    e = {(cs, s): ev(f"c-dinol1920-eval15-cond{cs}-seed{s}", cs, s, IDS)
         for cs in (0.0, 0.6) for s in (0, 1)}
    s0 = st.mean(e[(0.0, s)]["ssim"] for s in (0, 1))
    s6 = st.mean(e[(0.6, s)]["ssim"] for s in (0, 1))
    disp = ev("c-dinol1920-eval-disp50", 0.6, 0, disp_ids())
    arm = {
        "rep15_cond0": round(s0, 4),
        "rep15_cond0.6": round(s6, 4),
        "cond_gain": round(s6 - s0, 4),
        "edge_cond0.6": round(st.mean(
            e[(0.6, s)]["edge_f1"] for s in (0, 1)), 4),
        "psnr_cond0.6": round(st.mean(
            e[(0.6, s)]["psnr"] for s in (0, 1)), 4),
        "disp50": disp,
        "evals": {f"cond{cs}_seed{s}": e[(cs, s)]
                  for cs in (0.0, 0.6) for s in (0, 1)},
        "train": json.load(open(os.path.join(
            HOME, TRAIN_OUT, "train_summary.json"))),
        "delta_vs_baseline": {
            "rep15_cond0.6": round(s6 - BASELINE["rep15_cond0.6"], 4),
            "cond_gain": round((s6 - s0) - BASELINE["cond_gain"], 4),
            "disp50_ssim": round(disp["ssim"] - BASELINE["disp50_ssim"], 4)},
        "gate_pass": bool(s6 >= 0.4383 and st.mean(
            e[(0.6, s)]["edge_f1"] for s in (0, 1)) >= 0.2822
            and s6 - s0 > 0),
    }
    status["arm_dinol1920"] = arm
    save_status(status)
    log("VERDICT dinol1920", arm["rep15_cond0.6"], arm["cond_gain"],
        arm["delta_vs_baseline"])
    media_out = os.path.join(HOME, "c-dinol1920-media")
    run([PY, "c_reverify.py", "media", "--out", media_out,
         "--cols",
         f"cam1920small:{HOME}/c-cam1920-eval15-cond0.6-seed0,"
         f"dinol1920:{HOME}/c-dinol1920-eval15-cond0.6-seed0",
         "--disp", os.path.join(HOME, "c-dinol1920-eval-disp50"),
         "--label", "C DINO-L"], "media")
    frames = os.path.join(media_out, "frames")
    run(["ffmpeg", "-y", "-v", "error", "-framerate", "10",
         "-i", os.path.join(frames, "f%03d.png"),
         "-vf", "scale=1024:288", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-r", "10",
         "-movflags", "+faststart",
         os.path.join(media_out, "gt_vs_c_dinol1920.mp4")], "ffmpeg")
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries",
         "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames",
         "-of", "default=noprint_wrappers=1",
         os.path.join(media_out, "gt_vs_c_dinol1920.mp4")],
        capture_output=True, text=True)
    status["video_probe"] = r.stdout.strip()
    status["state"] = "done"
    status["finished"] = time.strftime("%F %T KST")
    save_status(status)
    with open(os.path.join(HOME, "c-dinol-summary.json"), "w") as f:
        json.dump(status, f, ensure_ascii=False, indent=1)
    log("ALL DONE")


if __name__ == "__main__":
    main()
