#!/usr/bin/env python3
"""메인 C안 512 고치기: 데이터·스텝 확장 검증 (2026-12-28 Lee 지시).

768 네이티브 실패(0.3675) 후 512 네이티브로 돌아가 레버를 분리한다.
- base-seed1: 기존 C직접 체크포인트(303장/2424스텝) 씨앗1 재현 (미측정이던 것)
- step2x-303: 303장, 4848스텝 (스텝만 2배)
- data682-step2x: 682장, 4848스텝 (데이터+스텝 확장)
비교 기준(기존 실측): 303/2424 seed0 0.4950, 682/2424 seed0/1 0.4808.
평가: 대표15 cond0/0.6 x seed0/1, 512x288, guidance3. 표시50 cond0.6 seed0.
GPU가 빌 때까지 대기(flock 중복 방지), 완료 산출물 재사용해 재개 가능.
"""
import fcntl, json, os, subprocess, sys, time

HOME = os.path.expanduser("~/carla-work")
PY = os.path.join(HOME, "venv-sdxl/bin/python")
DS = os.path.join(HOME, "b-depth-dataset-depth")
EDS = os.path.join(HOME, "c-expand-dataset")
PREP, EPREP = "/mnt/data/c-direct-prep", "/mnt/data/c-expand-prep"
CACHE = os.path.join(HOME, "c-depth-cache")
ECACHE = os.path.join(HOME, "c-expand-cache")
STATUS = os.path.join(HOME, "c512-fix-status.json")
DATA = {"303": (DS, PREP, CACHE), "682": (EDS, EPREP, ECACHE)}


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


def ids15():
    with open(os.path.join(HOME, "c-direct-eval15-cond0.6",
                           "metrics.json")) as f:
        return [p["id"] for p in json.load(f)["pairs"]]


def disp_ids():
    with open(os.path.join(DS, "manifest.json")) as f:
        m = json.load(f)
    return [p["id"] for p in m["pairs"] if p["split"] == "disp"][30:80]


def agg_file(path):
    sys.path.insert(0, HOME)
    from c_reverify import agg
    with open(path) as f:
        return agg(json.load(f))


def eval_arm(arm, train_out, data):
    dataset, prep, cache = DATA[data]
    ids = ids15()
    res = {}
    for cs in (0.0, 0.6):
        for seed in (0, 1):
            out = os.path.join(
                HOME, f"c512-{arm}-eval15-cond{cs}-seed{seed}")
            if not os.path.exists(os.path.join(out, "metrics.json")):
                run([PY, "c_reverify.py", "eval", "--dataset", dataset,
                     "--prep", prep, "--cache", cache,
                     "--train-out", train_out, "--out", out,
                     "--pair-ids", ",".join(ids),
                     "--cond-scale", str(cs), "--guidance", "3.0",
                     "--seed", str(seed), "--res", "512x288"],
                    f"{arm} eval c{cs} s{seed}")
            res[(cs, seed)] = agg_file(os.path.join(out, "metrics.json"))
    disp_out = os.path.join(HOME, f"c512-{arm}-eval-disp50")
    if not os.path.exists(os.path.join(disp_out, "metrics.json")):
        run([PY, "c_reverify.py", "eval", "--dataset", DS,
             "--prep", PREP, "--cache", CACHE,
             "--train-out", train_out, "--out", disp_out,
             "--pair-ids", ",".join(disp_ids()),
             "--cond-scale", "0.6", "--guidance", "3.0",
             "--seed", "0", "--res", "512x288"], f"{arm} disp50")
    disp = agg_file(os.path.join(disp_out, "metrics.json"))

    def mean(cs, key):
        return round(sum(res[(cs, s)][key] for s in (0, 1)) / 2, 4)
    out = {
        "arm": arm, "data": data,
        "ssim_cond0": mean(0.0, "ssim"), "ssim_cond0.6": mean(0.6, "ssim"),
        "cond_gain": round(mean(0.6, "ssim") - mean(0.0, "ssim"), 4),
        "edge_cond0.6": mean(0.6, "edge_f1"),
        "psnr_cond0.6": mean(0.6, "psnr"),
        "per_seed": {f"c{cs}s{s}": res[(cs, s)]
                     for cs in (0.0, 0.6) for s in (0, 1)},
        "disp50": disp,
    }
    out["gate_pass"] = bool(out["ssim_cond0.6"] >= 0.4383
                            and out["edge_cond0.6"] >= 0.2822
                            and out["cond_gain"] > 0)
    log("VERDICT", arm, json.dumps(
        {k: out[k] for k in ("ssim_cond0", "ssim_cond0.6", "cond_gain",
                             "edge_cond0.6", "gate_pass")}))
    return out


def train_arm(arm, data, steps):
    _, prep, cache = DATA[data]
    out = os.path.join(HOME, f"c512-{arm}-train")
    if not os.path.exists(os.path.join(out, "train_summary.json")):
        run([PY, "c_reverify.py", "train", "--prep", prep,
             "--cache", cache, "--out", out, "--steps", str(steps),
             "--seed", "0"], f"{arm} train")
    with open(os.path.join(out, "train_summary.json")) as f:
        return out, json.load(f)


def wait_gpu(status):
    waited = 0
    while True:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True)
        used = int(r.stdout.strip() or 99999)
        log("gpu used MiB", used)
        if used < 1500:
            break
        status["state"] = "waiting_gpu"
        status["gpu_used_mib"] = used
        status["waited_s"] = waited
        save_status(status)
        if waited > 6 * 3600:
            raise RuntimeError("gpu wait timeout 6h")
        time.sleep(60)
        waited += 60
    status["waited_s"] = waited


def main():
    lock = open(os.path.join(HOME, "c512-fix.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("already running, exit")
        return
    status = {"state": "starting",
              "started": time.strftime("%F %T KST"), "arms": {}}
    save_status(status)
    wait_gpu(status)
    status["state"] = "running"
    save_status(status)

    # 0) 기존 체크포인트 씨앗1 재현 포함 전수 평가
    r = eval_arm("base", os.path.join(HOME, "c-direct-train"), "303")
    r["steps"] = 2424
    status["arms"]["base"] = r
    save_status(status)

    # 1) 스텝만 2배 (303장)
    out, ts = train_arm("step2x-303", "303", 4848)
    r = eval_arm("step2x-303", out, "303")
    r["steps"], r["train"] = 4848, ts
    status["arms"]["step2x-303"] = r
    save_status(status)

    # 2) 데이터 682장 + 스텝 2배
    out, ts = train_arm("data682-step2x", "682", 4848)
    r = eval_arm("data682-step2x", out, "682")
    r["steps"], r["train"] = 4848, ts
    status["arms"]["data682-step2x"] = r
    save_status(status)

    # 미디어: 최고 팔 기준 GT|base|step2x|data682 사진 + 최고 팔 영상
    arms = status["arms"]
    best = max(arms, key=lambda a: arms[a]["ssim_cond0.6"])
    status["best"] = best
    media_out = os.path.join(HOME, "c512-fix-media")
    cols = ",".join(
        f"{a}:{HOME}/c512-{a}-eval15-cond0.6-seed0"
        for a in ("base", "step2x-303", "data682-step2x"))
    run([PY, "c_reverify.py", "media", "--out", media_out,
         "--cols", cols,
         "--disp", os.path.join(HOME, f"c512-{best}-eval-disp50"),
         "--label", f"c512-{best}"], "media")
    frames = os.path.join(media_out, "frames")
    if os.path.isdir(frames):
        run(["ffmpeg", "-y", "-v", "error", "-framerate", "10",
             "-i", os.path.join(frames, "f%03d.png"),
             "-vf", "scale=1024:288", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart",
             os.path.join(media_out, "gt_vs_c512_fix.mp4")], "ffmpeg")
    status["state"] = "done"
    status["finished"] = time.strftime("%F %T KST")
    save_status(status)
    with open(os.path.join(HOME, "c512-fix-summary.json"), "w") as f:
        json.dump(status, f, ensure_ascii=False, indent=1)
    log("ALL DONE best", best)


if __name__ == "__main__":
    main()
