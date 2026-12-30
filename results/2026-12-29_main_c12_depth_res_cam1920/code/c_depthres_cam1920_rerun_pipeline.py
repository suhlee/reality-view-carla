#!/usr/bin/env python3
"""메인 C안 12번 깊이 해상도 검증 카메라1920 조건 재검증 (큐 17번).

Lee 2026-12-29 20:00 KST 결정: 16번(시맨틱 GT 진단) 뒤 마지막.
기존 12번 별도 실행은 RGB1280 조건이라 설계와 달라 미완료였고,
이 파이프라인이 제대로 된 설계로 다시 검증한다. 기존 산출물은
삭제·덮어쓰기 없이 rerun 접미사 이름으로 분리한다.

설계(단일 변수: 깊이 해상도):
- 카메라 어안 RGB 1920x1080 고정, DINO 입력 756x560 고정.
- 깊이만 640x360 vs 960x540 vs 1920x1080 (같은 수집본 깊이1920에서
  중심 서브샘플 factor3/2/1 파생).
- 640 팔 = cam1920 기준선 prep/학습/평가 재사용(대표15 0.4898,
  조건이득 +0.0260, 엣지 0.2914, PSNR 17.46, 표시50 0.4194).
- 960/1920 팔만 303쌍 2424스텝 seed0 같은 레시피로 학습, 조건 68채널.
- 평가 대표15 조건0/0.6 x seed0/1, 표시50, 교차
  640학습+1920조건 / 1920학습+640조건.
- 게이트(팔별 640 대비): 대표15 ΔSSIM >= +0.01, 엣지 유지 80% 이상,
  표시50 하락 없음. 배경 움직임은 참고 지표(게이트 아님).
- 깊이센서 모드 어안4+깊이만, 시맨틱 GT 입력 금지, Model3,
  후방8m/상방5m, 생성 512x288.

완료 후 자동 산출: 사진 GT|기준선|최선팔(+3팔 보조), 영상 GT|최선팔
H.264 1024x288 yuv420p 10fps faststart(ffprobe 검증), 의견 초안 md,
요약 JSON. 수동 후속(의견 보고, 깊이 Space 로그, main-depth-camera
커밋)은 요약 체크리스트에 pending_manual로 남긴다.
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
STATUS = os.path.join(HOME, "c-depthres-cam1920-rerun-status.json")
SUMMARY = os.path.join(HOME, "c-depthres-cam1920-rerun-summary.json")
COND_DIFF = os.path.join(HOME, "c-depthres-cam1920-rerun-cond-diff.json")
MEDIA = os.path.join(HOME, "c-depthres-cam1920-rerun-media")
OPINION = os.path.join(HOME, "c-depthres-cam1920-rerun-opinion.md")
DS = "b-depth1920-dataset"
DATA = "/mnt/data/c-depth1920-data"
CACHE = "c-cam1920-cache"
IDS = ("town15_clear_frame_000010,town15_clear_frame_000082,"
       "town15_clear_frame_000124,town15_clear_frame_000163,"
       "town15_clear_frame_000205,town15_clear_frame_000247,"
       "town10_rain_frame_000010,town10_rain_frame_000037,"
       "town10_rain_frame_000064,town10_rain_frame_000094,"
       "town10_rain_frame_000121,town10_rain_frame_000154,"
       "town10_clear_frame_000010,town12_clear_frame_000034,"
       "town12_cloudy_frame_000199")
PREP = {640: "/mnt/data/c-cam1920-prep",
        960: "/mnt/data/c-cam1920-depth960-prep",
        1920: "/mnt/data/c-cam1920-depth1920-prep"}
TRAIN = {640: "c-cam1920-train",
         960: "c-cam1920-depth960-train",
         1920: "c-cam1920-depth1920-train"}
BASELINE = {"rep15_cond0": 0.4638, "rep15_cond0.6": 0.4898,
            "cond_gain": 0.0260, "edge_cond0.6": 0.2914,
            "psnr_cond0.6": 17.46, "disp50_ssim": 0.4194}
status = {"state": "running", "item": 17,
          "name": "12번 깊이 해상도 검증 카메라1920 조건 재검증 "
                  "(640 vs 960 vs 1920)",
          "design": "cam1920 fixed, DINO 756x560 fixed, depth-res "
                    "640/960/1920 single variable, 640=baseline reuse",
          "decision": "2026-12-29 20:00 KST Lee, after item16, last",
          "baseline_cam1920": BASELINE}


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def save(stage, note=""):
    status["stage"] = stage
    status["time"] = time.strftime("%F %T KST")
    if note:
        status["note"] = note
    tmp = STATUS + ".tmp"
    with open(tmp, "w") as f:
        json.dump(status, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATUS)
    log("===", stage, note)


def fail(msg):
    status["state"] = "failed"
    save("fail", msg)
    sys.exit(1)


def run(cmd, label, env=None):
    log("RUN", label, " ".join(cmd))
    e = dict(os.environ)
    e["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if env:
        e.update(env)
    r = subprocess.run(cmd, cwd=HOME, env=e)
    if r.returncode != 0:
        fail(f"{label} exit {r.returncode}")


def ev(out, prep, train_out, cond, seed, ids):
    if not os.path.exists(os.path.join(HOME, out, "metrics.json")):
        run([PY, "c_reverify.py", "eval", "--dataset", DS, "--prep", prep,
             "--cache", CACHE, "--train-out", train_out, "--out", out,
             "--pair-ids", ids, "--cond-scale", str(cond),
             "--guidance", "3.0", "--seed", str(seed),
             "--res", "512x288", "--cond-mode", "stretch",
             "--inject", "all"], f"eval {out}")


def wait_gpu():
    save("wait_gpu", "GPU 점유·16번 프로세스 해제 대기")
    waited = 0
    while True:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True)
        used = int(r.stdout.strip() or 99999)
        busy = subprocess.run(
            ["pgrep", "-f",
             "CarlaUnreal|c_gtsem_|c_gtsem_pipeline.py|"
             "c_queue_supervisor.py|c_predsem_pipeline.py|"
             "c_viewnext_pipeline.py"],
            capture_output=True, text=True).stdout.strip()
        if used < 1500 and not busy:
            break
        log("wait gpu used MiB", used, "busy", bool(busy),
            "waited_s", waited)
        status["gpu_used_mib"] = used
        status["waited_s"] = waited
        save("wait_gpu", "GPU 점유·16번 프로세스 해제 대기")
        if waited > 18 * 3600:
            fail("gpu wait timeout 18h")
        time.sleep(60)
        waited += 60
    status["waited_s"] = waited


def background_motion(eval_dir):
    """표시50 프레임간 변화·처음-마지막 차이, 결과 vs GT (참고 지표)."""
    import numpy as np
    from PIL import Image
    m = json.load(open(os.path.join(HOME, eval_dir, "metrics.json")))
    gt, res = [], []
    for p in m["pairs"]:
        gt.append(np.asarray(Image.open(os.path.join(
            HOME, eval_dir, p["id"] + "_gt.png")).convert("L"),
            dtype=np.float32) / 255.0)
        res.append(np.asarray(Image.open(os.path.join(
            HOME, eval_dir, p["id"] + "_after.png")).convert("L"),
            dtype=np.float32) / 255.0)

    def step(frames):
        return float(np.mean([np.abs(frames[i + 1] - frames[i]).mean()
                              for i in range(len(frames) - 1)]))

    def span(frames):
        return float(np.abs(frames[-1] - frames[0]).mean())

    g_step, r_step = step(gt), step(res)
    g_span, r_span = span(gt), span(res)
    return {
        "frames": len(gt),
        "gt_step_mean_abs": round(g_step, 4),
        "result_step_mean_abs": round(r_step, 4),
        "step_ratio_pct_of_gt": round(100.0 * r_step / max(g_step, 1e-9), 1),
        "gt_first_last_mean_abs": round(g_span, 4),
        "result_first_last_mean_abs": round(r_span, 4),
        "first_last_ratio_pct_of_gt": round(
            100.0 * r_span / max(g_span, 1e-9), 1),
        "note": "판정 참고 지표, 게이트 아님",
    }


def main():
    lock = open(os.path.join(HOME, "c-depthres-cam1920-rerun.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("already running, exit")
        return 2
    os.chdir(HOME)
    sys.path.insert(0, HOME)
    from c_reverify import agg
    status["started"] = time.strftime("%F %T KST")

    # --- 수집 확인 (CPU): 기존 RGB1920+깊이1920 수집본 재사용 ---
    save("collect_check", "기존 수집본 완전성 확인")
    manifest = json.load(open(os.path.join(HOME, DS, "manifest.json")))
    pairs = manifest["pairs"]
    train_n = sum(1 for q in pairs if q["split"] == "train")
    missing = []
    for q in pairs[::37]:  # 표본 점검
        frame = "frame_%06d" % q["source_frame_index"]
        for name in ("front", "rear", "left", "right"):
            for suf in (".png", "_depth.png"):
                p = os.path.join(DATA, q["run"], frame, name + suf)
                if not os.path.exists(p):
                    missing.append(p)
    status["collection"] = {
        "mode": "existing RGB1920+depth1920 collection reused",
        "pairs": len(pairs), "train_pairs": train_n,
        "sample_missing": missing[:10],
    }
    if len(pairs) != 530 or train_n != 303 or missing:
        fail("수집본 불완전: pairs/train/missing 확인 필요")
    # 기준선(640) 재사용 파일 확인
    for p in (os.path.join(PREP[640], "prep_meta.json"),
              os.path.join(HOME, TRAIN[640], "train_summary.json"),
              os.path.join(HOME, "c-cam1920-eval15-cond0.6-seed0",
                           "metrics.json"),
              os.path.join(HOME, "c-cam1920-eval-disp50",
                           "metrics.json")):
        if not os.path.exists(p):
            fail(f"기준선 재사용 파일 없음: {p}")
    base_meta = json.load(open(os.path.join(PREP[640], "prep_meta.json")))
    if not (base_meta.get("camera_res") == [1920, 1080]
            and base_meta.get("dino_input") == [756, 560]
            and base_meta.get("depth_res") == [640, 360]
            and base_meta.get("cond_channels") == 68):
        fail(f"기준선 prep 규격 불일치: {base_meta}")
    save("collect_check", "수집본·기준선 재사용 확정")

    # --- prep 960/1920 (CPU 전용) ---
    for arm, factor in ((960, 2), (1920, 1)):
        if not os.path.exists(os.path.join(PREP[arm], "prep_meta.json")):
            save(f"prep{arm}", f"factor{factor} CPU")
            run([PY, "c_depthres_cam1920_rerun_prep.py", "--dataset", DS,
                 "--data-root", DATA, "--cam1920-prep", PREP[640],
                 "--factor", str(factor), "--out", PREP[arm]],
                f"prep{arm}", env={"CUDA_VISIBLE_DEVICES": ""})
        meta = json.load(open(os.path.join(PREP[arm], "prep_meta.json")))
        want = [1920 // factor, 1080 // factor]
        if not (meta.get("camera_res") == [1920, 1080]
                and meta.get("dino_input") == [756, 560]
                and meta.get("depth_res") == want
                and meta.get("cond_channels") == 68):
            fail(f"prep{arm} 규격 불일치: {meta}")

    # --- 조건 차이 분석 (CPU) ---
    save("cond_diff", "640/960/1920 조건 차이")
    import numpy as np

    def load(prep):
        meta = json.load(open(os.path.join(prep, "prep_meta.json")))
        n = len(meta["pairs"])
        return {
            "meta": {k: meta[k] for k in meta
                     if k not in ("pairs", "feat_mean", "feat_std")},
            "feat": np.memmap(os.path.join(prep, "bev_feat.f16"),
                              dtype=np.float16, mode="r",
                              shape=(n, 120, 120, 64)),
            "extra": np.memmap(os.path.join(prep, "bev_extra.f16"),
                               dtype=np.float16, mode="r",
                               shape=(n, 120, 120, 3)),
            "canny": np.memmap(os.path.join(prep, "canny.u8"),
                               dtype=np.uint8, mode="r",
                               shape=(n, 432, 768)),
            "grid_depth": np.memmap(os.path.join(prep, "grid_depth.f16"),
                                    dtype=np.float16, mode="r",
                                    shape=(n, 4, 2160)),
        }

    def diff(X, Y):
        idx = list(range(0, 530, 5))
        fd = np.abs(np.asarray(X["feat"][idx], dtype=np.float32)
                    - np.asarray(Y["feat"][idx], dtype=np.float32))
        ex = np.asarray(X["extra"][idx], dtype=np.float32)
        ey = np.asarray(Y["extra"][idx], dtype=np.float32)
        seen = (ex[..., 2] > 0) & (ey[..., 2] > 0)
        cx = np.asarray(X["canny"][idx]) > 0
        cy = np.asarray(Y["canny"][idx]) > 0
        gd = np.abs(np.asarray(X["grid_depth"][idx], dtype=np.float32)
                    - np.asarray(Y["grid_depth"][idx], dtype=np.float32))
        return {
            "feat_mean_abs_diff": round(float(fd.mean()), 4),
            "feat_cell_changed_frac": round(
                float((fd.max(axis=-1) > 0.01).mean()), 4),
            "height_mean_abs_diff_m": round(
                float(np.abs(ex[..., 0] - ey[..., 0])[seen].mean()), 4),
            "coverage_x": round(float((ex[..., 2] > 0).mean()), 4),
            "coverage_y": round(float((ey[..., 2] > 0).mean()), 4),
            "canny_iou": round(float((cx & cy).sum()
                                     / max((cx | cy).sum(), 1)), 4),
            "grid_depth_median_abs_diff_m": round(float(np.median(gd)), 4),
        }

    A, B, C = load(PREP[640]), load(PREP[960]), load(PREP[1920])
    cond_diff = {"meta640": A["meta"], "meta960": B["meta"],
                 "meta1920": C["meta"],
                 "640_vs_960": diff(A, B), "960_vs_1920": diff(B, C),
                 "640_vs_1920": diff(A, C)}
    with open(COND_DIFF, "w") as f:
        json.dump(cond_diff, f, ensure_ascii=False, indent=2)
    log(json.dumps(cond_diff, ensure_ascii=False))

    # --- GPU 대기 (16번·CARLA와 경합 금지) ---
    wait_gpu()

    if not os.path.exists(os.path.join(HOME, CACHE, "latents.pt")):
        fail("cam1920 캐시 latents.pt 없음: 기준선 재사용 불가")

    disp = ",".join([p["id"] for p in pairs
                     if p["split"] == "disp"][30:80])

    # 640 팔은 기준선 학습/평가 재사용, 960/1920만 학습
    for arm in (960, 1920):
        if not os.path.exists(os.path.join(
                HOME, TRAIN[arm], "train_summary.json")):
            save(f"train{arm}", "303쌍 2424스텝 seed0")
            run([PY, "c_reverify.py", "train", "--prep", PREP[arm],
                 "--cache", CACHE, "--out", TRAIN[arm],
                 "--steps", "2424", "--lr-lora", "2e-4",
                 "--lr-enc", "5e-4", "--warmup", "100", "--seed", "0",
                 "--cond-mode", "stretch", "--inject", "all",
                 "--head-init", "zero"], f"train{arm}")
        ts = json.load(open(os.path.join(
            HOME, TRAIN[arm], "train_summary.json")))
        if not (ts.get("steps") == 2424 and ts.get("seed") == 0
                and ts.get("train_pairs") == 303
                and ts.get("cond_channels") == 68):
            fail(f"train{arm} 규격 불일치: {ts}")
        save(f"eval{arm}", "대표15 cond0/0.6 seed0/1 + 표시50")
        for cs in (0.0, 0.6):
            for seed in (0, 1):
                ev(f"c-cam1920-depth{arm}-eval15-cond{cs}-seed{seed}",
                   PREP[arm], TRAIN[arm], cs, seed, IDS)
        ev(f"c-cam1920-depth{arm}-eval-disp50",
           PREP[arm], TRAIN[arm], 0.6, 0, disp)

    save("cross", "640학습+1920조건 / 1920학습+640조건")
    for seed in (0, 1):
        ev(f"c-cam1920-depth640x1920-eval15-cond0.6-seed{seed}",
           PREP[1920], TRAIN[640], 0.6, seed, IDS)
        ev(f"c-cam1920-depth1920x640-eval15-cond0.6-seed{seed}",
           PREP[640], TRAIN[1920], 0.6, seed, IDS)

    save("summary", "집계+배경움직임+미디어+의견초안")

    def A_(path):
        return agg(json.load(open(os.path.join(HOME, path))))

    def arm_result(arm):
        if arm == 640:
            e = {(cs, s): A_(f"c-cam1920-eval15-cond{cs}-seed{s}"
                             "/metrics.json")
                 for cs in (0.0, 0.6) for s in (0, 1)}
            d = A_("c-cam1920-eval-disp50/metrics.json")
            disp_dir = "c-cam1920-eval-disp50"
        else:
            e = {(cs, s): A_(f"c-cam1920-depth{arm}-eval15-cond{cs}"
                             f"-seed{s}/metrics.json")
                 for cs in (0.0, 0.6) for s in (0, 1)}
            d = A_(f"c-cam1920-depth{arm}-eval-disp50/metrics.json")
            disp_dir = f"c-cam1920-depth{arm}-eval-disp50"
        s0 = st.mean(e[(0.0, s)]["ssim"] for s in (0, 1))
        s6 = st.mean(e[(0.6, s)]["ssim"] for s in (0, 1))
        return {"rep15_cond0": round(s0, 4),
                "rep15_cond0.6": round(s6, 4),
                "cond_gain": round(s6 - s0, 4),
                "edge_cond0.6": round(
                    st.mean(e[(0.6, s)]["edge_f1"] for s in (0, 1)), 4),
                "psnr_cond0.6": round(
                    st.mean(e[(0.6, s)]["psnr"] for s in (0, 1)), 4),
                "disp50": d,
                "background_motion": background_motion(disp_dir),
                "evals": {f"cond{cs}_seed{s}": e[(cs, s)]
                          for cs in (0.0, 0.6) for s in (0, 1)}}

    def cross(tag):
        return {"rep15_cond0.6": round(st.mean(
                    A_(f"c-cam1920-depth{tag}-eval15-cond0.6-seed{s}"
                       "/metrics.json")["ssim"] for s in (0, 1)), 4),
                "edge": round(st.mean(
                    A_(f"c-cam1920-depth{tag}-eval15-cond0.6-seed{s}"
                       "/metrics.json")["edge_f1"] for s in (0, 1)), 4),
                "psnr": round(st.mean(
                    A_(f"c-cam1920-depth{tag}-eval15-cond0.6-seed{s}"
                       "/metrics.json")["psnr"] for s in (0, 1)), 4)}

    results = {arm: arm_result(arm) for arm in (640, 960, 1920)}
    r640 = results[640]

    def gate(arm):
        r = results[arm]
        delta = round(r["rep15_cond0.6"] - r640["rep15_cond0.6"], 4)
        edge_keep = round(r["edge_cond0.6"]
                          / max(r640["edge_cond0.6"], 1e-9), 4)
        disp_delta = round(r["disp50"]["ssim"]
                           - r640["disp50"]["ssim"], 4)
        return {"rep15_delta_vs_640": delta,
                "edge_retention_vs_640": edge_keep,
                "disp50_delta_vs_640": disp_delta,
                "criterion": "rep15 delta >= +0.01 and edge retention "
                             ">= 0.80 and disp50 delta >= 0",
                "gate_pass": bool(delta >= 0.01 and edge_keep >= 0.80
                                  and disp_delta >= 0)}

    gates = {960: gate(960), 1920: gate(1920)}
    best_arm = max((960, 1920),
                   key=lambda a: results[a]["rep15_cond0.6"])
    summary = {
        "item": 17,
        "name": status["name"],
        "design": "camera RGB1920x1080 fixed, DINO input 756x560 "
                  "fixed, depth 640/960/1920 derived from same "
                  "depth1920 collection, 640 arm = cam1920 baseline "
                  "reuse, 303 pairs / 2424 steps / seed0 / 68ch",
        "decision": status["decision"],
        "baseline_cam1920_depth640_reference": BASELINE,
        "depth640": results[640], "depth960": results[960],
        "depth1920": results[1920],
        "cross_640train_1920cond": cross("640x1920"),
        "cross_1920train_640cond": cross("1920x640"),
        "gate_vs_640": {str(a): gates[a] for a in (960, 1920)},
        "best_arm": best_arm,
        "collection": status.get("collection"),
        "cond_diff_file": os.path.basename(COND_DIFF),
        "limitation": "derived depth (center subsample) may differ from "
                      "native sensor rendering aliasing; 3 missing "
                      "sunset frames shared across arms; canny color "
                      "BEV input RGB1280 identical across arms",
        "report_checklist": {
            "photo_gt_baseline_best": "auto",
            "photo_gt_640_960_1920": "auto",
            "video_gt_best_h264_1024x288_yuv420p_10fps_faststart": "auto",
            "opinion_draft_md": "auto",
            "opinion_report_to_lee": "pending_manual",
            "depth_space_log": "pending_manual",
            "github_main_depth_camera_commit": "pending_manual",
        },
    }

    # --- 미디어: 사진 GT|기준선|최선팔, 보조 3팔, 영상 GT|최선팔 ---
    best_eval = f"c-cam1920-depth{best_arm}-eval15-cond0.6-seed0"
    best_disp = f"c-cam1920-depth{best_arm}-eval-disp50"
    run([PY, "c_reverify.py", "media", "--out", MEDIA,
         "--cols",
         f"baseline640:{HOME}/c-cam1920-eval15-cond0.6-seed0,"
         f"depth{best_arm}:{HOME}/{best_eval}",
         "--disp", os.path.join(HOME, best_disp),
         "--label", f"C cam1920 depth{best_arm} rerun"], "media best")
    run([PY, "c_reverify.py", "media",
         "--out", os.path.join(MEDIA, "media3"),
         "--cols",
         f"d640:{HOME}/c-cam1920-eval15-cond0.6-seed0,"
         f"d960:{HOME}/c-cam1920-depth960-eval15-cond0.6-seed0,"
         f"d1920:{HOME}/c-cam1920-depth1920-eval15-cond0.6-seed0",
         "--label", "C cam1920 depth-res rerun 3arm"], "media 3arm")
    video = os.path.join(
        MEDIA, f"gt_vs_c_cam1920_depth{best_arm}_rerun.mp4")
    run(["ffmpeg", "-y", "-v", "error", "-framerate", "10",
         "-i", os.path.join(MEDIA, "frames/f%03d.png"),
         "-vf", "scale=1024:288", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-r", "10", "-movflags", "+faststart",
         video], "ffmpeg")
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries",
         "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames",
         "-of", "default=noprint_wrappers=1", video], text=True)
    summary["media"] = {
        "photo_gt_baseline_best": os.path.join(MEDIA, "contact_sheet.jpg"),
        "photo_gt_640_960_1920": os.path.join(
            MEDIA, "media3", "contact_sheet.jpg"),
        "video_gt_best": video,
        "video_probe": probe.strip(),
    }
    for token in ("codec_name=h264", "width=1024", "height=288",
                  "pix_fmt=yuv420p"):
        if token not in probe:
            fail(f"영상 규격 불일치 {token}: {probe}")

    # --- 의견 초안 (자동) ---
    def row(arm):
        r = results[arm]
        bm = r["background_motion"]
        return (f"| 깊이{arm} | {r['rep15_cond0.6']:.4f} | "
                f"{r['cond_gain']:+.4f} | {r['edge_cond0.6']:.4f} | "
                f"{r['psnr_cond0.6']:.2f} | {r['disp50']['ssim']:.4f} | "
                f"{bm['step_ratio_pct_of_gt']:.1f}% | "
                f"{bm['first_last_ratio_pct_of_gt']:.1f}% |")

    verdict_lines = []
    for arm in (960, 1920):
        g = gates[arm]
        verdict_lines.append(
            f"- 깊이{arm}: 대표15 Δ{g['rep15_delta_vs_640']:+.4f}, "
            f"엣지 유지 {g['edge_retention_vs_640'] * 100:.1f}%, "
            f"표시50 Δ{g['disp50_delta_vs_640']:+.4f} -> 게이트 "
            f"{'통과' if g['gate_pass'] else '미달'}")
    opinion = "\n".join([
        "# 메인 C안 12번 깊이 해상도 검증 카메라1920 조건 재검증 의견 초안",
        "",
        f"- 큐 17번, 완료 {time.strftime('%F %T KST')}. 카메라1920·"
        "DINO 756x560 고정, 깊이만 640/960/1920 단일 변수, "
        "640 팔은 cam1920 기준선 재사용, 303쌍/2424스텝/seed0/68채널.",
        "",
        "| 팔 | 대표15 | 조건이득 | 엣지 | PSNR | 표시50 | 배경움직임"
        "(프레임간, GT대비) | 배경움직임(처음-마지막, GT대비) |",
        "|---|---|---|---|---|---|---|---|",
        row(640), row(960), row(1920),
        "",
        f"- 교차 640학습+1920조건 대표15 "
        f"{summary['cross_640train_1920cond']['rep15_cond0.6']:.4f}, "
        f"1920학습+640조건 "
        f"{summary['cross_1920train_640cond']['rep15_cond0.6']:.4f}.",
        f"- 최선팔(960/1920 중 대표15 기준): 깊이{best_arm}.",
        *verdict_lines,
        "",
        "## 해석 틀 (보고 전 검토·보완)",
        "- 효과: 게이트 통과 팔이 있으면 깊이 해상도가 조건 정보량을 "
        "실제로 늘렸는지 조건 차이(cond-diff)와 교차 결과로 뒷받침할 것.",
        "- 실패/미달: 조건 텐서 병목인지, 파생 깊이(중심 서브샘플) "
        "한계인지, 씨앗 노이즈 범위인지 구분할 것.",
        "- 다음 후보: 통과 시 수집·연산 비용 대비 채택 판단(Lee 결정), "
        "미달 시 깊이 해상도는 640 유지하고 조건 인코더/텐서 해상도 "
        "쪽이 우선인지 의견 제시.",
        "- 한계: 파생 깊이는 네이티브 센서 렌더링과 앨리어싱이 다를 수 "
        "있고, 누락 3프레임은 전 팔 공유.",
        "",
        "## 완료 후 체크리스트",
        "- [x] 사진 GT|기준선|최선팔, 보조 GT|640|960|1920",
        "- [x] 영상 GT|최선팔 H.264 1024x288 yuv420p 10fps faststart",
        "- [x] 의견 초안(이 파일)",
        "- [ ] 의견 보고(Lee)",
        "- [ ] 깊이 Space '리얼리티뷰 깊이센서 재실험' 로그",
        "- [ ] GitHub main-depth-camera 커밋(해시 보고)",
        "",
    ])
    with open(OPINION, "w") as f:
        f.write(opinion)
    summary["opinion_draft"] = OPINION

    with open(SUMMARY, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log(json.dumps({k: summary[k] for k in
                    ("best_arm", "gate_vs_640",
                     "cross_640train_1920cond",
                     "cross_1920train_640cond")}, ensure_ascii=False))
    status["summary_file"] = os.path.basename(SUMMARY)
    status["best_arm"] = best_arm
    status["gate_vs_640"] = summary["gate_vs_640"]
    status["media"] = summary["media"]
    status["opinion_draft"] = OPINION
    status["report_checklist"] = summary["report_checklist"]
    status["state"] = "done"
    status["finished"] = time.strftime("%F %T KST")
    save("done", "summary/media/opinion ready; manual: opinion report, "
                 "Space log, main-depth-camera commit")
    log("ALL DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
