#!/usr/bin/env python3
"""(깊이센서) 메인 C안 재검증 오케스트레이터 (2026-12-27 Lee 지시).

B 의미윤곽까지만 하고 종료 -> 그 뒤 C 재검증. GPU/큐가 빌 때까지
watcher로 대기한 뒤 단계0~4를 한 번에 하나씩 실행한다.
- 중복 실행 방지: flock (c-reverify.lock)
- 단계 실패 시 중단/기록 (c-reverify-status.json, 단계별 summary)
- 이미 완료된 산출물(metrics/train_summary)은 재사용해 재개 가능
- 게이트: 대표15 cond0.6 SSIM >= B 0.4283+0.01, 엣지 >= B의 80%,
  조건 이득(cond0 대비) 양수. 씨앗은 평가 seed0/1 평균으로 판정.
- 앞 단계에서 가장 좋은 팔을 기준으로 다음 단계 단일 변수 적용.

단계:
0 무학습 진단 guidance/해상도 스윕 (기존 C직접 체크포인트)
1 사전학습 P(303) / E+P(682) / E(682, 사전학습 없음) 분리
2 zero-conv 헤드 작은 무작위 초기화 단독
3 BEV aspect 보존 패딩 vs stretch 단독
4 잔차 주입 위치 s0만 vs 전스케일 단독 (+평가 마스킹 진단)
각 단계 사진(contact sheet)·영상(GT|결과 표시50)·summary json 생성.
Space 로그/커밋은 결과 확정 후 부모 기록 (여기서는 재료만 남김).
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
DS = os.path.join(HOME, "b-depth-dataset-depth")
EDS = os.path.join(HOME, "c-expand-dataset")
PREP = "/mnt/data/c-direct-prep"
EPREP = "/mnt/data/c-expand-prep"
CACHE = os.path.join(HOME, "c-depth-cache")
ECACHE = os.path.join(HOME, "c-expand-cache")
STATUS = os.path.join(HOME, "c-reverify-status.json")
B_SSIM, B_EDGE = 0.4283, 0.3528
GATE_SSIM, GATE_EDGE = B_SSIM + 0.01, B_EDGE * 0.8

# 데이터 구성: label -> (dataset, prep, cache)
DATA = {"303": (DS, PREP, CACHE), "682": (EDS, EPREP, ECACHE)}


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def save_status(d):
    with open(STATUS, "w") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def run(cmd, tag):
    log("RUN", tag, " ".join(cmd[2:]))
    r = subprocess.run(cmd, cwd=HOME)
    log("EXIT", tag, r.returncode)
    if r.returncode != 0:
        raise RuntimeError(f"{tag} failed exit={r.returncode}")
    return r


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


def eval_arm(cfg, arm, guidance, res, ids, disp):
    """대표15 cond0/0.6 x seed0/1 + ref(g7/768/cond0.6/seed0) + 표시50.
    cfg: data, cond_mode, inject. 반환: 판정 dict."""
    dataset, prep, cache = DATA[cfg["data"]]
    train_out = os.path.join(HOME, arm + "-train")
    res_s = f"{res[0]}x{res[1]}"
    out = {}
    for cs in (0.0, 0.6):
        for seed in (0, 1):
            odir = os.path.join(HOME, f"{arm}-eval15-cond{cs}-seed{seed}")
            if not os.path.exists(os.path.join(odir, "metrics.json")):
                run([PY, "c_reverify.py", "eval", "--dataset", dataset,
                     "--prep", prep, "--cache", cache,
                     "--train-out", train_out, "--out", odir,
                     "--pair-ids", ",".join(ids),
                     "--cond-scale", str(cs), "--guidance", str(guidance),
                     "--seed", str(seed), "--res", res_s,
                     "--cond-mode", cfg["cond_mode"],
                     "--inject", cfg["inject"]], f"{arm} eval c{cs} s{seed}")
            out[f"cond{cs}_seed{seed}"] = agg_file(
                os.path.join(odir, "metrics.json"))
    for cs in (0.0, 0.6):
        odir = os.path.join(HOME, f"{arm}-eval15-ref-cond{cs}")
        if not os.path.exists(os.path.join(odir, "metrics.json")):
            run([PY, "c_reverify.py", "eval", "--dataset", dataset,
                 "--prep", prep, "--cache", cache,
                 "--train-out", train_out, "--out", odir,
                 "--pair-ids", ",".join(ids), "--cond-scale", str(cs),
                 "--guidance", "7.0", "--seed", "0", "--res", "768x432",
                 "--cond-mode", cfg["cond_mode"],
                 "--inject", cfg["inject"]], f"{arm} eval ref c{cs}")
        out[f"ref_g7_768_cond{cs}"] = agg_file(
            os.path.join(odir, "metrics.json"))
    odir = os.path.join(HOME, f"{arm}-eval-disp50")
    if not os.path.exists(os.path.join(odir, "metrics.json")):
        run([PY, "c_reverify.py", "eval", "--dataset", dataset,
             "--prep", prep, "--cache", cache,
             "--train-out", train_out, "--out", odir,
             "--pair-ids", ",".join(disp), "--cond-scale", "0.6",
             "--guidance", str(guidance), "--seed", "0",
             "--res", res_s, "--cond-mode", cfg["cond_mode"],
             "--inject", cfg["inject"]], f"{arm} disp50")
    out["disp50"] = agg_file(os.path.join(odir, "metrics.json"))
    s0 = st.mean(out[f"cond0.0_seed{s}"]["ssim"] for s in (0, 1))
    s6 = st.mean(out[f"cond0.6_seed{s}"]["ssim"] for s in (0, 1))
    e6 = st.mean(out[f"cond0.6_seed{s}"]["edge_f1"] for s in (0, 1))
    r0 = out["ref_g7_768_cond0.0"]["ssim"]
    r6 = out["ref_g7_768_cond0.6"]["ssim"]
    re6 = out["ref_g7_768_cond0.6"]["edge_f1"]
    verdict = {"ssim_cond0": round(s0, 4), "ssim_cond0.6": round(s6, 4),
               "cond_gain": round(s6 - s0, 4),
               "edge_cond0.6": round(e6, 4),
               "gate_pass": bool(s6 >= GATE_SSIM and e6 >= GATE_EDGE
                                 and s6 > s0),
               "ref_ssim_cond0": r0, "ref_ssim_cond0.6": r6,
               "ref_cond_gain": round(r6 - r0, 4),
               "ref_edge_cond0.6": re6,
               "ref_gate_pass": bool(r6 >= GATE_SSIM
                                     and re6 >= GATE_EDGE and r6 > r0),
               "evals": out}
    log("VERDICT", arm, json.dumps(
        {k: verdict[k] for k in ("ssim_cond0", "ssim_cond0.6",
                                 "cond_gain", "edge_cond0.6",
                                 "gate_pass")}))
    return verdict


def train_arm(cfg, arm):
    dataset, prep, cache = DATA[cfg["data"]]
    out = os.path.join(HOME, arm + "-train")
    if os.path.exists(os.path.join(out, "train_summary.json")):
        log("skip train done", arm)
        return
    cmd = [PY, "c_reverify.py", "train", "--prep", prep,
           "--cache", cache, "--out", out, "--steps", "2424",
           "--lr-lora", "2e-4", "--lr-enc", "5e-4", "--warmup", "100",
           "--seed", "0", "--cond-mode", cfg["cond_mode"],
           "--inject", cfg["inject"], "--head-init", cfg["head_init"]]
    if cfg.get("init_encoder"):
        cmd += ["--init-encoder", cfg["init_encoder"]]
    run(cmd, f"{arm} train")


def pretrain(data, cond_mode, tag):
    dataset, prep, cache = DATA[data]
    out = os.path.join(HOME, f"c-rev-pretrain-{tag}")
    ckpt = os.path.join(out, "cond_encoder_pretrained.pt")
    if not os.path.exists(ckpt):
        run([PY, "c_reverify.py", "pretrain", "--prep", prep,
             "--cache", cache, "--out", out, "--steps", "2300",
             "--batch", "8", "--lr", "1e-3", "--seed", "0",
             "--cond-mode", cond_mode], f"pretrain {tag}")
    else:
        log("skip pretrain done", tag)
    return ckpt


def media(stage, cols, disp_dir, label):
    out = os.path.join(HOME, f"c-rev-{stage}-media")
    run([PY, "c_reverify.py", "media", "--out", out,
         "--cols", cols, "--disp", disp_dir, "--label", label],
        f"{stage} media")
    run(["ffmpeg", "-y", "-v", "error", "-framerate", "5",
         "-i", os.path.join(out, "frames/f%03d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart",
         os.path.join(out, f"gt_vs_c_rev_{stage}.mp4")],
        f"{stage} ffmpeg")
    return out


def stage_summary(stage, data):
    path = os.path.join(HOME, f"c-rev-{stage}-summary.json")
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    log("STAGE SUMMARY", path)
    return path


def wait_gpu_free(status):
    """B 의미윤곽 등 기존 GPU 작업이 빌 때까지 대기 (최대 6시간).
    자기 자신/부모 셸은 제외하고 알려진 작업 패턴만 본다."""
    pat = ("b-outline-pipeline|sdxl_lora_train.py|c_direct_cond.py|"
           "c_depth_cond.py|c_antimem.py|c_rich.py|c_expand_pretrain.py|"
           "b_pin_components.py|main-queue-20261227|CarlaUnreal|"
           "c_reverify.py")
    waited = 0
    while waited < 21600:
        r = subprocess.run(["pgrep", "-af", pat],
                           capture_output=True, text=True)
        lines = [l for l in r.stdout.splitlines()
                 if "c_reverify_pipeline" not in l]
        m = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True)
        mem = int(m.stdout.strip() or 0)
        if not lines and mem < 2000:
            log(f"GPU FREE waited={waited}s mem={mem}MiB")
            return
        log(f"wait busy={len(lines)} gpu_mem={mem}MiB "
            f"e.g. {lines[0][:120] if lines else '-'}")
        status["state"] = "waiting_gpu"
        status["waited_s"] = waited
        save_status(status)
        time.sleep(60)
        waited += 60
    raise RuntimeError("GPU wait timeout 6h")


def main():
    lock_f = open(os.path.join(HOME, "c-reverify.lock"), "w")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        log("another c-reverify instance holds flock, exit")
        return 2
    status = {"state": "started", "pid": os.getpid(),
              "started": time.strftime("%F %T %Z"), "stages": {}}
    save_status(status)
    ids, disp = ids15(), disp_ids()
    log("eval15", ids)
    try:
        wait_gpu_free(status)
        status["state"] = "running"
        save_status(status)

        # ---- 단계0: 무학습 진단 ----
        status["stage"] = "0_sweep"
        save_status(status)
        s0dir = os.path.join(HOME, "c-rev-s0-sweep")
        if not os.path.exists(os.path.join(s0dir, "sweep0_summary.json")):
            run([PY, "c_reverify.py", "sweep0", "--dataset", DS,
                 "--prep", PREP, "--cache", CACHE,
                 "--train-out", os.path.join(HOME, "c-direct-train"),
                 "--out", s0dir, "--pair-ids", ",".join(ids)],
                "stage0 sweep")
        with open(os.path.join(s0dir, "sweep0_summary.json")) as f:
            sweep = json.load(f)
        # 채택: 엣지 하한 + 조건 이득 양수 우선, 그중 cond0.6 SSIM 최대.
        # (낮은 guidance는 SSIM이 오르지만 엣지가 무너지고 조건 이득이
        # 사라지는 뭉개짐 이득이라 채택에서 제외한다.)
        cand = [r for r in sweep if r["edge_cond0.6"] >= GATE_EDGE
                and r["cond_gain"] > 0] \
            or [r for r in sweep if r["edge_cond0.6"] >= GATE_EDGE] \
            or sweep
        best0 = max(cand, key=lambda r: r["ssim_cond0.6"])
        guidance, res = best0["guidance"], tuple(best0["res"])
        log("stage0 adopted guidance", guidance, "res", res, best0)
        # 단계0 미디어: 채택 설정 vs 기존(g7/768) vs B
        adopt_dir = os.path.join(
            s0dir, f"r{res[0]}_g{guidance}_c0.6_s0")
        ref_dir = os.path.join(s0dir, "r768_g7.0_c0.6_s0")
        media("s0", f"B:{HOME}/b-depth-eval-depth,"
                    f"C-direct-g7:{ref_dir},"
                    f"C-direct-adopt:{adopt_dir}",
              os.path.join(HOME, "c-direct-eval-disp50"),
              "C-direct disp50 (existing)")
        stage_summary("s0", {"sweep": sweep, "adopted": best0,
                             "gate_ssim": GATE_SSIM,
                             "gate_edge": round(GATE_EDGE, 4)})
        status["stages"]["0"] = {"adopted": best0}
        save_status(status)

        # 현재 기준 팔: C직접 (단계0 채택 설정으로 재평가한 값)
        best_cfg = {"data": "303", "cond_mode": "stretch",
                    "inject": "all", "head_init": "zero",
                    "init_encoder": "", "arm": "c-direct",
                    "ssim": best0["ssim_cond0.6"],
                    "cond_gain": best0["cond_gain"]}

        # ---- 단계1: P / E+P / E ----
        status["stage"] = "1_pretrain_expand"
        save_status(status)
        arms1 = {}
        p_init = pretrain("303", "stretch", "303-stretch")
        ep_init = pretrain("682", "stretch", "682-stretch")
        for arm, cfg in [
                ("c-rev-s1-p", {"data": "303", "cond_mode": "stretch",
                                "inject": "all", "head_init": "zero",
                                "init_encoder": p_init}),
                ("c-rev-s1-ep", {"data": "682", "cond_mode": "stretch",
                                 "inject": "all", "head_init": "zero",
                                 "init_encoder": ep_init}),
                ("c-rev-s1-e", {"data": "682", "cond_mode": "stretch",
                                "inject": "all", "head_init": "zero",
                                "init_encoder": ""})]:
            train_arm(cfg, arm)
            v = eval_arm(cfg, arm, guidance, res, ids, disp)
            arms1[arm] = {"cfg": cfg, "verdict": v}
            if v["ssim_cond0.6"] > best_cfg["ssim"]:
                best_cfg = {**cfg, "arm": arm,
                            "ssim": v["ssim_cond0.6"],
                            "cond_gain": v["cond_gain"]}
        b1 = max(arms1, key=lambda a: arms1[a]["verdict"]["ssim_cond0.6"])
        media("s1", f"B:{HOME}/b-depth-eval-depth,"
                    f"C-direct:{ref_dir},"
                    + ",".join(f"{a}:{HOME}/{a}-eval15-cond0.6-seed0"
                               for a in arms1),
              os.path.join(HOME, f"{b1}-eval-disp50"), b1)
        stage_summary("s1", {"arms": arms1, "best_cfg": best_cfg,
                             "guidance": guidance, "res": list(res)})
        status["stages"]["1"] = {"best_cfg": best_cfg}
        save_status(status)

        # ---- 단계2: head small-init 단독 ----
        status["stage"] = "2_head_init"
        save_status(status)
        cfg2 = dict(best_cfg)
        cfg2.pop("arm", None); cfg2.pop("ssim", None)
        cfg2.pop("cond_gain", None)
        # 기준 팔이 사전학습 팔이면 사전학습을 빼고 head-init만 남겨
        # 분리한다 (사전학습 설계에 head 교체가 포함돼 있었음).
        cfg2["init_encoder"] = ""
        cfg2["head_init"] = "small"
        arm2 = "c-rev-s2-head"
        train_arm(cfg2, arm2)
        v2 = eval_arm(cfg2, arm2, guidance, res, ids, disp)
        if v2["ssim_cond0.6"] > best_cfg["ssim"]:
            best_cfg = {**cfg2, "arm": arm2, "ssim": v2["ssim_cond0.6"],
                        "cond_gain": v2["cond_gain"]}
        media("s2", f"B:{HOME}/b-depth-eval-depth,"
                    f"C-direct:{ref_dir},"
                    f"{arm2}:{HOME}/{arm2}-eval15-cond0.6-seed0",
              os.path.join(HOME, f"{arm2}-eval-disp50"), arm2)
        stage_summary("s2", {"cfg": cfg2, "verdict": v2,
                             "best_cfg": best_cfg})
        status["stages"]["2"] = {"best_cfg": best_cfg}
        save_status(status)

        # ---- 단계3: BEV aspect 패딩 ----
        status["stage"] = "3_pad"
        save_status(status)
        cfg3 = {k: best_cfg[k] for k in
                ("data", "cond_mode", "inject", "head_init",
                 "init_encoder")}
        cfg3["cond_mode"] = "pad"
        if cfg3["init_encoder"]:
            # 사전학습도 같은 cond-mode로 다시 해 분포 불일치 제거
            cfg3["init_encoder"] = pretrain(
                cfg3["data"], "pad", f"{cfg3['data']}-pad")
        arm3 = "c-rev-s3-pad"
        train_arm(cfg3, arm3)
        v3 = eval_arm(cfg3, arm3, guidance, res, ids, disp)
        if v3["ssim_cond0.6"] > best_cfg["ssim"]:
            best_cfg = {**cfg3, "arm": arm3, "ssim": v3["ssim_cond0.6"],
                        "cond_gain": v3["cond_gain"]}
        media("s3", f"B:{HOME}/b-depth-eval-depth,"
                    f"C-direct:{ref_dir},"
                    f"{arm3}:{HOME}/{arm3}-eval15-cond0.6-seed0",
              os.path.join(HOME, f"{arm3}-eval-disp50"), arm3)
        stage_summary("s3", {"cfg": cfg3, "verdict": v3,
                             "best_cfg": best_cfg})
        status["stages"]["3"] = {"best_cfg": best_cfg}
        save_status(status)

        # ---- 단계4: 주입 위치 s0만 ----
        status["stage"] = "4_inject"
        save_status(status)
        cfg4 = {k: best_cfg[k] for k in
                ("data", "cond_mode", "inject", "head_init",
                 "init_encoder")}
        # 평가 마스킹 진단: 기준 체크포인트를 s0만으로 평가 (무학습)
        diag = None
        if best_cfg["arm"] != "c-direct":
            dataset, prep, cache = DATA[best_cfg["data"]]
            odir = os.path.join(HOME, "c-rev-s4-maskdiag-eval15")
            if not os.path.exists(os.path.join(odir, "metrics.json")):
                run([PY, "c_reverify.py", "eval", "--dataset", dataset,
                     "--prep", prep, "--cache", cache,
                     "--train-out",
                     os.path.join(HOME, best_cfg["arm"] + "-train"),
                     "--out", odir, "--pair-ids", ",".join(ids),
                     "--cond-scale", "0.6", "--guidance", str(guidance),
                     "--seed", "0", "--res", f"{res[0]}x{res[1]}",
                     "--cond-mode", best_cfg["cond_mode"],
                     "--inject", "s0"], "s4 mask diag")
            diag = agg_file(os.path.join(odir, "metrics.json"))
            log("s4 mask diag", diag)
        cfg4["inject"] = "s0"
        arm4 = "c-rev-s4-s0"
        train_arm(cfg4, arm4)
        v4 = eval_arm(cfg4, arm4, guidance, res, ids, disp)
        if v4["ssim_cond0.6"] > best_cfg["ssim"]:
            best_cfg = {**cfg4, "arm": arm4, "ssim": v4["ssim_cond0.6"],
                        "cond_gain": v4["cond_gain"]}
        media("s4", f"B:{HOME}/b-depth-eval-depth,"
                    f"C-direct:{ref_dir},"
                    f"{arm4}:{HOME}/{arm4}-eval15-cond0.6-seed0",
              os.path.join(HOME, f"{arm4}-eval-disp50"), arm4)
        stage_summary("s4", {"cfg": cfg4, "verdict": v4,
                             "mask_diag": diag, "best_cfg": best_cfg})
        status["stages"]["4"] = {"best_cfg": best_cfg}
        status["state"] = "done"
        status["best_cfg"] = best_cfg
        status["finished"] = time.strftime("%F %T %Z")
        save_status(status)
        log("ALL DONE best", json.dumps(best_cfg))
        return 0
    except Exception as e:
        status["state"] = "failed"
        status["error"] = repr(e)
        status["failed_at"] = time.strftime("%F %T %Z")
        save_status(status)
        log("FAILED", repr(e))
        raise


if __name__ == "__main__":
    sys.exit(main())
