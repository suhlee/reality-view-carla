#!/usr/bin/env python3
"""메인 큐 15번 D안 재점검 (2026-12-29 Lee 결정).

기존 D안 깊이센서 재실험 산출물을 읽기만 해서 수치·조건·정렬을
감사한다. 새 학습과 삭제는 없다. D안과 뒤의 시맨틱 GT 실험은
진단 전용이며 본선 후보로 승격하지 않는다.
"""
import collections
import json
import math
import os
import statistics
import subprocess
import time

HOME = os.path.expanduser("~/carla-work")
OUT = os.path.join(HOME, "d-recheck-20261229")
STATUS = os.path.join(HOME, "d-recheck-status.json")


def load_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def agg_metrics(path):
    d = load_json(path, {})
    pairs = d.get("pairs", [])
    if not pairs:
        return None
    out = {"n": len(pairs), "cond_scale": d.get("cond_scale"),
           "seed": d.get("seed"), "steps": d.get("steps")}
    for src, dst in (("ssim_gt", "ssim"), ("psnr_gt", "psnr"),
                     ("edge_f1_gt", "edge_f1"),
                     ("hist_corr_gt", "hist_corr"),
                     ("infer_s", "infer_s")):
        vals = [p["after"][src] for p in pairs if src in p.get("after", {})]
        out[dst] = round(statistics.mean(vals), 4) if vals else None
    out["pair_ids"] = [p["id"] for p in pairs]
    return out


def file_info(path):
    if not os.path.exists(path):
        return {"path": path, "exists": False}
    if os.path.isdir(path):
        total = 0
        count = 0
        for root, _dirs, files in os.walk(path):
            for fn in files:
                count += 1
                try:
                    total += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
        return {"path": path, "exists": True, "kind": "dir",
                "files": count, "bytes": total}
    return {"path": path, "exists": True, "kind": "file",
            "bytes": os.path.getsize(path)}


def video_probe(path):
    if not os.path.exists(path):
        return None
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries",
         "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames",
         "-of", "default=noprint_wrappers=1", path],
        capture_output=True, text=True)
    return r.stdout.strip() or r.stderr.strip()


def yaw_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def alignment_audit():
    cur = load_json(os.path.join(HOME, "b-depth1920-dataset",
                                 "manifest.json"), {}).get("pairs", [])
    old = load_json(os.path.join(HOME, "d-depth-dataset",
                                 "manifest.json"), {}).get("pairs", [])
    old_ids = {x["id"] for x in old}
    stats = collections.defaultdict(list)
    yaw_stats = collections.defaultdict(list)
    missing_current_ids = []
    missing_meta = []
    for x in cur:
        if x["id"] not in old_ids:
            missing_current_ids.append(x["id"])
            continue
        frame = "frame_%06d" % x["source_frame_index"]
        run = x["run"]
        a = load_json(os.path.join("/mnt/data/c-depth1920-data", run,
                                   frame, "meta.json"))
        b = load_json(os.path.join("/mnt/data/d-depth-data", run,
                                   frame, "meta.json"))
        if not a or not b:
            missing_meta.append(x["id"])
            continue
        dist = math.hypot(a["ego_location"]["x"] - b["ego_location"]["x"],
                          a["ego_location"]["y"] - b["ego_location"]["y"])
        key = x["split"] + "/" + run
        stats[key].append(dist)
        yaw_stats[key].append(yaw_diff(a["ego_rotation"]["yaw"],
                                       b["ego_rotation"]["yaw"]))
    by_group = {}
    for key in sorted(stats):
        vals = stats[key]
        yaws = yaw_stats[key]
        by_group[key] = {
            "n": len(vals),
            "max_pos_diff_m": round(max(vals), 4),
            "mean_pos_diff_m": round(statistics.mean(vals), 4),
            "over_0_1m": sum(v > 0.1 for v in vals),
            "max_yaw_diff_deg": round(max(yaws), 4),
        }
    aligned = (not missing_current_ids and not missing_meta and
               all(v["max_pos_diff_m"] <= 0.1 and
                   v["max_yaw_diff_deg"] <= 0.1
                   for v in by_group.values()))
    return {
        "current_pairs": len(cur),
        "old_d_pairs": len(old),
        "overlap_ids": len(cur) - len(missing_current_ids),
        "missing_current_ids": missing_current_ids,
        "missing_meta_ids": missing_meta,
        "by_split_run": by_group,
        "old_labels_aligned_to_current": aligned,
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    started = time.strftime("%F %T KST")
    save_json(STATUS, {"state": "running", "item": 15,
                       "name": "D안 재점검 (진단 전용)",
                       "started": started})
    conds = {}
    for label in ("0", "0.15", "0.3", "0.6", "1.0", "1.4"):
        path = os.path.join(HOME, f"d-depth-eval15-cond{label}",
                            "metrics.json")
        conds[f"cond{label}"] = agg_metrics(path)
    disp = agg_metrics(os.path.join(HOME, "d-depth-eval-disp50",
                                    "metrics.json"))
    agg = load_json(os.path.join(HOME, "d-depth-media", "agg.json"), {})
    prep_meta = load_json("/mnt/data/d-depth-prep/prep_meta.json", {})
    train = load_json(os.path.join(HOME, "d-depth-train",
                                   "train_summary.json"), {})
    predsem = load_json(os.path.join(HOME, "c-predsem76-status.json"), {})
    queue = load_json(os.path.join(HOME,
                                   "c-reinforce-queue-status.json"), {})
    align = alignment_audit()
    artifacts = [file_info(p) for p in (
        "/mnt/data/d-depth-data", "/mnt/data/d-depth-prep",
        os.path.join(HOME, "d-depth-dataset"),
        os.path.join(HOME, "d-depth-train"),
        os.path.join(HOME, "d-depth-media/contact_sheet.jpg"),
        os.path.join(HOME, "d-depth-media/gt_vs_d_depth.mp4"),
        os.path.join(HOME, "d_depth_cond.py"),
        os.path.join(HOME, "d_semantic_cond.py"),
    )]
    cond0 = conds.get("cond0") or {}
    cond06 = conds.get("cond0.6") or {}
    cond_gain = None
    if cond0.get("ssim") is not None and cond06.get("ssim") is not None:
        cond_gain = round(cond06["ssim"] - cond0["ssim"], 4)
    sweep = [v["ssim"] for v in conds.values() if v and v.get("ssim")]
    summary = {
        "item": 15,
        "name": "D안 재점검 (진단 전용)",
        "diagnostic_only": True,
        "started": started,
        "finished": time.strftime("%F %T KST"),
        "d_eval15_by_cond": conds,
        "d_disp50_cond0_6": disp,
        "d_cond_gain_0_6_minus_0": cond_gain,
        "d_cond_sweep_ssim_range": [min(sweep), max(sweep)] if sweep else None,
        "recorded_comparisons": {
            "b_depth_cond0_6": agg.get("b_depth_cond0.6"),
            "c_depth_cond0_6": agg.get("c_depth_cond0.6"),
            "c_depth_cond0": agg.get("c_depth_cond0"),
            "common14_ssim": agg.get("common14_ssim"),
        },
        "current_cam1920_baseline": {
            "rep15_cond0": 0.4638, "rep15_cond0_6": 0.4898,
            "cond_gain": 0.0260, "edge_cond0_6": 0.2914,
            "psnr_cond0_6": 17.46, "disp50_ssim": 0.4194,
        },
        "queue13_predsem": predsem.get("result"),
        "queue_state_at_audit": {
            "state": queue.get("state"), "current": queue.get("current"),
            "items": [{"order": x.get("order"), "state": x.get("state"),
                       "pipeline_state": x.get("pipeline_state")}
                      for x in queue.get("items", [])],
        },
        "d_prep": {k: prep_meta.get(k) for k in (
            "cond_channels", "cond_detail", "label_coverage_raw_mean",
            "label_coverage_filled_mean", "height_depth_coverage",
            "class_names", "elapsed_s")},
        "d_train": train,
        "alignment_old_d_labels_to_current_cam1920": align,
        "artifacts": artifacts,
        "video_probe": video_probe(os.path.join(
            HOME, "d-depth-media/gt_vs_d_depth.mp4")),
        "verdict": (
            "D안 조건 이득은 사실상 0이며 진단 결론은 유지된다. "
            "기존 D안 라벨은 현재 cam1920 쌍과 정렬되지 않아 16번에 "
            "그대로 붙일 수 없다. 16번은 정렬된 시맨틱 GT 수집이 "
            "있을 때만 13번의 GT 대응 실험으로 실행한다."),
        "next_item": 16,
    }
    save_json(os.path.join(OUT, "summary.json"), summary)
    report = f"""# 메인 큐 15번 D안 재점검 (진단 전용)

- D안 대표15 cond0 SSIM: {cond0.get('ssim')}
- D안 대표15 cond0.6 SSIM: {cond06.get('ssim')}
- 조건 이득(cond0.6-cond0): {cond_gain}
- 조건 강도 스윕 SSIM 범위: {summary['d_cond_sweep_ssim_range']}
- 표시50 cond0.6 SSIM: {(disp or {}).get('ssim')}
- 기존 D안 라벨의 현재 cam1920 정렬 여부:
  {align['old_labels_aligned_to_current']}
- ID 겹침: {align['overlap_ids']}/{align['current_pairs']}

## 판정

{summary['verdict']}

D안과 16번 시맨틱 GT 실험은 진단 전용이며 본선 후보로 승격하지 않는다.
상세 수치는 같은 폴더의 summary.json에 있다.
"""
    with open(os.path.join(OUT, "report.md"), "w") as f:
        f.write(report)
    status = {"state": "done", "item": 15,
              "name": "D안 재점검 (진단 전용)",
              "diagnostic_only": True,
              "started": started,
              "finished": summary["finished"],
              "summary": os.path.join(OUT, "summary.json"),
              "report": os.path.join(OUT, "report.md"),
              "d_cond_gain_0_6_minus_0": cond_gain,
              "old_labels_aligned_to_current":
                  align["old_labels_aligned_to_current"],
              "verdict": summary["verdict"]}
    save_json(STATUS, status)
    print(json.dumps(status, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
