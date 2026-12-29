#!/usr/bin/env python3
"""헤드 특징+데이터 확장 최종 요약·사진·영상 (2026-12-29 Lee 승인).

팔별 summary_eval_<arm>.json에서 씨앗0/1/2 평균, 같은 평가 단계 내
기준선 씨앗 평균 대비 Δ, 게이트(Δ>=+0.01·엣지80%·커버리지0.85)를
낸다. 사진 GT|기준선s1|팔s1, 영상 GT|팔s1 (1024x288, 10fps,
H.264 yuv420p faststart). 의견·Space 로그·커밋은 후속 체크리스트로
남긴다(수치는 자동, 의견은 에이전트/Lee 판단)."""
import json, os, subprocess, sys
import numpy as np
from PIL import Image
G_ROOT = os.environ.get("G_ROOT", "/mnt/data/suhlee/g-plan-20261227")
sys.path.insert(0, os.path.join(G_ROOT, "code"))
import geo_depth_g_depth1920 as D
from geo_depth_common import DISP, REP, label
D.setup_main()
OUT = os.path.join(G_ROOT, "out_g_headfeat_data")
ARMS = ("feat_age", "feat_view", "data_weather800",
        "data_weather_prop")
SEGS = ("eval15", "clear9", "rain6", "disp50", "val29")
BASELINE = {"eval15": 0.6747, "clear9": 0.7109, "rain6": 0.6205,
            "disp50": 0.6509, "val29": 0.7068}

result = {"condition": "fisheye4 RGB1920 + depth1920, depth only, "
                       "no semantic GT, Model3, rear8m up5m, "
                       "eval768x432, past4 cap300k scale0.8, sub1",
          "baseline_default": BASELINE, "arms": {}, "missing": []}
for arm in ARMS:
    path = os.path.join(OUT, f"summary_eval_{arm}.json")
    if not os.path.exists(path):
        result["missing"].append(arm)
        print("missing", arm, flush=True)
        continue
    summ = json.load(open(path))
    agg = summ["agg"]
    entry = {"feat_kind": summ["feat_kind"], "in_dim": summ["in_dim"],
             "segments": {}}
    for seg in SEGS:
        arms = agg[seg]["arms"]
        e = {}
        for tag, names in (("base", [f"base_s{s}" for s in (0, 1, 2)]),
                           ("arm", [f"{arm}_s{s}" for s in (0, 1, 2)])):
            e[tag] = {k: round(float(np.mean(
                [arms[n][k] for n in names])), 4)
                for k in ("ssim_gt", "edge_f1_gt", "coverage")
                if k in arms[names[0]]}
            e[tag]["ssim_per_seed"] = [arms[n]["ssim_gt"]
                                       for n in names]
            if seg in agg and "ms_median" in agg[seg]:
                e[tag]["ms_median"] = round(float(np.mean(
                    [agg[seg]["ms_median"][n] for n in names])), 1)
        e["delta_ssim"] = round(e["arm"]["ssim_gt"]
                                - e["base"]["ssim_gt"], 4)
        e["delta_per_seed"] = [round(a - b, 4) for a, b in zip(
            e["arm"]["ssim_per_seed"], e["base"]["ssim_per_seed"])]
        e["edge_retention"] = round(
            e["arm"]["edge_f1_gt"] / e["base"]["edge_f1_gt"], 4) \
            if e["base"].get("edge_f1_gt") else None
        entry["segments"][seg] = e
    rep = entry["segments"]["eval15"]
    entry["gate"] = {
        "delta_ssim_ge_0.01": rep["delta_ssim"] >= 0.01,
        "edge_retention_ge_0.80": (rep["edge_retention"] or 0) >= 0.80,
        "coverage_ge_0.85": rep["arm"].get("coverage", 0) >= 0.85}
    entry["gate"]["pass"] = all(entry["gate"].values())
    # 학습 정보
    entry["train"] = {}
    for s in (0, 1, 2):
        tp = os.path.join(OUT, f"train_info_{arm}_s{s}.json")
        if os.path.exists(tp):
            entry["train"][f"s{s}"] = json.load(open(tp))
    result["arms"][arm] = entry
    print(arm, "rep15 base", rep["base"]["ssim_gt"], "arm",
          rep["arm"]["ssim_gt"], "delta", rep["delta_ssim"],
          "gate", entry["gate"], flush=True)

if result["arms"]:
    result["best_arm_by_rep15_delta"] = max(
        result["arms"],
        key=lambda a: result["arms"][a]["segments"]["eval15"]
        ["delta_ssim"])
with open(os.path.join(OUT, "summary_headfeat_data_final.json"),
          "w") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
print(json.dumps({a: result["arms"][a]["segments"]["eval15"]
                  for a in result["arms"]}, ensure_ascii=False),
      flush=True)

# 사진·영상 (씨앗1)
media = {}
for arm in result["arms"]:
    img = os.path.join(OUT, f"img_eval_{arm}")
    rows = []
    for pid in REP:
        run, idx = pid.rsplit("_frame_", 1)
        gt = D.load_frame(run, int(idx))["gt"]
        cells = [label(np.asarray(Image.fromarray(gt).resize(
            (512, 288), Image.LANCZOS)), f"{pid} GT")]
        for tag, name in (("base s1", "base_s1"),
                          (f"{arm} s1", f"{arm}_s1")):
            p = os.path.join(img, f"{pid}_{name}.png")
            im = np.asarray(Image.open(p).convert("RGB").resize(
                (512, 288), Image.LANCZOS))
            cells.append(label(im, f"{pid} {tag}"))
        rows.append(np.hstack(cells))
    sheet = os.path.join(OUT, f"contact_gt_base_{arm}.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    fd = os.path.join(OUT, f"frames_{arm}_s1")
    os.makedirs(fd, exist_ok=True)
    for nn, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = np.asarray(Image.fromarray(
            D.load_frame(run, idx)["gt"]).resize(
            (512, 288), Image.LANCZOS))
        im = np.asarray(Image.open(os.path.join(
            img, f"{pid}_{arm}_s1.png")).convert("RGB").resize(
            (512, 288), Image.LANCZOS))
        Image.fromarray(np.hstack([
            label(gt, f"GT {pid}"),
            label(im, f"{arm} s1 {pid}")])).save(
            os.path.join(fd, f"{nn:03d}.png"))
    video = os.path.join(OUT, f"gt_vs_{arm}_s1.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(fd, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", video],
                   check=True, capture_output=True)
    media[arm] = {"contact": sheet, "video": video}
    print("media", arm, sheet, video, flush=True)
result["media"] = media
with open(os.path.join(OUT, "summary_headfeat_data_final.json"),
          "w") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)

# 자동 보고서 골격 + 후속 체크리스트 (의견은 수치 확인 후 작성)
lines = ["# 서브1 G안 헤드 특징+데이터 확장 자동 요약", "",
         f"기준선 기본값 대표15 {BASELINE['eval15']} "
         f"(맑음9 {BASELINE['clear9']}, 비6 {BASELINE['rain6']}, "
         f"표시50 {BASELINE['disp50']}, 검증29 {BASELINE['val29']})",
         "", "| 팔 | 대표15 | Δ | 맑음9 Δ | 비6 Δ | 표시50 Δ | "
         "검증29 Δ | 엣지유지 | 커버리지 | 게이트 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for arm, e in result["arms"].items():
    s = e["segments"]
    lines.append(
        f"| {arm} | {s['eval15']['arm']['ssim_gt']} | "
        f"{s['eval15']['delta_ssim']:+.4f} | "
        f"{s['clear9']['delta_ssim']:+.4f} | "
        f"{s['rain6']['delta_ssim']:+.4f} | "
        f"{s['disp50']['delta_ssim']:+.4f} | "
        f"{s['val29']['delta_ssim']:+.4f} | "
        f"{s['eval15']['edge_retention']} | "
        f"{s['eval15']['arm'].get('coverage')} | "
        f"{'통과' if e['gate']['pass'] else '실패'} |")
if result["missing"]:
    lines += ["", f"미완료 팔: {result['missing']}"]
lines += ["", "## 후속 (에이전트/Lee)",
          "- [ ] 사진(contact_gt_base_<arm>.jpg)·영상(gt_vs_<arm>_s1.mp4) 확인",
          "- [ ] 의견 작성: 효과/실패 이유, 다음 조합(feat_age+feat_view 등), 기본값 채택 여부(Lee 결정)",
          "- [ ] Space '리얼리티뷰 깊이센서 재실험' 로그 기록 (이미지+영상 첨부)",
          "- [ ] sub1-depth-camera 브랜치 커밋 (코드+설계+요약, 해시 보고)",
          "- [ ] Lee 보고: 팔별 Δ·게이트·사진·영상·의견·다음 큐 제안", ""]
with open(os.path.join(OUT, "report_auto.md"), "w") as f:
    f.write("\n".join(lines))
print("DONE summary_media", flush=True)
