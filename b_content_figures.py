#!/usr/bin/env python3
"""B안 내용 정합(2026-12-17) 지표 집계 + contact sheet.

서버 eval 출력 디렉터리들(각 metrics.json + *_bev/_gt/_after.png)을
읽어 그룹(Town15/비/train) 평균 표와 열 BEV|GT|canny LoRA|color-cond
LoRA contact sheet를 만든다. 서버에서 실행하는 용도(PIL만 필요).
"""
import argparse
import json
import os

from PIL import Image, ImageDraw

GROUPS = ("town15", "rain", "train")
METRICS = ("ssim_gt", "psnr_gt", "edge_f1_gt", "hist_corr_gt", "ssim_bev")


def group_of(pair):
    if pair["split"] == "train":
        return "train"
    if pair["map"] == "Town15":
        return "town15"
    return "rain"


def group_means(pairs, tag="after"):
    out = {}
    for g in GROUPS + ("all",):
        rows = [p for p in pairs if g == "all" or group_of(p) == g]
        rows = [p for p in rows if tag in p]
        out[g] = {"n": len(rows)}
        for m in METRICS:
            out[g][m] = round(sum(p[tag][m] for p in rows) / len(rows), 4) \
                if rows else None
    return out


def contact_sheet(col_dirs, col_labels, pair_ids, out_path,
                  cell=(384, 216)):
    """col_dirs: 열별 eval 디렉터리. 첫 열 bev, 둘째 gt, 나머지 after."""
    kinds = ["bev", "gt"] + ["after"] * (len(col_dirs) - 2)
    label_h = 22
    sheet = Image.new("RGB", (cell[0] * len(col_dirs),
                              (cell[1] + label_h) * len(pair_ids) + label_h),
                      (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for c, label in enumerate(col_labels):
        draw.text((c * cell[0] + 6, 4), label, fill=(0, 0, 0))
    for r, pid in enumerate(pair_ids):
        y = label_h + r * (cell[1] + label_h)
        draw.text((6, y + 3), pid, fill=(0, 0, 0))
        for c, (d, kind) in enumerate(zip(col_dirs, kinds)):
            img = Image.open(os.path.join(d, f"{pid}_{kind}.png")) \
                .convert("RGB").resize(cell)
            sheet.paste(img, (c * cell[0], y + label_h))
    sheet.save(out_path, quality=88)
    return out_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dirs", required=True,
                   help="쉼표 구분: canny-cond0.6,canny-cond1.4,color 등")
    p.add_argument("--labels", required=True, help="쉼표 구분 열 라벨(bev/gt 포함)")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    dirs = [os.path.expanduser(d) for d in args.eval_dirs.split(",")]
    labels = args.labels.split(",")
    args.out_dir = os.path.expanduser(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    summary = {}
    pair_ids = None
    for d in dirs:
        with open(os.path.join(d, "metrics.json")) as f:
            data = json.load(f)
        summary[os.path.basename(d.rstrip("/"))] = {
            "cond_scale": data.get("cond_scale"),
            "group_means_after": group_means(data["pairs"]),
            "pairs": data["pairs"],
            "elapsed_s": data.get("elapsed_s"),
            "peak_vram_mib": data.get("peak_vram_mib")}
        if pair_ids is None:
            pair_ids = [p_["id"] for p_ in data["pairs"]]
    with open(os.path.join(args.out_dir, "metrics_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    # contact sheet 열: BEV | GT | 각 eval의 after (첫 디렉터리에서 bev/gt)
    col_dirs = [dirs[0], dirs[0]] + dirs
    contact_sheet(col_dirs, labels, pair_ids,
                  os.path.join(args.out_dir, "contact_sheet.jpg"))
    for name, s in summary.items():
        print(name, "cond", s["cond_scale"],
              {g: s["group_means_after"][g]["ssim_gt"] for g in GROUPS + ("all",)})


if __name__ == "__main__":
    main()
