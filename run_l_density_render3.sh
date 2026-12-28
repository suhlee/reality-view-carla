#!/bin/bash
# 서브2 L안 밀도·렌더: 평가 4샤드 병렬 후 병합·속도·미디어
set -u
cd /mnt/hdd/suhlee/l-plan-20261228 || exit 1
export G_ROOT=/mnt/hdd/suhlee/l-plan-20261228
export PYTHONPATH=/mnt/hdd/suhlee/l-plan-20261228/code
PY=~/carla-work/venv-sdxl/bin/python
echo "START $(date -Is)"
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
for i in 0 1 2 3; do
  EVAL_SHARD=$i/4 $PY -u code/geo_depth_l_density_render_v3.py --phase eval \
    > logs/eval_dr_shard$i.log 2>&1 &
  echo "shard $i pid $!"
done
wait
echo "shards done $(date -Is)"
tail -n 2 logs/eval_dr_shard*.log
$PY - <<'EOF'
import json, os
rows = []
for i in range(4):
    p = f"out_l_density_render/rows_eval_shard{i}.json"
    part = json.load(open(p))
    print(p, len(part))
    rows += part
ids = [r["id"] for r in rows]
assert len(ids) == len(set(ids)) == 94, (len(ids), len(set(ids)))
json.dump(rows, open("out_l_density_render/rows_eval.json", "w"),
          ensure_ascii=False)
meta = json.load(open("out_l_density_render/eval_meta_shard0.json"))
meta["frames"] = 94
meta["eval_sec"] = max(
    json.load(open(f"out_l_density_render/eval_meta_shard{i}.json"))["eval_sec"]
    for i in range(4))
meta["eval_peak_vram_gb"] = max(
    json.load(open(f"out_l_density_render/eval_meta_shard{i}.json"))["eval_peak_vram_gb"]
    for i in range(4))
json.dump(meta, open("out_l_density_render/eval_meta.json", "w"),
          ensure_ascii=False, indent=1)
print("MERGED", len(rows), meta["eval_sec"], meta["eval_peak_vram_gb"])
EOF
echo "merge exit=$?"
echo "=== TIMING $(date -Is) ==="
$PY -u code/geo_depth_l_density_render_v3.py --phase timing
echo "timing exit=$?"
echo "=== MEDIA $(date -Is) ==="
$PY -u code/geo_depth_l_density_render_v3.py --phase media
echo "media exit=$?"
ls -la out_l_density_render/*.jpg out_l_density_render/*.mp4 \
  out_l_density_render/rows_eval.json out_l_density_render/timing.json
echo "END $(date -Is)"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
du -sh /mnt/hdd/suhlee/l-plan-20261228
