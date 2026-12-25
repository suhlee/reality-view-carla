#!/usr/bin/env bash
# 서브1 NuRec 긴 클립 천장: 72프레임(0.5s 간격, 35.5s) 신규 수집 후
# 36프레임(2청크, 간격 0.5s 유지)과 72프레임(3청크, 샘플러 간격 0.667s) 팔을
# pa-front(전방1대)/pa-multiview(5대) zero-shot 추론, 기존 18프레임 구간에서 쌍 비교.
set -uo pipefail
cd ~/carla-work
L=~/carla-work/nurec-longclip
mkdir -p "$L"
echo "STAGE guard $(date +%s)"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
if [ "$util" -gt 20 ]; then echo "GPU_BUSY util=${util}% abort"; exit 4; fi

# --- 수집 스크립트: N_FRAMES만 72로 ---
sed 's/^N_FRAMES = 18.*/N_FRAMES = 72                     # 긴 클립: 72프레임 0.5s 간격/' \
  nurec-prep/collect_nurec.py > "$L/collect_long.py"
grep -n "^N_FRAMES" "$L/collect_long.py"

# --- 렌더 스크립트 파라미터화 복사본 ---
python3 - <<'PY'
import re
src = open("$HOME/carla-work/nurec-prep/render_front.py").read()
src = src.replace('CLIP = os.path.expanduser("~/carla-work/nurec-data/town10_clear/clip00")',
                  'CLIP = os.environ["EVAL_CLIP"]')
src = src.replace('OUT = os.path.expanduser("~/carla-work/nurec-ceiling-render")',
                  'OUT = os.environ["EVAL_OUT"]')
src = re.sub(r'ARMS = \{.*?\n.*?\n.*?\}', 'ARMS = {"input": FRONT_MOUNT}', src, flags=re.S)
src = src.replace('"~/carla-work/nurec-out-front/*/*/*/*.ply"', 'os.environ["EVAL_PLY_GLOB"]')
open("$HOME/carla-work/nurec-longclip/render_front_long.py", "w").write(src)

src = open("$HOME/carla-work/nurec-prep/render_gt.py").read()
src = src.replace('CLIP = os.path.expanduser("~/carla-work/nurec-data/town10_clear/clip00")',
                  'CLIP = os.environ["EVAL_CLIP"]')
src = src.replace('OUT = os.path.expanduser("~/carla-work/nurec-render")',
                  'OUT = os.environ["EVAL_OUT"]')
src = src.replace('for arm in ["nurec-out3", "nurec-out5"]:',
                  'for arm in [os.environ["EVAL_ARM"]]:')
src = src.replace('f"~/carla-work/{arm}/*/*/*/*.ply"', 'os.environ["EVAL_PLY_GLOB"]')
open("$HOME/carla-work/nurec-longclip/render_gt_long.py", "w").write(src)
print("render copies ok")
PY

# --- CARLA 수집 (기존과 동일 조건: Town10HD_Opt ClearNoon traffic12 seed42 spawn0) ---
if [ ! -f "$L/collect_done" ]; then
  cd ~/carla-1.0/Carla-1.0-Linux-Shipping
  DISPLAY=:0 nohup ./CarlaUnreal.sh -RenderOffScreen -quality-level=Low \
    -carla-rpc-port=2000 -nosound \
    '-ini:Engine:[/Script/Engine.RendererSettings]:r.Streaming.PoolSize=1000' \
    > "$L/carla-server.log" 2>&1 &
  CARLA_PID=$!
  cleanup() { kill "$CARLA_PID" 2>/dev/null || true; }
  trap cleanup EXIT
  echo "STAGE carla_wait $(date +%s)"; sleep 45
  cd ~/carla-work
  echo "STAGE collect72 $(date +%s)"
  time ~/carla-work/venv10/bin/python "$L/collect_long.py" \
    --out nurec-data/town10_long --map Town10HD_Opt --weather ClearNoon \
    --traffic 12 --clips 1 || { echo COLLECT_FAIL; exit 5; }
  echo "STAGE collect_done $(date +%s)"; cleanup; trap - EXIT; sleep 5
  pgrep -af CarlaUnreal || echo "CARLA_STOPPED"
  touch "$L/collect_done"
fi
ls ~/carla-work/nurec-data/town10_long/clip00 | wc -l
cat ~/carla-work/nurec-data/town10_long/clip00/frame71/meta.json

# --- 결정성 검증: 첫 18프레임이 기존 수집본과 같은가 ---
python3 - <<'PY'
import hashlib, json, os
old = os.path.expanduser("~/carla-work/nurec-data/town10_clear/clip00")
new = os.path.expanduser("~/carla-work/nurec-data/town10_long/clip00")
same = diff = 0
for i in range(18):
    for f in sorted(os.listdir(os.path.join(old, f"frame{i:02d}"))):
        if f == "meta.json":
            continue
        h = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
        if h(os.path.join(old, f"frame{i:02d}", f)) == h(os.path.join(new, f"frame{i:02d}", f)):
            same += 1
        else:
            diff += 1
    mo = json.load(open(os.path.join(old, f"frame{i:02d}", "meta.json")))
    mn = json.load(open(os.path.join(new, f"frame{i:02d}", "meta.json")))
    print(i, "ego_old", [round(mo["ego_location"][k], 2) for k in "xy"],
          "ego_new", [round(mn["ego_location"][k], 2) for k in "xy"],
          "vel_old", round(mo["ego_velocity_kmh"], 1),
          "vel_new", round(mn["ego_velocity_kmh"], 1))
print(f"DETERMINISM same={same} diff={diff}")
PY

# --- 부분 클립 (심링크) ---
python3 - <<'PY'
import os
base = os.path.expanduser("~/carla-work/nurec-data/town10_long/clip00")
for name, n in [("clip18", 18), ("clip36", 36)]:
    d = os.path.expanduser(f"~/carla-work/nurec-data/town10_long/{name}")
    os.makedirs(d, exist_ok=True)
    for i in range(n):
        link = os.path.join(d, f"frame{i:02d}")
        if not os.path.islink(link):
            os.symlink(os.path.join(base, f"frame{i:02d}"), link)
print("subsets ok")
PY

# --- 변환 + 추론 4팔 ---
cd ~/carla-work/instant-nurec
for n in 36 72; do
  clip=clip$n; [ "$n" = 72 ] && clip=clip00
  echo "STAGE convert_front$n $(date +%s)"
  .venv/bin/python ~/carla-work/nurec-prep/carla_to_ncore_pafront.py \
    --clip ~/carla-work/nurec-data/town10_long/$clip \
    --out ~/carla-work/nurec-data/town10_long_ncore_front$n \
    --sequence-id carla_town10_long_front$n \
    --cameras camera_front_wide_120fov --no-aux-depth || exit 6
  echo "STAGE convert_multi$n $(date +%s)"
  .venv/bin/python ~/carla-work/nurec-prep/carla_to_ncore.py \
    --clip ~/carla-work/nurec-data/town10_long/$clip \
    --out ~/carla-work/nurec-data/town10_long_ncore_multi$n \
    --sequence-id carla_town10_long_multi$n || exit 6
done

for n in 36 72; do
  echo "STAGE infer_front$n $(date +%s)"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
  INSTANT_NUREC_FULL_PT=~/carla-work/nurec-prep/instant_nurec_pa_front_1.1.0.pth \
  timeout 1800 .venv/bin/python run_inference.py --model pa-front \
    --ncore-path ~/carla-work/nurec-data/town10_long_ncore_front$n/carla_town10_long_front$n.json \
    --output-dir "$L/out-front$n" --merge || { echo INFER_FRONT${n}_FAIL; exit 7; }
  echo "STAGE infer_multi$n $(date +%s)"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
  INSTANT_NUREC_FULL_PT=~/carla-work/nurec-prep/instant_nurec_pa_multiview_1.1.0.pth \
  timeout 1800 .venv/bin/python run_inference.py --model pa-multiview \
    --ncore-path ~/carla-work/nurec-data/town10_long_ncore_multi$n/carla_town10_long_multi$n.json \
    --output-dir "$L/out-multi$n" --merge \
    --camera-id camera_front_wide_120fov \
    --camera-id camera_cross_left_120fov \
    --camera-id camera_cross_right_120fov \
    --camera-id camera_rear_left_70fov \
    --camera-id camera_rear_right_70fov || { echo INFER_MULTI${n}_FAIL; exit 7; }
done
find "$L" -name "*.ply" -exec ls -la {} \;

# --- 평가 렌더: 기존 18프레임 구간 쌍 비교 ---
for n in 36 72; do
  echo "STAGE render_front$n $(date +%s)"
  EVAL_CLIP=~/carla-work/nurec-data/town10_long/clip18 \
  EVAL_OUT="$L/render-front$n" \
  EVAL_PLY_GLOB="$L/out-front$n/*/*/*/*.ply" \
  .venv/bin/python "$L/render_front_long.py" || { echo RENDER_FRONT${n}_FAIL; exit 8; }
  echo "STAGE render_multi$n $(date +%s)"
  EVAL_CLIP=~/carla-work/nurec-data/town10_long/clip18 \
  EVAL_OUT="$L/render-multi$n" \
  EVAL_ARM="multi$n" \
  EVAL_PLY_GLOB="$L/out-multi$n/*/*/*/*.ply" \
  .venv/bin/python "$L/render_gt_long.py" || { echo RENDER_MULTI${n}_FAIL; exit 8; }
done
echo "LONGCLIP_PIPELINE_OK $(date +%s)"
