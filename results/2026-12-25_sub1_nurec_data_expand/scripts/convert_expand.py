#!/usr/bin/env python3
"""Convert expand clips train21-100 to 3-cam NCore (NVMe active), archive copy to HDD, manifests train100."""
import os, shutil, subprocess
BASE=os.path.expanduser("~/carla-work/nurec-stage2-3cam")
HDD="/mnt/data/suhlee/nurec-expand-3cam"
CAMS="camera_front_wide_120fov,camera_cross_left_120fov,camera_cross_right_120fov"
os.makedirs(f"{BASE}/ncore-expand",exist_ok=True)
for i in range(21,101):
    clip=f"train{i:02d}"; seq=f"carla_sub1_{clip}_3cam"
    if os.path.exists(f"{BASE}/ncore-expand/{seq}.json"):
        print(clip,"skip"); continue
    r=subprocess.run([os.path.expanduser("~/carla-work/instant-nurec/.venv/bin/python"),
        f"{BASE}/scripts/carla_to_ncore.py","--clip",f"{HDD}/data-raw/{clip}/clip00",
        "--out",f"{BASE}/ncore-expand","--sequence-id",seq,"--cameras",CAMS],
        capture_output=True,text=True)
    print(clip, r.returncode, (r.stdout.strip().splitlines() or [""])[-1][:120], r.stderr.strip()[-200:])
    assert r.returncode==0, clip
# archive copy to HDD
os.makedirs(f"{HDD}/ncore-3cam-archive",exist_ok=True)
for f in os.listdir(f"{BASE}/ncore-expand"):
    dst=f"{HDD}/ncore-3cam-archive/{f}"
    if not os.path.exists(dst):
        src=f"{BASE}/ncore-expand/{f}"
        shutil.copytree(src,dst) if os.path.isdir(src) else shutil.copy2(src,dst)
# manifests: train100 = existing 20 + expand 80, val unchanged
os.makedirs(f"{BASE}/manifests-expand",exist_ok=True)
with open(f"{BASE}/manifests-expand/train100.lst","w") as f:
    for i in range(1,21): f.write(f"{BASE}/ncore-3cam/carla_sub1_train{i:02d}_3cam.json\n")
    for i in range(21,101): f.write(f"{BASE}/ncore-expand/carla_sub1_train{i:02d}_3cam.json\n")
shutil.copy(f"{BASE}/manifests/val.lst",f"{BASE}/manifests-expand/val.lst")
print("CONVERT_EXPAND_OK")
