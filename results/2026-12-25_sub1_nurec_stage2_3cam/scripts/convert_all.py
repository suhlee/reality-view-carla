#!/usr/bin/env python3
"""Convert collected clips to 3-cam NCore + depth aux; write manifests."""
import os, subprocess, sys
BASE=os.path.expanduser("~/carla-work/nurec-stage2-3cam")
CAMS="camera_front_wide_120fov,camera_cross_left_120fov,camera_cross_right_120fov"
train=[f"train{i:02d}" for i in range(1,21)]; val=[f"val{i:02d}" for i in range(1,5)]
os.makedirs(f"{BASE}/ncore-3cam",exist_ok=True); os.makedirs(f"{BASE}/manifests",exist_ok=True)
for clip in train+val:
    seq=f"carla_sub1_{clip}_3cam"
    out=f"{BASE}/ncore-3cam/{seq}.json"
    if os.path.exists(out):
        print(clip,"exists skip"); continue
    r=subprocess.run([os.path.expanduser("~/carla-work/instant-nurec/.venv/bin/python"),
        f"{BASE}/scripts/carla_to_ncore.py","--clip",f"{BASE}/data-raw/{clip}/clip00",
        "--out",f"{BASE}/ncore-3cam","--sequence-id",seq,"--cameras",CAMS],
        capture_output=True,text=True)
    print(clip, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "", r.stderr.strip()[-300:])
    assert r.returncode==0, clip
for name,clips in [("train",train),("val",val)]:
    with open(f"{BASE}/manifests/{name}.lst","w") as f:
        for c in clips: f.write(f"{BASE}/ncore-3cam/carla_sub1_{c}_3cam.json\n")
print("CONVERT_ALL_OK")
