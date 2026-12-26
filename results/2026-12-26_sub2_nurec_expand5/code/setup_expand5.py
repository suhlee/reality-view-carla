#!/usr/bin/env python3
"""Generate collect_expand5.py (train21-100) from collect_pilot.py + configs/manifests dirs."""
import os, re, shutil

HOME = os.path.expanduser("~")
SRC = os.path.join(HOME, "carla-work/nurec-pilot/collect_pilot.py")
DST_DIR = os.path.join(HOME, "carla-work/nurec-expand5")
os.makedirs(DST_DIR, exist_ok=True)

WEATHERS = ["ClearNoon","CloudyNoon","WetNoon","ClearSunset","CloudySunset",
            "SoftRainNoon","WetCloudyNoon","MidRainyNoon","WetSunset",
            "SoftRainSunset","ClearNight","CloudyNoon","ClearNoon"]
SPEEDS = [0,-10,10,-20,20,-30,0,-10]
# map blocks (load efficiency); counts mirror pilot proportions roughly
BLOCKS = [("Town10HD_Opt",32),("Town12",28),("Town15",20)]
VAL_FRACS_T10 = [0.04,0.36,0.68,0.92]

clips=[]; n=21; gi=0
for map_name,count in BLOCKS:
    for i in range(count):
        frac = ((i+1)*0.6180339887 + gi*0.037) % 1.0
        frac = round(0.02+0.96*frac,4)
        if map_name=="Town10HD_Opt":
            # keep clear of val spawn fractions
            for vf in VAL_FRACS_T10:
                if abs(frac-vf)<0.03: frac=round((frac+0.045)%0.98+0.01,4)
        weather=WEATHERS[gi%len(WEATHERS)]
        traffic=8+(gi*5)%13          # 8..20
        seed=1000+17*gi
        speed=SPEEDS[gi%len(SPEEDS)]
        clips.append((f"train{n:02d}","train",map_name,frac,weather,traffic,seed,speed))
        n+=1; gi+=1
assert len(clips)==80 and clips[0][0]=="train21" and clips[-1][0]=="train100"

src=open(SRC).read()
block="CLIPS = [\n"+"\n".join(f"    {c!r}," for c in clips)+"\n]"
# tuples repr uses single quotes; fine for python
new=re.sub(r"CLIPS = \[.*?\n\]", block, src, count=1, flags=re.S)
assert "train100" in new and "train01" not in new.split("CLIPS = [")[1].split("]")[0]
new=new.replace("NuRec fine-tune 파일럿 데이터 수집 (2026-12-25, Lee 승인).",
 "NuRec 5대 데이터 확대 A팔 수집 train21-100 (2026-12-26, Lee 지시). collect_pilot.py 복제, CLIPS만 교체.")
open(os.path.join(DST_DIR,"collect_expand5.py"),"w").write(new)
with open(os.path.join(DST_DIR,"clips_expand5.txt"),"w") as f:
    for c in clips: f.write(repr(c)+"\n")
print("collect_expand5.py written, 80 clips")
for c in clips[:3]+clips[-2:]: print(c)
