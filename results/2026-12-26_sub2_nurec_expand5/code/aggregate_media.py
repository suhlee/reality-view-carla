#!/usr/bin/env python3
"""Aggregate expand5 eval metrics + comparison media. Run on sub2."""
import json, os, subprocess
from PIL import Image, ImageDraw

BASE="/mnt/hdd/suhlee/nurec-expand5"
EVAL=os.path.join(BASE,"eval")
RENDER=os.path.join(EVAL,"render")
ARMS=["expand_stage1_800","expand_stage2_100","expand_stage2_200","expand_stage2_300","expand_stage2_400"]
VALS=["val01","val02","val03","val04"]
BASELINE={"zeroshot":{"ssim":0.4261,"edge":0.2255,"coverage":0.9542,"ego_box_diag":0.4861,"gaussians":7676164},
 "baseline_stage1_ft800":{"ssim":0.3778,"edge":0.3017,"coverage":0.3172,"ego_box_diag":0.4351,"gaussians":7620688},
 "baseline_stage2_200":{"ssim":0.4560,"edge":0.1764,"coverage":0.6623,"ego_box_diag":0.5078,"gaussians":7599603},
 "baseline_stage2_400":{"ssim":0.4625,"edge":0.1897,"coverage":0.6500,"ego_box_diag":0.5133,"gaussians":7538738}}
out={"condition":"depth-sensor, sub2, 5cam 504x280, merge cap 8000000, val01-04 x18f, GT rear 8m above 5m, ego not composited (no Model3 asset on sub2, same as baseline)",
 "gate":{"delta_ssim_vs_baseline_stage2_400":0.01,"edge_retention_vs_zeroshot":0.8,"coverage":0.85},
 "baseline":BASELINE,"arms":{}}
for arm in ARMS:
    per_clip={}; agg={"ssim":[],"edge":[],"coverage":[],"ego_box_diag":[],"gaussians":[]}
    for v in VALS:
        p=os.path.join(RENDER,v,f"{arm}_{v}_metrics.json")
        d=json.load(open(p)); m=d["mean"]
        per_clip[v]={"ssim":m["ssim"],"edge":m["edge"],"coverage":m["coverage"],
                     "ego_box_diag":m["ssim_ego_box_filled_gt"],"gaussians":d["n_gaussians"]}
        for k in agg: agg[k].append(per_clip[v][k])
    mean={k:sum(x)/len(x) for k,x in agg.items()}
    mean["gaussians"]=int(mean["gaussians"])
    out["arms"][arm]={"mean":mean,"per_clip":per_clip}
peak=max([a for a in ARMS if "stage2" in a], key=lambda a: out["arms"][a]["mean"]["ssim"])
out["peak_stage2_arm"]=peak
b=BASELINE["baseline_stage2_400"]; z=BASELINE["zeroshot"]; pk=out["arms"][peak]["mean"]
out["gate_check_peak"]={"delta_ssim_vs_baseline":pk["ssim"]-b["ssim"],
 "edge_retention_vs_zeroshot":pk["edge"]/z["edge"],"coverage":pk["coverage"],
 "pass_delta":pk["ssim"]-b["ssim"]>=0.01,"pass_edge":pk["edge"]/z["edge"]>=0.8,
 "pass_coverage":pk["coverage"]>=0.85}
os.makedirs(os.path.join(BASE,"media"),exist_ok=True)
json.dump(out,open(os.path.join(BASE,"metrics_expand5.json"),"w"),indent=1)
print(json.dumps(out,indent=1))

def labeled(img,text):
    img=img.copy(); d=ImageDraw.Draw(img)
    d.rectangle([0,0,430,44],fill=(0,0,0)); d.text((12,10),text,fill=(255,255,0)); return img
GT="/mnt/hdd/suhlee/nurec-pilot-data/val01/clip00"
BASE_RENDER="/mnt/hdd/suhlee/nurec-20261225/finetune-pilot/eval/render8m_val01/stage2_step400_val01_frame14.png"
panels=[]
for path,label in [(f"{GT}/frame14/gt.png","GT (val01 f14)"),
 (BASE_RENDER,"baseline stage2 400 (20 clips)"),
 (os.path.join(RENDER,"val01",f"{peak}_val01_frame14.png"),f"expand5 {peak} (100 clips)")]:
    panels.append(labeled(Image.open(path).convert("RGB").resize((853,480)),label))
comp=Image.new("RGB",(853*3,480))
for i,p in enumerate(panels): comp.paste(p,(853*i,0))
comp.save(os.path.join(BASE,"media","compare_val01_frame14_expand5.jpg"),quality=88)
vdir=os.path.join(BASE,"media","vframes"); os.makedirs(vdir,exist_ok=True)
for i in range(18):
    gt=labeled(Image.open(f"{GT}/frame{i:02d}/gt.png").convert("RGB").resize((640,360)),"GT val01")
    ft=labeled(Image.open(os.path.join(RENDER,"val01",f"{peak}_val01_frame{i:02d}.png")).convert("RGB").resize((640,360)),f"expand5 {peak}")
    fr=Image.new("RGB",(1280,360)); fr.paste(gt,(0,0)); fr.paste(ft,(640,0))
    fr.save(os.path.join(vdir,f"f{i:02d}.png"))
subprocess.run(["ffmpeg","-y","-framerate","2","-i",os.path.join(vdir,"f%02d.png"),
 "-c:v","libx264","-pix_fmt","yuv420p","-r","30",
 os.path.join(BASE,"media","gt_vs_expand5_peak_val01.mp4")],check=True,capture_output=True)
print("AGGREGATE_MEDIA_OK peak=",peak,os.listdir(os.path.join(BASE,"media")))
