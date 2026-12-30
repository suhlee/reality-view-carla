#!/usr/bin/env python3
"""Q4 condition strengthening (O2 FLUX queue). Audit 2026-12-30: FLUX
ControlNet adapters (InstantX/Shakker Union, BFL Depth/Canny LoRA) are
FLUX.1-dev based, non-commercial research-isolated, schnell compatibility
unverified -> not mainline. Training-free arm instead: overlay geometry
condition (hole-boundary/depth-edge lines, lod shading) onto inpaint input
image so generation sees structure; composite back on clean input.
Arms edge/lod/both x strength0.3, composites blend25/feather48_a30/core_a25.
Gate +0.01 vs input 0.6746, edge>=80%, disp50 no drop for best.
"""
import json,os,sys,time,subprocess
import numpy as np
from PIL import Image,ImageDraw
ROOT="/mnt/hdd/suhlee/o2-flux-queue-20261230"; CACHE="/mnt/hdd/suhlee/o-sdxl-repair-20261228/cache"
OUT=os.path.join(ROOT,"q4_condition"); os.makedirs(os.path.join(OUT,"frames"),exist_ok=True)
os.environ.setdefault("SSL_CERT_FILE","/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem")
os.environ.setdefault("REQUESTS_CA_BUNDLE","/mnt/hdd/suhlee/c-flux-sd3-20261229/ca-bundle-lge.pem")
os.environ.setdefault("HF_HOME","/mnt/hdd/suhlee/c-flux-sd3-20261229/hf-cache")
for p in ["/mnt/hdd/suhlee/o-mesh-boundary-20261228/code",os.path.expanduser("~/carla-work"),os.path.join(ROOT,"code")]:
    sys.path.insert(0,p)
import cv2
from q1_freq_blend import SCENES
os.environ["CUDA_VISIBLE_DEVICES"]="0"
def label(im,t):
    im=im.copy(); d=ImageDraw.Draw(im); d.rectangle([0,0,8+7*len(t),18],fill=(0,0,0)); d.text((4,3),t,fill=(255,255,0)); return im
def prompt_for(name):
    w="rainy day, wet road" if "rain" in name else "cloudy day" if "cloudy" in name else "sunset" if "sunset" in name else "clear sunny day"
    return f"third person view of a car driving on a city street, seen from behind and above, photorealistic, {w}"
def cond_image(base_pre,hole,lod,arm):
    img=base_pre.copy()
    if arm in ("lod","both"):
        n=np.clip(lod/(np.percentile(lod[lod>0],95) if (lod>0).any() else 1),0,1)
        shade=(0.75+0.25*n)[...,None]
        img=np.clip(img.astype(np.float32)*shade,0,255).astype(np.uint8)
    if arm in ("edge","both"):
        gray=cv2.cvtColor(base_pre,cv2.COLOR_RGB2GRAY)
        canny=cv2.Canny(gray,60,160)
        hb=cv2.morphologyEx(hole.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0
        img[canny>0]=[255,255,0]; img[hb]=[255,0,255]
    return img
def main():
    import torch
    from diffusers import FluxInpaintPipeline
    from geo_depth_o_boundary_color import EVAL15,DISP,apply_ego,metrics
    os.environ["CUDA_VISIBLE_DEVICES"]="0"; t0=time.time()
    pipe=FluxInpaintPipeline.from_pretrained("unsloth/FLUX.1-schnell",torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    summary={"arms":{}}
    def run(jobs,arm,save=False):
        rows={}
        for run_name,idx in jobs:
            pid=f"{run_name}_frame_{idx:06d}"; d=np.load(os.path.join(CACHE,pid+".npz"))
            hole,gt,base_pre,lod=d["hole"].astype(bool),d["gt"],d["base_pre"],d["lod"].astype(np.float32)
            mask=cv2.dilate(hole.astype(np.uint8),np.ones((9,9),np.uint8))>0
            ts=time.time()
            gen=pipe(prompt=prompt_for(pid),image=Image.fromarray(cond_image(base_pre,hole,lod,arm)),
                     mask_image=Image.fromarray((mask*255).astype(np.uint8)),num_inference_steps=4,
                     guidance_scale=0.0,max_sequence_length=256,strength=0.3,
                     generator=torch.Generator("cuda").manual_seed(0)).images[0]
            cand=np.asarray(gen.resize((768,432)))
            Image.fromarray(cand).save(os.path.join(OUT,"frames",f"{pid}_{arm}_cand.png"))
            pre=base_pre.copy(); pre[mask]=cand[mask]
            inp,raw=apply_ego(base_pre),apply_ego(pre); mb=metrics(inp,gt,hole)
            dm=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)
            comps={"blend25":mask.astype(np.float32)*0.25,
                   "feather48_a30":np.clip(dm/48,0,1)*0.30,
                   "core_a25":hole.astype(np.float32)*0.25}
            for cname,a in comps.items():
                img=np.clip(np.round(inp.astype(np.float32)+a[...,None]*(raw.astype(np.float32)-inp.astype(np.float32))),0,255).astype(np.uint8)
                m=metrics(img,gt,hole)
                rows.setdefault(cname,[]).append({"id":pid,"ssim":m.get("ssim_gt"),"psnr":m.get("psnr_gt"),"edge":m.get("edge_f1_gt"),"input_ssim":mb.get("ssim_gt"),"gen_s":round(time.time()-ts,2)})
                if save: Image.fromarray(img).save(os.path.join(OUT,"frames",f"{pid}_{arm}_{cname}.png"))
            print(arm,pid,flush=True)
        return {c:{"n":len(r),**{k:round(float(np.mean([x[k] for x in r])),4) for k in ("ssim","psnr","edge","input_ssim","gen_s")}} for c,r in rows.items()}
    for arm in ("edge","lod","both"):
        summary["arms"][arm]=run(EVAL15,arm); print("ARM",arm,summary["arms"][arm],flush=True)
        json.dump(summary,open(os.path.join(OUT,"summary_q4.json"),"w"),ensure_ascii=False,indent=1)
    best=max(((a,c,v["ssim"]) for a,agg in summary["arms"].items() for c,v in agg.items()),key=lambda t:t[2])
    summary["best_eval15"]={"arm":best[0],"composite":best[1],"ssim":best[2]}
    agg=run(DISP,best[0],save=True); summary["disp50"]={"arm":best[0],"composites":agg}
    rows_img=[]
    for pid in SCENES:
        d=np.load(os.path.join(CACHE,pid+".npz")); hole,gt,base_pre=d["hole"].astype(bool),d["gt"],d["base_pre"]
        mask=cv2.dilate(hole.astype(np.uint8),np.ones((9,9),np.uint8))>0
        cand=np.asarray(Image.open(os.path.join(OUT,"frames",f"{pid}_{best[0]}_cand.png")).convert("RGB"))
        pre=base_pre.copy(); pre[mask]=cand[mask]; inp,raw=apply_ego(base_pre),apply_ego(pre)
        dm=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)
        a={"blend25":mask.astype(np.float32)*0.25,"feather48_a30":np.clip(dm/48,0,1)*0.30,"core_a25":hole.astype(np.float32)*0.25}[best[1]]
        img=np.clip(np.round(inp.astype(np.float32)+a[...,None]*(raw.astype(np.float32)-inp.astype(np.float32))),0,255).astype(np.uint8)
        panels=[label(Image.fromarray(gt),"GT"),label(Image.fromarray(inp),"input O"),label(Image.fromarray(img),f"Q4 {best[0]} {best[1]}")]
        row=Image.new("RGB",(sum(p.width for p in panels),panels[0].height)); x=0
        for p in panels: row.paste(p,(x,0)); x+=p.width
        rows_img.append(row)
    contact=Image.new("RGB",(rows_img[0].width,sum(r.height for r in rows_img))); y=0
    for r in rows_img: contact.paste(r,(0,y)); y+=r.height
    contact.resize((contact.width//2,contact.height//2)).save(os.path.join(OUT,"media_q4_best_contact.jpg"),quality=88)
    for run_name,idx in DISP:
        pid=f"{run_name}_frame_{idx:06d}"; gt=np.load(os.path.join(CACHE,pid+".npz"))["gt"]
        img=np.asarray(Image.open(os.path.join(OUT,"frames",f"{pid}_{best[0]}_{best[1]}.png")).convert("RGB"))
        pair=Image.new("RGB",(gt.shape[1]*2,gt.shape[0]))
        pair.paste(label(Image.fromarray(gt),"GT"),(0,0)); pair.paste(label(Image.fromarray(img),f"Q4 {best[0]}"),(gt.shape[1],0))
        pair.resize((1024,288)).save(os.path.join(OUT,"frames",f"pair_q4_{idx:06d}.png"))
    subprocess.run(["ffmpeg","-y","-framerate","10","-pattern_type","glob","-i",os.path.join(OUT,"frames","pair_q4_*.png"),"-c:v","libx264","-pix_fmt","yuv420p","-r","10","-movflags","+faststart",os.path.join(OUT,"media_q4_best_video.mp4")],check=False,capture_output=True)
    summary["elapsed_s"]=round(time.time()-t0,1)
    json.dump(summary,open(os.path.join(OUT,"summary_q4.json"),"w"),ensure_ascii=False,indent=1)
    print("Q4_DONE",summary["best_eval15"],agg[best[1]])
if __name__=="__main__": main()
