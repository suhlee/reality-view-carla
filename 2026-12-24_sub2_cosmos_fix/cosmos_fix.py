#!/usr/bin/env python3
"""Cosmos fix variants on sub2: head-render edge control (native viewpoint),
strength/prompt sweep, seg-like & depth-like control proxies (edge controlnet
only weights present; depth/seg controlnet weights not downloaded),
ego-separated recompositing of known ego from head render."""
import json, os, time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HOME=os.path.expanduser("~"); OUT=f"{HOME}/carla-work/cosmos-fix-out"
WEIGHTS=f"{HOME}/carla-work/cosmos-weights"; FRAMES=f"{HOME}/carla-work/sub2-best1-out/frames_best"
IDX=list(range(17,34))  # 17 consecutive displayed frames
P_REAR=("photorealistic third person view from behind and above a dark sedan "
        "driving on a city street, clear sunny day, sharp road markings, "
        "buildings and other cars, simulator render")
P_MIN="a car driving on a city street, clear sunny day"

def load_frames():
    gt,head=[],[]
    for i in IDX:
        im=Image.open(f"{FRAMES}/frame_{i:04d}.png").convert("RGB")
        gt.append(im.crop((0,28,768,460))); head.append(im.crop((768,28,1536,460)))
    return gt,head

def canny_like(im):
    a=np.asarray(im,dtype=np.float32).mean(axis=2)
    gx=np.abs(np.diff(a,axis=1,prepend=a[:,:1])); gy=np.abs(np.diff(a,axis=0,prepend=a[:1,:]))
    e=np.clip((gx+gy)*2.0,0,255).astype(np.uint8)
    return Image.fromarray(np.stack([e]*3,axis=2))

def seg_like(im):
    a=np.asarray(im.resize((192,108))).astype(np.float32)
    q=(np.round(a/64)*64).clip(0,255).astype(np.uint8)
    return Image.fromarray(q).resize((768,432),Image.NEAREST)

def depth_like(im):
    a=np.asarray(im,dtype=np.float32).mean(axis=2)
    rows=np.linspace(0,1,432)[:,None]
    d=np.clip(255*(0.65*rows+0.35*(1-a/255)),0,255).astype(np.uint8)
    return Image.fromarray(np.stack([d]*3,axis=2)).filter(ImageFilter.GaussianBlur(6))

def metrics(gt,out):
    g=np.asarray(gt,dtype=np.float64); o=np.asarray(out,dtype=np.float64)
    mse=np.mean((g-o)**2); psnr=10*np.log10(255**2/mse) if mse>0 else 99
    ss=[]
    for c in range(3):
        x,y=g[...,c],o[...,c]; mx,my=x.mean(),y.mean()
        ss.append(((2*mx*my+6.5025)*(2*((x-mx)*(y-my)).mean()+58.5225))/((mx**2+my**2+6.5025)*(x.var()+y.var()+58.5225)))
    def edges(a):
        gr=a.mean(axis=2); return (np.abs(np.diff(gr,axis=1,prepend=gr[:,:1]))+np.abs(np.diff(gr,axis=0,prepend=gr[:1,:])))>30
    eg,eo=edges(g),edges(o); tp=(eg&eo).sum()
    prec=tp/max(eo.sum(),1); rec=tp/max(eg.sum(),1); f1=2*prec*rec/max(prec+rec,1e-9)
    return float(np.mean(ss)),float(psnr),float(f1)

def ego_mask(head):
    stack=np.stack([np.asarray(h,dtype=np.float32) for h in head])
    var=stack.var(axis=0).mean(axis=2)
    m=np.zeros((432,768),dtype=np.float32)
    # ego trapezoid: center lower region, static across frames
    for y in range(432):
        if y<250: continue
        half=60+(y-250)*0.85
        x0,x1=int(384-half),int(384+half)
        m[y,x0:x1]=1.0
    m=m*(var<80)
    img=Image.fromarray((m*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))
    return np.asarray(img,dtype=np.float32)/255.0

def main():
    os.environ["HF_HUB_OFFLINE"]="1"; os.environ["TRANSFORMERS_OFFLINE"]="1"
    os.makedirs(OUT,exist_ok=True)
    import torch
    from diffusers import AutoModel, Cosmos2_5_TransferPipeline
    from diffusers.utils import export_to_video
    gt,head=load_frames()
    controls={"edge":[canny_like(h) for h in head],
              "seg":[seg_like(h) for h in head],
              "depth":[depth_like(h) for h in head]}
    for k,v in controls.items(): v[len(v)//2].save(f"{OUT}/control_{k}.jpg")
    head[len(head)//2].save(f"{OUT}/head_mid.jpg"); gt[len(gt)//2].save(f"{OUT}/gt_mid.jpg")
    arms=[
      ("head_edge_s100","edge",1.0,P_REAR),
      ("head_edge_s050","edge",0.5,P_REAR),
      ("head_edge_s025","edge",0.25,P_REAR),
      ("head_seg_s050","seg",0.5,P_REAR),
      ("head_depth_s050","depth",0.5,P_REAR),
      ("head_edge_s050_pmin","edge",0.5,P_MIN),
    ]
    t0=time.time(); torch.cuda.reset_peak_memory_stats()
    controlnet=AutoModel.from_pretrained(f"{WEIGHTS}/edge",torch_dtype=torch.bfloat16)
    import cosmos_guardrail.cosmos_guardrail as cg
    guard_dir=os.path.expanduser("~/.cache/huggingface/hub/models--nvidia--Cosmos-1.0-Guardrail/snapshots/localrev")
    cg.snapshot_download=lambda *a,**k: guard_dir
    _orig=cg.Qwen3Guard
    qwen_dir=os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3Guard-Gen-0.6B/snapshots/localrev")
    cg.Qwen3Guard=lambda: _orig(model_id=qwen_dir)
    pipe=Cosmos2_5_TransferPipeline.from_pretrained(f"{WEIGHTS}/general",controlnet=controlnet,
        safety_checker=cg.CosmosSafetyChecker(),torch_dtype=torch.bfloat16).to("cuda")
    print("loaded",round(time.time()-t0,1),flush=True)
    results={}; outputs={}
    # baseline head itself
    rows=[metrics(gt[i],head[i]) for i in range(len(gt))]
    results["head_input"]={"ssim":float(np.mean([r[0] for r in rows])),"psnr":float(np.mean([r[1] for r in rows])),"edge_f1":float(np.mean([r[2] for r in rows]))}
    for name,ck,scale,prompt in arms:
        ta=time.time()
        res=pipe(prompt=prompt,controls=controls[ck],controls_conditioning_scale=scale,
                 height=432,width=768,num_frames=len(gt),num_inference_steps=20,
                 generator=torch.Generator("cuda").manual_seed(0))
        frames=[f.resize((768,432)) if f.size!=(768,432) else f for f in res.frames[0]]
        outputs[name]=frames
        rows=[metrics(gt[i],frames[i]) for i in range(len(gt))]
        results[name]={"ssim":float(np.mean([r[0] for r in rows])),"psnr":float(np.mean([r[1] for r in rows])),
                       "edge_f1":float(np.mean([r[2] for r in rows])),"seconds":round(time.time()-ta,1)}
        os.makedirs(f"{OUT}/{name}",exist_ok=True)
        for i,f in enumerate(frames): f.save(f"{OUT}/{name}/out_{i:03d}.png")
        print(name,results[name],flush=True)
        json.dump(results,open(f"{OUT}/summary.json","w"),indent=1)
    # ego-separated recomposite + blend on s050
    mask=ego_mask(head)
    Image.fromarray((mask*255).astype(np.uint8)).save(f"{OUT}/ego_mask.jpg")
    for label,fn in [("ego_recomposite",lambda c,h: c*(1-mask[...,None])+h*mask[...,None]),
                     ("blend50_head",lambda c,h: 0.5*c+0.5*h)]:
        frames=[]
        for i in range(len(gt)):
            c=np.asarray(outputs["head_edge_s050"][i],dtype=np.float32)
            h=np.asarray(head[i],dtype=np.float32)
            frames.append(Image.fromarray(np.clip(fn(c,h),0,255).astype(np.uint8)))
        outputs[label]=frames
        rows=[metrics(gt[i],frames[i]) for i in range(len(gt))]
        results[label]={"ssim":float(np.mean([r[0] for r in rows])),"psnr":float(np.mean([r[1] for r in rows])),"edge_f1":float(np.mean([r[2] for r in rows]))}
        print(label,results[label],flush=True)
    results["_meta"]={"frames":len(gt),"steps":20,"peak_vram_gib":torch.cuda.max_memory_allocated()/2**30,
                      "total_seconds":round(time.time()-t0,1),"ego_mask_frac":float((mask>0.5).mean())}
    json.dump(results,open(f"{OUT}/summary.json","w"),indent=1)
    # contact sheet GT | head | s100 | s050 | ego_recomposite (mid frame)
    mid=len(gt)//2; panels=[("GT",gt[mid]),("head input",head[mid]),
        ("cosmos s1.0",outputs["head_edge_s100"][mid]),("cosmos s0.5",outputs["head_edge_s050"][mid]),
        ("ego recomposite",outputs["ego_recomposite"][mid])]
    W,H=384,216; sheet=Image.new("RGB",(W*len(panels),H+24),"white"); d=ImageDraw.Draw(sheet)
    for j,(lab,im) in enumerate(panels):
        d.text((j*W+8,4),lab,fill="black"); sheet.paste(im.resize((W,H)),(j*W,24))
    sheet.save(f"{OUT}/contact.jpg",quality=90)
    # videos GT|best-cosmos and GT|ego
    for label,key in [("gt_vs_cosmos_s050","head_edge_s050"),("gt_vs_ego_recomposite","ego_recomposite")]:
        combo=[]
        for i in range(len(gt)):
            c=Image.new("RGB",(768,216)); c.paste(gt[i].resize((384,216)),(0,0))
            c.paste(outputs[key][i].resize((384,216)),(384,0)); combo.append(c)
        export_to_video(combo,f"{OUT}/{label}.mp4",fps=8)
    print(json.dumps(results,indent=1))

if __name__=="__main__": main()
