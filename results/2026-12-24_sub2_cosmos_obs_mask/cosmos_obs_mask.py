#!/usr/bin/env python3
"""Sub2 Cosmos observed-mask preserve: observed=head render fixed,
unobserved=Cosmos only. CPU composite of existing Cosmos arms (no new
generation; VRAM free <50% rule at start). Coverage mask was not saved
in best1 rerun, so observed masks are proxies calibrated to measured
coverage 0.9047, plus oracle ceiling and random control."""
import json, os, time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HOME=os.path.expanduser("~"); OUT=f"{HOME}/carla-work/cosmos-obs-mask-out"
FRAMES=f"{HOME}/carla-work/sub2-best1-out/frames_best"
FIX=f"{HOME}/carla-work/cosmos-fix-out"
IDX=list(range(17,34)); COV=0.9047; UNOBS=1-COV
rng=np.random.default_rng(0)

def load():
    gt,head=[],[]
    for i in IDX:
        im=Image.open(f"{FRAMES}/frame_{i:04d}.png").convert("RGB")
        gt.append(im.crop((0,28,768,460))); head.append(im.crop((768,28,1536,460)))
    cosmos={}
    for arm in ["head_edge_s100","head_depth_s050","head_edge_s050"]:
        cosmos[arm]=[Image.open(f"{FIX}/{arm}/out_{j:03d}.png").convert("RGB") for j in range(len(IDX))]
    return gt,head,cosmos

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

def local_std(a,k=9):
    # box-filter std via integral image on grayscale
    g=a.mean(axis=2); pad=k//2
    gp=np.pad(g,pad,mode="edge")
    def box(x):
        ii=np.pad(x,((1,0),(1,0))).cumsum(0).cumsum(1)
        return (ii[k:,k:]-ii[:-k,k:]-ii[k:,:-k]+ii[:-k,:-k])/(k*k)
    m=box(gp); v=np.maximum(box(gp*gp)-m*m,0)
    return np.sqrt(v)

def quantile_mask(score,frac):
    # unobserved = lowest score frac of pixels
    th=np.quantile(score,frac)
    return (score<=th).astype(np.float32)

def feather(m,r):
    if r<=0: return m
    return np.asarray(Image.fromarray((m*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r)),dtype=np.float32)/255.0

def geo_score():
    y,x=np.mgrid[0:432,0:768].astype(np.float32)
    # observed prior: center + lower road area high; top/side periphery low
    cx=np.abs(x-384)/384; top=1-y/432
    return -(1.2*cx**2+1.0*np.maximum(top-0.55,0)**2*4+0.5*np.maximum(cx-0.7,0)**2*4)

def color_match(c,h,obs):
    # match cosmos channel mean/std to head on observed region (deployable)
    out=c.copy()
    m=obs>0.5
    for ch in range(3):
        cm,cs=c[...,ch][m].mean(),c[...,ch][m].std()+1e-6
        hm,hs=h[...,ch][m].mean(),h[...,ch][m].std()+1e-6
        out[...,ch]=(c[...,ch]-cm)*(hs/cs)+hm
    return np.clip(out,0,255)

def composite(head,cos,unobs,alpha=1.0,match=False):
    h=np.asarray(head,dtype=np.float32); c=np.asarray(cos,dtype=np.float32)
    if match: c=color_match(c,h,1-unobs)
    w=(unobs*alpha)[...,None]
    return Image.fromarray(np.clip(h*(1-w)+c*w,0,255).astype(np.uint8))

def main():
    os.makedirs(OUT,exist_ok=True); t0=time.time()
    gt,head,cosmos=load()
    results={}; outputs={}
    def add(name,frames,extra=None):
        rows=[metrics(gt[i],frames[i]) for i in range(len(gt))]
        results[name]={"ssim":float(np.mean([r[0] for r in rows])),"psnr":float(np.mean([r[1] for r in rows])),
                       "edge_f1":float(np.mean([r[2] for r in rows]))}
        if extra: results[name].update(extra)
        outputs[name]=frames; print(name,results[name],flush=True)
    add("head_input",head)
    for arm in cosmos: add(f"cosmos_{arm}",cosmos[arm])
    # masks per frame
    masks={"flat":[],"geo":[],"flat_geo":[],"random":[],"oracle_s100":[]}
    gs=geo_score()
    for i in range(len(gt)):
        h=np.asarray(head[i],dtype=np.float32)
        std=local_std(h)
        masks["flat"].append(quantile_mask(std,UNOBS))
        masks["geo"].append(quantile_mask(gs+0*std,UNOBS))
        # combined: rank-normalize both scores
        def rank(s): return np.argsort(np.argsort(s.ravel())).reshape(s.shape)/s.size
        masks["flat_geo"].append(quantile_mask(rank(std)+rank(gs),UNOBS))
        masks["random"].append(quantile_mask(rng.random(std.shape),UNOBS))
        g=np.asarray(gt[i],dtype=np.float32); c=np.asarray(cosmos["head_edge_s100"][i],dtype=np.float32)
        gain=np.abs(g-h).mean(axis=2)-np.abs(g-c).mean(axis=2)  # >0 cosmos better
        masks["oracle_s100"].append(quantile_mask(-gain,UNOBS))
    for arm in ["head_edge_s100","head_depth_s050"]:
        short="s100" if "s100" in arm else "depth"
        for mk in ["flat","geo","flat_geo","random"]:
            for fr in [0,3,9]:
                frames=[composite(head[i],cosmos[arm][i],feather(masks[mk][i],fr)) for i in range(len(gt))]
                add(f"{short}_{mk}_f{fr}",frames,{"unobs_frac":float(np.mean([m.mean() for m in masks[mk]]))})
            # alpha 0.5 and color match at feather 3
            add(f"{short}_{mk}_f3_a05",[composite(head[i],cosmos[arm][i],feather(masks[mk][i],3),alpha=0.5) for i in range(len(gt))])
            add(f"{short}_{mk}_f3_cm",[composite(head[i],cosmos[arm][i],feather(masks[mk][i],3),match=True) for i in range(len(gt))])
    # oracle ceiling (diagnostic only, uses GT)
    for fr in [0,3]:
        add(f"s100_oracle_f{fr}",[composite(head[i],cosmos["head_edge_s100"][i],feather(masks["oracle_s100"][i],fr)) for i in range(len(gt))])
    # unobserved fraction sweep with flat mask (is 9.5% right?)
    for frac in [0.03,0.20,0.40]:
        frames=[]
        for i in range(len(gt)):
            std=local_std(np.asarray(head[i],dtype=np.float32))
            frames.append(composite(head[i],cosmos["head_edge_s100"][i],feather(quantile_mask(std,frac),3)))
        add(f"s100_flat_frac{int(frac*100)}",frames,{"unobs_frac":frac})
    results["_meta"]={"frames":len(gt),"coverage_calib":COV,"unobs_frac":UNOBS,
                      "cpu_only":True,"seconds":round(time.time()-t0,1)}
    json.dump(results,open(f"{OUT}/summary.json","w"),indent=1)
    # save best deployable + oracle frames
    deploy=[k for k in results if not k.startswith("_") and "oracle" not in k and k!="head_input" and not k.startswith("cosmos_")]
    best=max(deploy,key=lambda k:results[k]["ssim"])
    print("BEST_DEPLOYABLE",best,results[best])
    for label,key in [("best",best),("oracle","s100_oracle_f3")]:
        os.makedirs(f"{OUT}/{label}",exist_ok=True)
        for i,f in enumerate(outputs[key]): f.save(f"{OUT}/{label}/out_{i:03d}.png")
    mid=len(gt)//2
    Image.fromarray((masks["flat"][mid]*255).astype(np.uint8)).save(f"{OUT}/mask_flat_mid.png")
    Image.fromarray((masks["flat_geo"][mid]*255).astype(np.uint8)).save(f"{OUT}/mask_flat_geo_mid.png")
    panels=[("GT",gt[mid]),("head observed",head[mid]),
            ("cosmos s1.0",cosmos["head_edge_s100"][mid]),
            (f"best {best}",outputs[best][mid]),
            ("oracle ceiling",outputs["s100_oracle_f3"][mid]),
            ("unobs mask flat",Image.fromarray((masks["flat"][mid]*255).astype(np.uint8)).convert("RGB"))]
    W,H=384,216; sheet=Image.new("RGB",(W*3,(H+24)*2),"white"); d=ImageDraw.Draw(sheet)
    for j,(lab,im) in enumerate(panels):
        x,y=(j%3)*W,(j//3)*(H+24); d.text((x+8,y+4),lab,fill="black"); sheet.paste(im.resize((W,H)),(x,y+24))
    sheet.save(f"{OUT}/contact.jpg",quality=90)
    # videos GT|best and GT|oracle via imageio if present else PIL gif fallback mp4 via ffmpeg pipe
    try:
        import imageio.v2 as imageio
        for label,key in [("gt_vs_best_obs_mask",best),("gt_vs_oracle_obs_mask","s100_oracle_f3")]:
            with imageio.get_writer(f"{OUT}/{label}.mp4",fps=8,codec="libx264") as w:
                for i in range(len(gt)):
                    c=Image.new("RGB",(768,216)); c.paste(gt[i].resize((384,216)),(0,0))
                    c.paste(outputs[key][i].resize((384,216)),(384,0)); w.append_data(np.asarray(c))
    except Exception as e:
        print("video failed",e)
    print(json.dumps(results,indent=1))

if __name__=="__main__": main()
