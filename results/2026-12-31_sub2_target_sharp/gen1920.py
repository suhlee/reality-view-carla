#!/usr/bin/env python3
"""Generation-resolution axis: sem correction trained/evaluated at 1920x1080
by upscaling existing 768 cache (GT source 1280x720). Diagnostic probe;
native1920 score vs upscaled GT + downscaled768 comparable score."""
import json,os,time
os.environ["CUDA_VISIBLE_DEVICES"]="0"
import numpy as np,cv2
import q14_semantic_train as Q14
import q5_learned_condition as Q5
from geo_depth_o_boundary_color import EVAL15,DISP,apply_ego,metrics
os.environ["CUDA_VISIBLE_DEVICES"]="0"
ROOT="/mnt/hdd/suhlee/o2-flux-queue-20261230"; OUT=os.path.join(ROOT,"q14_semantic")
W,H=1920,1080
def up(a,interp=cv2.INTER_LINEAR):
    if a.ndim==3 and a.shape[0]<=16: return np.stack([cv2.resize(c,(W,H),interpolation=interp) for c in a])
    return cv2.resize(a,(W,H),interpolation=interp)
def load():
    files=sorted(f for f in os.listdir(Q14.TRAIN_CACHE) if f.endswith(".npz") and f.startswith("o2best_")); data=[]
    for fn in files:
        d=np.load(os.path.join(Q14.TRAIN_CACHE,fn)); x,y,mask=Q14.features_sem(d,fn[:-4]); data.append((x,y,mask))
    print("gen1920 train lazy768",len(data),data[0][0].shape,flush=True); return data
def train(torch,seed,data):
    ckpt=os.path.join(OUT,f"semgen1920_s{seed}.pt")
    if os.path.isfile(ckpt):
        m=Q5.build_model(torch,16); s=torch.load(ckpt,map_location="cuda"); m.load_state_dict(s["state"]); m.eval(); return m
    torch.manual_seed(seed); rng=np.random.default_rng(seed); m=Q5.build_model(torch,16); opt=torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=1e-4); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=Q5.STEPS); crop=512; t0=time.time()
    for step in range(1,Q5.STEPS+1):
        if step%200==1: Q5.guard()
        xs,ys,ws=[],[],[]
        for _ in range(4):
            x,y,mask=data[int(rng.integers(0,len(data)))]; c768=205; top=int(rng.integers(0,432-c768+1)); left=int(rng.integers(0,768-c768+1))
            xc=np.stack([cv2.resize(c[top:top+c768,left:left+c768],(crop,crop),interpolation=cv2.INTER_LINEAR) for c in x]); yc=np.stack([cv2.resize(c[top:top+c768,left:left+c768],(crop,crop),interpolation=cv2.INTER_LINEAR) for c in y]); mc=cv2.resize(mask[top:top+c768,left:left+c768].astype(np.float32),(crop,crop),interpolation=cv2.INTER_NEAREST)>0.5
            if rng.random()<0.5: xc,yc,mc=xc[:,:,::-1],yc[:,:,::-1],mc[:,::-1]
            xs.append(np.ascontiguousarray(xc)); ys.append(np.ascontiguousarray(yc)); ws.append(1+3*mc.astype(np.float32))
        xb=torch.as_tensor(np.stack(xs),device="cuda"); yb=torch.as_tensor(np.stack(ys),device="cuda"); wb=torch.as_tensor(np.stack(ws),device="cuda")[:,None]
        pred=m(xb); loss=(wb*(pred-yb).abs()).mean()+0.5*(wb*(pred-yb)**2).mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1); opt.step(); sch.step()
        if step%500==0: print("semgen1920",seed,step,round(float(loss.detach()),5),round(time.time()-t0,1),flush=True)
    torch.save({"state":m.state_dict(),"arm":"semgen1920","seed":seed},ckpt); m.eval(); return m
def predict(torch,m,d,pid):
    x,_,mask=Q14.features_sem(d,pid); x=up(x)
    with torch.no_grad(): r=m(torch.as_tensor(x[None],device="cuda"))[0].cpu().numpy()
    base=cv2.resize(d["base_pre"],(W,H),interpolation=cv2.INTER_LINEAR)
    pre=np.clip(base+np.moveaxis(r,0,-1)*127.5,0,255).astype(np.uint8); return pre,mask
def main():
    import torch; Q5.guard(); data=load(); models={s:train(torch,s,data) for s in (0,1)}; summary={"arms":{},"input":{},"note":"768 cache upscaled; GT source1280x720; native1920 vs upscaled GT, down768 comparable"}
    for set_name,jobs in {"eval15":EVAL15,"disp50":DISP}.items():
        rows={}; rows_in=[]
        for run,idx in jobs:
            pid=f"{run}_frame_{idx:06d}"; d=np.load(os.path.join(Q14.EVAL_CACHE,pid+".npz")); hole=d["hole"].astype(bool); gt=d["gt"]; inp=apply_ego(d["base_pre"]); rows_in.append(metrics(inp,gt,hole))
            gt1920=cv2.resize(gt,(W,H),interpolation=cv2.INTER_LINEAR); hole1920=cv2.resize(hole.astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0
            for seed,m in models.items():
                pre,mask=predict(torch,m,d,pid); raw1920=apply_ego(pre); inp1920=cv2.resize(inp,(W,H),interpolation=cv2.INTER_LINEAR)
                comp=Q14.composite(inp1920,raw1920,cv2.resize(mask.astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0,hole1920)["feather48_a30"]
                down=cv2.resize(comp,(768,432),interpolation=cv2.INTER_AREA)
                rows.setdefault(f"s{seed}_native1920",[]).append(metrics(comp,gt1920,hole1920)); rows.setdefault(f"s{seed}_down768",[]).append(metrics(down,gt,hole))
                if set_name=="disp50" and seed==0: cv2.imwrite(os.path.join(OUT,"frames",f"gen1920_{idx:03d}.png"),cv2.cvtColor(cv2.resize(comp,(1024,576)),cv2.COLOR_RGB2BGR))
            print(set_name,pid,flush=True)
        summary["input"][set_name]={k:round(float(np.mean([r[k] for r in rows_in])),4) for k in ("ssim_gt","psnr_gt","edge_f1_gt")}
        for tag,rs in rows.items(): summary["arms"].setdefault(tag,{})[set_name]={k:round(float(np.mean([r[k] for r in rs])),4) for k in ("ssim_gt","psnr_gt","edge_f1_gt")}
    summary["seed_avg_down768"]={s:round(float(np.mean([summary["arms"][f"s{seed}_down768"][s]["ssim_gt"] for seed in (0,1)])),4) for s in ("eval15","disp50")}
    summary["seed_avg_native1920"]={s:round(float(np.mean([summary["arms"][f"s{seed}_native1920"][s]["ssim_gt"] for seed in (0,1)])),4) for s in ("eval15","disp50")}
    json.dump(summary,open(os.path.join(OUT,"summary_gen1920.json"),"w"),indent=1); print("GEN1920_DONE",json.dumps(summary["seed_avg_down768"]),json.dumps(summary["seed_avg_native1920"]),flush=True)
if __name__=="__main__": main()
