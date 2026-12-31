#!/usr/bin/env python3
"""O2/Q14/Q15 target-map sharpening: weighted/sharpened training target.
Dynamic/shadow down-weight, rain separation, confidence, lane alignment,
near weighting. Diagnostic semantic GT only, same as Q14."""
import json, os, time
import numpy as np, cv2
import q14_semantic_train as Q14
import q5_learned_condition as Q5
ROOT="/mnt/hdd/suhlee/o2-flux-queue-20261230"; OUT=os.path.join(ROOT,"q14_semantic")

def weight_and_target(d,pid,sharp=False):
    x,y,mask=Q14.features_sem(d,pid)
    tag=np.load(os.path.join(Q14.SEM_CACHE,pid+".npz"))["sem_tag"]
    hole=d["hole"].astype(bool); lod=d["lod"].astype(np.float32)
    w=(1.0+3.0*mask.astype(np.float32))
    conf=np.where(hole,0.35,np.clip(1.0-lod/3.0,0.25,1.0)).astype(np.float32)
    w*=0.55+0.45*conf
    dyn=np.isin(tag,[12,13,14,15,16,17,18,19,21])
    dyn=cv2.dilate(dyn.astype(np.uint8),np.ones((5,5),np.uint8))>0
    w[dyn]*=0.35
    gray=cv2.cvtColor(d["gt"],cv2.COLOR_RGB2GRAY).astype(np.float32)
    blur=cv2.GaussianBlur(gray,(0,0),8)
    ground=np.isin(tag,[1,2,10,25])
    shadow=ground&(gray<blur-18)
    w[shadow]*=0.45
    lane=tag==24
    lane_d=cv2.dilate(lane.astype(np.uint8),np.ones((3,3),np.uint8))>0
    dist=cv2.distanceTransform((~lane).astype(np.uint8),cv2.DIST_L2,5) if lane.any() else np.full(tag.shape,99,np.float32)
    w[lane_d]*=3.0; w[(dist<=3)&~lane_d]*=1.8
    rows=np.linspace(0.75,1.35,tag.shape[0],dtype=np.float32)[:,None]
    w*=rows; w[lod<0.5]*=1.2
    rain=bool(d["rain_spec"]) if "rain_spec" in d else ("rain" in pid)
    if rain: w*=0.6
    base_mean=float((1.0+3.0*mask).mean()); w*=base_mean/max(float(w.mean()),1e-6)
    stats={"dynamic_frac":float(dyn.mean()),"shadow_frac":float(shadow.mean()),"lane_frac":float(lane.mean()),"rain":rain,"conf_mean":float(conf.mean())}
    if sharp:
        gt=d["gt"].astype(np.float32); soft=cv2.GaussianBlur(gt,(0,0),1.2)
        gt2=np.clip(gt+0.6*(gt-soft),0,255)
        gt=np.where(lane_d[...,None],gt2,gt)
        y=np.moveaxis((gt-d["base_pre"].astype(np.float32))/127.5,-1,0).astype(np.float32)
    return x,y,mask,w.astype(np.float32),stats

def load(sharp):
    files=sorted(f for f in os.listdir(Q14.TRAIN_CACHE) if f.endswith(".npz") and f.startswith("o2best_"))
    data=[]; agg=[]
    for fn in files:
        d=np.load(os.path.join(Q14.TRAIN_CACHE,fn)); row=weight_and_target(d,fn[:-4],sharp); data.append(row[:4]); agg.append(row[4])
    print("target data",len(data),"sharp",sharp,"dyn",np.mean([a["dynamic_frac"] for a in agg]),"shadow",np.mean([a["shadow_frac"] for a in agg]),"lane",np.mean([a["lane_frac"] for a in agg]),"rain_n",sum(a["rain"] for a in agg),flush=True)
    return data,agg

def train(torch,arm,seed,data):
    ckpt=os.path.join(OUT,f"{arm}_s{seed}.pt")
    if os.path.isfile(ckpt):
        model=Q5.build_model(torch,data[0][0].shape[0]); saved=torch.load(ckpt,map_location="cuda"); model.load_state_dict(saved["state"]); model.eval(); print("resume",arm,seed,flush=True); return model,saved.get("hist",[])
    torch.manual_seed(seed); rng=np.random.default_rng(seed); model=Q5.build_model(torch,data[0][0].shape[0])
    opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=Q5.STEPS); hist=[]; t0=time.time()
    for step in range(1,Q5.STEPS+1):
        if step%200==1: Q5.guard()
        xs,ys,ws=[],[],[]
        for _ in range(Q5.BS):
            x,y,mask,w=data[int(rng.integers(0,len(data)))]
            top=int(rng.integers(0,x.shape[1]-Q5.CROP+1)); left=int(rng.integers(0,x.shape[2]-Q5.CROP+1))
            xc=x[:,top:top+Q5.CROP,left:left+Q5.CROP]; yc=y[:,top:top+Q5.CROP,left:left+Q5.CROP]; wc=w[top:top+Q5.CROP,left:left+Q5.CROP]
            if rng.random()<0.5: xc,yc,wc=xc[:,:,::-1],yc[:,:,::-1],wc[:,::-1]
            xs.append(np.ascontiguousarray(xc)); ys.append(np.ascontiguousarray(yc)); ws.append(np.ascontiguousarray(wc))
        xb=torch.as_tensor(np.stack(xs),device="cuda"); yb=torch.as_tensor(np.stack(ys),device="cuda"); wb=torch.as_tensor(np.stack(ws),device="cuda")[:,None]
        pred=model(xb); loss=(wb*(pred-yb).abs()).mean()+0.5*(wb*(pred-yb)**2).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sched.step()
        if step%500==0 or step==Q5.STEPS:
            row={"step":step,"loss":round(float(loss.detach()),5),"sec":round(time.time()-t0,1)}; hist.append(row); print(arm,seed,row,flush=True)
    torch.save({"state":model.state_dict(),"arm":arm,"seed":seed,"hist":hist},ckpt); model.eval(); return model,hist

def main():
    import torch
    Q5.guard(); models={}; hists={}; stats={}
    for arm,sharp in [("semw",False),("semwsharp",True)]:
        data,agg=load(sharp); stats[arm]={"dynamic_frac":float(np.mean([a["dynamic_frac"] for a in agg])),"shadow_frac":float(np.mean([a["shadow_frac"] for a in agg])),"lane_frac":float(np.mean([a["lane_frac"] for a in agg])),"rain_n":int(sum(a["rain"] for a in agg)),"conf_mean":float(np.mean([a["conf_mean"] for a in agg]))}
        for seed in (0,1):
            m,h=train(torch,arm,seed,data); models[f"{arm}_s{seed}"]=m; hists[f"{arm}_s{seed}"]=h
    summary=Q14.evaluate(torch,models); summary["hist"]=hists; summary["target_stats"]=stats
    summary["design"]="dynamic/shadow down-weight; rain x0.6 separate; confidence from hole/lod; lane x3 near-lane x1.8; near row/lod weight; semwsharp adds lane-guided GT unsharp alpha0.6"
    for arm in ("semw","semwsharp"):
        summary.setdefault("seed_avg_primary",{})[arm]={s:round(float(np.mean([summary["arms"][f"{arm}_s{seed}"][s]["feather48_a30"]["ssim_gt"] for seed in (0,1)])),4) for s in ("eval15","disp50")}
    json.dump(summary,open(os.path.join(OUT,"summary_target_sharp.json"),"w"),ensure_ascii=False,indent=1)
    print("TARGET_SHARP_DONE",json.dumps(summary["seed_avg_primary"]),flush=True)
if __name__=="__main__": main()
