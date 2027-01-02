#!/usr/bin/env python3
"""AB 재실험: 시간·이전 프레임 + 이동 앵커 Δxyz + 앵커 해상도 축.
관측 고정·구멍+경계만, feather/harmonic 제거, 층 ON/OFF, remove/far-shuffle,
시간/이전프레임 대조 분리, 구멍 L1/gap, 게이트 0.6888, 시맨틱 진단 전용,
인스턴스·actor box BLOCKED, 768 캐시 감독(1920 팔도 native1920 감독 아님 라벨).
속도 정보 캐시에 없음(서브2 CARLA 드라이버 불일치 신규 수집 불가)."""
import argparse, json, os, subprocess, sys
import numpy as np
PCACHE="/mnt/hdd/suhlee/v-orv-probe-20261231/probe3_parallel/pcache"
def load_cache():
    pids=json.load(open(os.path.join(PCACHE,"DONE.json")))["pids"]; assert len(pids)==665
    spec={"base":((432,768,3),np.uint8),"gt":((432,768,3),np.uint8),"hole":((432,768),np.bool_),
          "rgb_small":((4,144,256,3),np.uint8),"depth_small":((4,144,256),np.float16),
          "sem_idx":((4,72,128),np.uint8)}
    mm={}
    for n,(tail,dt) in spec.items():
        mm[n]=np.lib.format.open_memmap(os.path.join(PCACHE,n+".npy"),mode="r",dtype=dt,shape=(665,)+tail)
    dino=np.lib.format.open_memmap(os.path.join(PCACHE,"dino_tok.npy"),mode="r",dtype=np.float16,shape=(665,4,8,14,384))
    return pids,mm,dino
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--layer",choices=["on","off"],required=True)
    ap.add_argument("--aw",type=int,required=True); ap.add_argument("--ah",type=int,required=True)
    ap.add_argument("--steps",type=int,default=1200); ap.add_argument("--out",required=True)
    ap.add_argument("--seed",type=int,default=1)
    args=ap.parse_args(); AW,AH=args.aw,args.ah
    os.makedirs(args.out,exist_ok=True)
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    free,total=torch.cuda.mem_get_info()
    print(f"VRAM free={free/1048576:.0f}MiB total={total/1048576:.0f}MiB frac={free/total:.3f}",flush=True)
    if free<0.30*total: print("VRAM_RULE_WAIT",flush=True); return 4
    dev="cuda"; pids,mm,dino=load_cache()
    BS=2 if AW>=1920 else 4; ACC=2 if AW>=1920 else 1
    def batch(idxs,src=None,prev_src=None):
        src=src if src is not None else idxs
        prev=[max(i-1,0) for i in idxs] if prev_src is None else prev_src
        b={}
        b["base"]=torch.as_tensor(np.stack([np.asarray(mm["base"][i]) for i in idxs]),device=dev).float()/255.
        b["gt"]=torch.as_tensor(np.stack([np.asarray(mm["gt"][i]) for i in idxs]),device=dev).float()/255.
        b["hole"]=torch.as_tensor(np.stack([np.asarray(mm["hole"][i]) for i in idxs]),device=dev)
        rgb=np.stack([np.asarray(mm["rgb_small"][i]) for i in src])
        b["rgb"]=torch.as_tensor(rgb,device=dev).float().permute(0,1,4,2,3).reshape(len(idxs),12,144,256)/127.5-1
        dep=np.stack([np.asarray(mm["depth_small"][i],np.float32) for i in src])
        b["depth"]=torch.clamp(torch.as_tensor(dep,device=dev)/50.,0,2)-0.5
        sem=np.stack([np.asarray(mm["sem_idx"][i]) for i in src])
        b["sem"]=torch.as_tensor(sem.astype(np.int64),device=dev)
        dn=np.stack([np.asarray(dino[i],np.float32) for i in src])
        b["dino"]=torch.as_tensor(dn,device=dev).mean(1).permute(0,3,1,2)
        pb=np.stack([np.asarray(mm["base"][i]) for i in prev]); ph=np.stack([np.asarray(mm["hole"][i]) for i in prev])
        b["prev"]=torch.cat([torch.as_tensor(pb,device=dev).float().permute(0,3,1,2)/127.5-1,
                             torch.as_tensor(ph,device=dev).float()[:,None]],1)  # B,4,432,768
        b["prev"]=F.interpolate(b["prev"],(144,256),mode="area")
        b["time"]=torch.tensor([[ (i%100)/100.0, 1.0] for i in idxs],device=dev)  # 프레임 순서·dt
        return b
    def cnn(cin,cout=64):
        return nn.Sequential(nn.Conv2d(cin,64,3,padding=1),nn.GELU(),
            nn.Conv2d(64,64,3,stride=2,padding=1),nn.GELU(),
            nn.Conv2d(64,cout,3,stride=2,padding=1),nn.GELU())
    BR=["raw","geometry","semantic","prev"]
    class Net(nn.Module):
        def __init__(s,layer_on):
            super().__init__(); s.layer_on=layer_on
            s.raw=cnn(12); s.geo=cnn(5); s.sem_cnn=cnn(32); s.prev_cnn=cnn(4)
            s.sem_emb=nn.Embedding(64,8); s.dino_proj=nn.Conv2d(384,64,1)
            s.time_mlp=nn.Sequential(nn.Linear(2,64),nn.GELU(),nn.Linear(64,256))
            s.film1=nn.Conv2d(256,256,1); s.film2=nn.Conv2d(256,256,1)
            s.head1=nn.Conv2d(256,128,3,padding=1); s.head2=nn.Conv2d(128,128,3,padding=1)
            s.head3=nn.Conv2d(128,11,3,padding=1)
            nn.init.zeros_(s.head3.weight); nn.init.zeros_(s.head3.bias)
        def branches(s,b,drop=()):
            B=b["base"].shape[0]
            base_s=F.interpolate(b["base"].permute(0,3,1,2),(144,256),mode="area")
            hole_s=F.interpolate(b["hole"].float()[:,None],(144,256),mode="nearest")
            raw=s.raw(b["rgb"])+F.interpolate(s.dino_proj(b["dino"]),(36,64),mode="bilinear",align_corners=False)
            dep_c=b["depth"]-b["depth"].mean(dim=(2,3),keepdim=True)
            geo=s.geo(torch.cat([dep_c*3,hole_s],1))
            sem=s.sem_emb(b["sem"].clamp(0,63)).permute(0,1,4,2,3).reshape(B,32,72,128); sem=s.sem_cnn(sem)
            prev=s.prev_cnn(b["prev"])
            toks={}
            for name,t in [("raw",raw),("geometry",geo),("semantic",sem),("prev",prev)]:
                t=F.interpolate(t,(AH,AW),mode="bilinear",align_corners=False)
                t=F.layer_norm(t.permute(0,2,3,1),(64,)).permute(0,3,1,2)
                t=t-t.mean(dim=(2,3),keepdim=True)
                yy,xx=torch.meshgrid(torch.linspace(-1,1,AH,device=t.device),torch.linspace(-1,1,AW,device=t.device),indexing="ij")
                xy=torch.zeros(B,64,AH,AW,device=t.device); xy[:,0]=xx; xy[:,1]=yy
                t=t+0.1*xy
                if name in drop: t=torch.zeros_like(t)
                toks[name]=t
            return toks
        def forward(s,b,drop=(),drop_time=False):
            toks=s.branches(b,drop)
            fused=torch.cat([toks[k] for k in BR],1)
            h=F.gelu(s.head1(fused))
            if s.layer_on:
                g,be=s.film1(fused).chunk(2,1); h=h*(1+0.1*torch.tanh(g))+0.1*be
                tm=torch.zeros_like(b["time"]) if drop_time else b["time"]
                tg,tb=s.time_mlp(tm).chunk(2,1); h=h*(1+0.1*torch.tanh(tg)[:,:,None,None])+0.1*tb[:,:,None,None]
            h=F.gelu(s.head2(h))
            if s.layer_on:
                g,be=s.film2(fused).chunk(2,1); h=h*(1+0.1*torch.tanh(g))+0.1*be
            return s.head3(h),toks
    def render(b,out):
        base_a=F.interpolate(b["base"].permute(0,3,1,2),(AH,AW),mode="area")
        hole_a=F.interpolate(b["hole"].float()[:,None],(AH,AW),mode="area")
        base_a=base_a*(1-(hole_a>0.5).float())
        color_a=torch.clamp(base_a+torch.tanh(out[:,:3]),0,1)
        # 이동 앵커: dxyz 중 dx,dy로 색 맵 warp, dz는 불투명도 조절
        dxyz=torch.tanh(out[:,8:11])*0.05
        B=out.shape[0]
        yy,xx=torch.meshgrid(torch.linspace(-1,1,AH,device=out.device),torch.linspace(-1,1,AW,device=out.device),indexing="ij")
        grid=torch.stack([xx[None]+dxyz[:,0],yy[None]+dxyz[:,1]],-1)
        color_a=F.grid_sample(color_a,grid,mode="bilinear",padding_mode="border",align_corners=True)
        sw=F.softmax(torch.cat([out[:,3:5],torch.zeros_like(out[:,:1])],1),1)
        opacity=torch.sigmoid(out[:,5:6]+dxyz[:,2:3])
        dyn=torch.sigmoid(out[:,6:7]); lifespan=torch.sigmoid(out[:,7:8])
        opacity=opacity*(1-dyn*(1-lifespan))
        RH,RW=min(AH,432),min(AW,768)
        color_r=F.interpolate(color_a,(RH,RW),mode="area" if AH>432 else "bilinear",align_corners=False if AH<=432 else None)
        op_r=F.interpolate(opacity,(RH,RW),mode="bilinear",align_corners=False)
        sw_r=F.interpolate(sw,(RH,RW),mode="bilinear",align_corners=False)
        def blur(x,k):
            pad=k//2; ker=torch.ones(1,1,k,k,device=x.device)/(k*k)
            return F.conv2d(F.pad(x,(pad,pad,pad,pad),mode="reflect"),ker.expand(3,1,k,k),groups=3)
        splat=sw_r[:,0:1]*color_r+sw_r[:,1:2]*blur(color_r,3)+sw_r[:,2:3]*blur(color_r,5)
        gen=torch.clamp(splat*op_r+color_r*(1-op_r),0,1)
        gen_full=F.interpolate(gen,(432,768),mode="bilinear",align_corners=False)
        hole=b["hole"].float()[:,None]; repair=F.max_pool2d(hole,9,stride=1,padding=4)
        final=b["base"].permute(0,3,1,2)*(1-repair)+gen_full*repair
        return final,gen_full,repair,{"dyn_mean":float(dyn.mean()),"lifespan_mean":float(lifespan.mean()),
                                      "dxyz_abs_mean":float(dxyz.abs().mean())}
    net=Net(args.layer=="on").to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=1e-4)
    rng=np.random.default_rng(args.seed); diag={}
    with torch.no_grad():
        idx=list(range(4)); far=[(i+300)%600 for i in idx]
        t1=net.branches(batch(idx)); t2=net.branches(batch(idx,far,far))
        for k in t1:
            a=t1[k].flatten(1); c=t2[k].flatten(1)
            diag[k+"_cosine_far"]=float(F.cosine_similarity(a,c,1).mean())
    print("DIAG",json.dumps(diag),flush=True)
    gate_cos={k:v for k,v in diag.items() if not k.startswith("geometry")}
    print("DIAG_NOTE geometry rig-constant depth cosine recorded, gate on raw/semantic/prev",flush=True)
    if max(gate_cos.values())>=0.99: print("DIAG_GATE_ABORT cosine>=0.99",flush=True); return 5
    hist=[]
    for step in range(1,args.steps+1):
        opt.zero_grad(); tot=None
        for _ in range(ACC):
            idx=rng.integers(0,600,BS).tolist(); b=batch(idx)
            drop=()
            if rng.random()<0.25: drop=(BR[rng.integers(0,4)],)
            out,toks=net(b,drop); final,gen,repair,stats=render(b,out)
            gt=b["gt"].permute(0,3,1,2); hole=b["hole"].float()[:,None]
            hole_l1=((final-gt).abs()*hole).sum()/hole.sum().clamp_min(1)/3
            bnd=(repair-hole).clamp(0,1); bnd_l1=((final-gt).abs()*bnd).sum()/bnd.sum().clamp_min(1)/3
            far=[(i+300)%600 for i in idx]
            with torch.no_grad(): tf=net.branches(batch(idx,far,far))
            f1=torch.cat([toks[k].mean((2,3)) for k in BR],1); f2=torch.cat([tf[k].mean((2,3)) for k in BR],1)
            logits=F.normalize(f1,dim=1)@F.normalize(f2,dim=1).T/0.1
            infonce=F.cross_entropy(logits,torch.arange(BS,device=dev))
            loss=(hole_l1*9.+bnd_l1*3.+(final-gt).abs().mean()+0.05*infonce)/ACC
            loss.backward(); tot=loss.detach()*ACC
        opt.step()
        if step%50==0 or step==1:
            free,_=torch.cuda.mem_get_info()
            rec={"step":step,"loss":float(tot),"hole_l1":float(hole_l1),"vram_free_mib":free/1048576,**stats}
            hist.append(rec); print("STEP",json.dumps(rec),flush=True)
            if free<6*1024*1048576: print("GUARD_STOP free<6GiB",flush=True); break
    torch.save(net.state_dict(),os.path.join(args.out,"adapter_final.pt"))
    def ssim(x,y):
        k=11; ax=torch.arange(k,device=x.device).float()-k//2
        g=torch.exp(-ax**2/(2*1.5**2)); g=g/g.sum(); ker=(g[:,None]*g[None,:]).expand(3,1,k,k)
        def f(v): return F.conv2d(F.pad(v,(5,5,5,5),mode="reflect"),ker,groups=3)
        mx,my=f(x),f(y); sx=f(x*x)-mx*mx; sy=f(y*y)-my*my; sxy=f(x*y)-mx*my
        return float((((2*mx*my+1e-4)*(2*sxy+9e-4))/((mx*mx+my*my+1e-4)*(sx+sy+9e-4))).mean())
    def evaluate(idxs,drop=(),shuffle=None,prev_shuffle=None,drop_time=False):
        ss=[];hm=[];finals=[]
        with torch.no_grad():
            for i in idxs:
                src=[shuffle[i]] if shuffle else None
                ps=[prev_shuffle[i]] if prev_shuffle else None
                b=batch([i],src,ps); out,_=net(b,drop,drop_time); final,_,_,_=render(b,out)
                gt=b["gt"].permute(0,3,1,2); hole=b["hole"].float()[:,None]
                ss.append(ssim(final,gt)); hm.append(float(((final-gt).abs()*hole).sum()/hole.sum().clamp_min(1)/3*255))
                finals.append((final[0].permute(1,2,0).cpu().numpy()*255).astype(np.uint8))
        return {"ssim":float(np.mean(ss)),"hole_mae":float(np.mean(hm))},finals
    eval_idx=list(range(600,615)); disp_idx=list(range(615,665))
    far_eval={i:(i-600+300)%600 for i in eval_idx+disp_idx}
    arms={}
    for name,kw in [("fusion",{}),("all_remove",{"drop":tuple(BR)}),("all_shuffle",{"shuffle":far_eval,"prev_shuffle":far_eval}),
                    ("remove_prev",{"drop":("prev",)}),("shuffle_prev",{"prev_shuffle":far_eval}),
                    ("remove_time",{"drop_time":True}),("remove_raw",{"drop":("raw",)}),
                    ("remove_geometry",{"drop":("geometry",)}),("remove_semantic",{"drop":("semantic",)})]:
        arms[name],_=evaluate(eval_idx,**kw)
    arms["disp50_fusion"],disp_finals=evaluate(disp_idx)
    with torch.no_grad():
        arms["input"]={"ssim":float(np.mean([ssim(batch([i])["base"].permute(0,3,1,2),batch([i])["gt"].permute(0,3,1,2)) for i in eval_idx]))}
    summary={"probe":"AB 재실험 시간·이전프레임+이동앵커 dxyz+앵커해상도축","layer_mode":args.layer,
      "anchor":f"{AW}x{AH}","steps":args.steps,"batch":BS,"accum":ACC,"seed":args.seed,
      "conditions":{"cache":"pcache 768x432 감독, 1920 팔도 native1920 감독 아님","composite":"no_feather/no_harmonic 관측고정 구멍+경계만",
        "prev":"이전 프레임 base+hole 전용 인코더, 시간 프레임순서·dt, 속도 캐시 없음",
        "semantic":"진단 전용, 인스턴스·actor box BLOCKED"},
      "diagnostics":diag,"hist_tail":hist[-5:],"arms_eval15":arms,
      "gate":{"target_ssim":0.6888,"fusion_ge_gate":arms["fusion"]["ssim"]>=0.6888,
        "fusion_gt_remove":arms["fusion"]["ssim"]>arms["all_remove"]["ssim"],
        "fusion_gt_shuffle":arms["fusion"]["ssim"]>arms["all_shuffle"]["ssim"]}}
    json.dump(summary,open(os.path.join(args.out,"summary.json"),"w"),indent=1)
    print("SUMMARY",json.dumps(arms),json.dumps(summary["gate"]),flush=True)
    try:
        from PIL import Image
        media=os.path.join(args.out,"media"); frames=os.path.join(media,"frames"); os.makedirs(frames,exist_ok=True)
        for j,i in enumerate(disp_idx):
            pair=np.concatenate([np.asarray(mm["gt"][i]),disp_finals[j]],axis=1)
            Image.fromarray(pair).resize((1024,288)).save(os.path.join(frames,f"{j:03d}.png"))
        subprocess.run(["/usr/bin/ffmpeg","-y","-framerate","10","-i",os.path.join(frames,"%03d.png"),
          "-c:v","libx264","-pix_fmt","yuv420p","-r","10","-movflags","+faststart",
          os.path.join(media,"gt_vs_fusion.mp4")],check=True,capture_output=True)
        print("MEDIA_DONE",flush=True)
    except Exception as e: print("MEDIA_FAIL",repr(e),flush=True)
    open(os.path.join(args.out,"report.md"),"w").write(f"# AB 재실험 {AW}x{AH} layer={args.layer}\n\n```json\n{json.dumps(summary,indent=1)}\n```\n")
    return 0
if __name__=="__main__": sys.exit(main())
