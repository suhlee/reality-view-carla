#!/usr/bin/env python3
"""C안 심층 보강 (서브2, 2026-12-23). 팔:
- edge: 기존66 + latent Sobel 엣지 손실
- res768: 기존66, 768x432 학습
- expand: 1818쌍, DINO-on-BEV PCA64+RGB+canny+관측+거리 =70ch
- semctl/sem: d데이터 529쌍, expand와 같은 70ch vs +의미 one-hot9=79ch
평가: 대표 7쌍(seed0,20step,guidance7,cond0.2/0.6), sem 계열은 d eval 7쌍.
"""
import argparse, json, os, time
import numpy as np
from PIL import Image
from c_cond_encoder import load_cond, residual_shapes_for
from sdxl_full_train import build_full_encoder
from sdxl_lora_train import (INFER_RES, NEGATIVE, TRAIN_RES, image_metrics,
                             lr_factor, select_eval_pairs, _load_manifest, _time_ids)

MODEL="sdxl-base-1.0"; PREP="c-cond-prep-20261218"; CACHE="c-cond-cache-20261218"; DS="lora-dataset"

def radial(h,w):
    y,x=np.mgrid[0:h,0:w]
    r=np.sqrt(((x-w/2)/(w/2))**2+((y-h/2)/(h/2))**2)/np.sqrt(2)
    return r.astype(np.float32)

def base_conds():
    meta=json.load(open(f"{PREP}/prep_meta.json"))
    mean=np.array(meta["feat_mean"],dtype=np.float32); std=np.array(meta["feat_std"],dtype=np.float32)
    conds={i:load_cond(PREP,i,mean,std).astype(np.float16) for i in range(len(meta["pairs"]))}
    return meta,conds

def dino_bev_conds(dataset,pairs,semantic=False):
    """BEV 이미지 DINOv2 특징 PCA64 + RGB3+canny1+관측1+거리1 (+의미9)."""
    import torch, torch.nn.functional as F
    # DINOv2 vits14 로컬 가중치
    import glob
    cand=glob.glob("dinov2-weights/*")+glob.glob("**/dinov2_vits14*.pth",recursive=True)
    print("dino cand",cand,flush=True)
    model=torch.hub.load("facebookresearch/dinov2","dinov2_vits14",pretrained=False)
    sd=None
    for c in cand:
        if c.endswith((".pth",".pt")):
            try: sd=torch.load(c,map_location="cpu"); break
            except Exception as e: print(c,e)
    if sd is not None:
        if isinstance(sd,dict) and "model" in sd: sd=sd["model"]
        model.load_state_dict(sd,strict=False)
    model=model.cuda().eval()
    feats=[]
    with torch.no_grad():
        for s in range(0,len(pairs),16):
            imgs=[]
            for p in pairs[s:s+16]:
                im=Image.open(os.path.join(dataset,p["bev"])).convert("RGB").resize((518,294))
                a=np.asarray(im).astype(np.float32)/255
                a=((a-[0.485,0.456,0.406])/[0.229,0.224,0.225]).astype(np.float32)
                imgs.append(torch.from_numpy(a).permute(2,0,1))
            x=torch.stack(imgs).cuda()
            out=model.forward_features(x)["x_norm_patchtokens"]  # B,37*21,384
            f=out.reshape(-1,21,37,384).permute(0,3,1,2)
            f=F.interpolate(f,size=(72,128),mode="bilinear",align_corners=False)
            feats.append(f.cpu().numpy().astype(np.float32))
            if s%320==0: print("dino",s,flush=True)
    feats=np.concatenate(feats)  # N,384,72,128
    train_idx=[i for i,p in enumerate(pairs) if p["split"]=="train"]
    sample=feats[train_idx][:, :, ::6, ::6].transpose(0,2,3,1).reshape(-1,384)
    mu=sample.mean(0); cov=np.cov((sample-mu).T)
    vals,vecs=np.linalg.eigh(cov); comp=vecs[:,-64:][:,::-1].T
    proj=np.empty((len(feats),64,72,128),dtype=np.float32)
    comp_t=torch.from_numpy(comp.T.copy().astype(np.float32)).cuda(); mu_t=torch.from_numpy(mu.astype(np.float32)).cuda()
    for s in range(0,len(feats),64):
        f=torch.from_numpy(feats[s:s+64]).cuda()
        proj[s:s+64]=torch.einsum("nchw,ck->nkhw",f-mu_t[None,:,None,None],comp_t).cpu().numpy()
    del comp_t,mu_t; torch.cuda.empty_cache()
    sd64=proj[train_idx].std(axis=(0,2,3),keepdims=True)+1e-6
    proj=(proj/sd64).astype(np.float32)
    del model,feats; torch.cuda.empty_cache()
    conds={}
    for i,p in enumerate(pairs):
        bev=np.asarray(Image.open(os.path.join(dataset,p["bev"])).convert("RGB").resize((128,72))).astype(np.float32)/255
        can=np.asarray(Image.open(os.path.join(dataset,p["canny"])).convert("L").resize((128,72))).astype(np.float32)/255
        obs=(bev.max(2)>0.02).astype(np.float32)
        parts=[proj[i],bev.transpose(2,0,1)*2-1,can[None],obs[None],radial(72,128)[None]]
        if semantic:
            lab=np.load(os.path.join(dataset,"labels",p["id"]+".npy"))
            one=np.zeros((9,120,120),dtype=np.float32)
            for k in range(9): one[k]=(lab==k)
            import torch as T, torch.nn.functional as TF
            one=TF.interpolate(T.from_numpy(one)[None],size=(72,128),mode="area")[0].numpy()
            parts.append(one)
        conds[i]=np.concatenate(parts).astype(np.float16)
    return conds

def encode_latents(dataset,pairs,size):
    import torch
    from diffusers import AutoencoderKL
    vae=AutoencoderKL.from_pretrained(MODEL,subfolder="vae",torch_dtype=torch.float32,variant="fp16").cuda().eval()
    lat={}
    with torch.no_grad():
        for s in range(0,len(pairs),8):
            imgs=[]
            for p in pairs[s:s+8]:
                im=Image.open(os.path.join(dataset,p["gt"])).convert("RGB").resize(size)
                imgs.append(torch.from_numpy(np.asarray(im).astype(np.float32)/127.5-1).permute(2,0,1))
            x=torch.stack(imgs).cuda()
            z=vae.encode(x).latent_dist.mode()*vae.config.scaling_factor
            for j in range(len(imgs)): lat[s+j]=z[j].cpu()
    del vae; torch.cuda.empty_cache()
    return lat

def train(arm,conds,latents,pairs,train_idx,out,steps=800,batch=4,edge_w=0.0,res=TRAIN_RES,ckpts=(400,800)):
    import torch, torch.nn.functional as F
    from diffusers import DDPMScheduler, UNet2DConditionModel
    t0=time.time(); torch.cuda.reset_peak_memory_stats()
    text_emb=torch.load(f"{CACHE}/text_emb.pt")
    # 없는 프롬프트는 기존 것 중 하나로 대체 기록
    fallback=list(text_emb.keys())[0]
    in_ch=conds[train_idx[0]].shape[0]
    unet=UNet2DConditionModel.from_pretrained(MODEL,subfolder="unet",torch_dtype=torch.float16,variant="fp16").cuda().float()
    unet.requires_grad_(True)
    enc=build_full_encoder(in_ch=in_ch).cuda().float()
    opt=torch.optim.AdamW([{"params":unet.parameters(),"lr":1e-5},{"params":enc.parameters(),"lr":5e-4}],
                          weight_decay=0.0,betas=(0.9,0.999),eps=1e-8,fused=True)
    sched=DDPMScheduler.from_pretrained(MODEL,subfolder="scheduler"); alphas=sched.alphas_cumprod.cuda()
    rng=np.random.default_rng(0); gen=torch.Generator("cuda").manual_seed(0)
    order=[]
    while len(order)<steps*batch: order+=list(rng.permutation(train_idx))
    os.makedirs(out,exist_ok=True); losses=[]
    for step in range(steps):
        idxs=order[step*batch:(step+1)*batch]
        embs=[];pooleds=[]
        for i in idxs:
            e,p=text_emb.get(pairs[i]["prompt"],text_emb[fallback]); embs.append(e);pooleds.append(p)
        emb=torch.cat(embs).cuda(); pooled=torch.cat(pooleds).cuda()
        t=torch.from_numpy(rng.integers(0,1000,size=batch)).cuda()
        lat=torch.stack([latents[i] for i in idxs]).cuda().float()
        noise=torch.randn(lat.shape,generator=gen,device="cuda")
        ac=alphas[t].view(-1,1,1,1); noisy=ac.sqrt()*lat+(1-ac).sqrt()*noise
        for g,base in zip(opt.param_groups,(1e-5,5e-4)): g["lr"]=base*lr_factor(step,steps,50)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            cond=torch.stack([torch.from_numpy(conds[i].astype(np.float32)) for i in idxs]).cuda()
            if res!=TRAIN_RES:
                cond=F.interpolate(cond,size=(108,192),mode="bilinear",align_corners=False)
            down,mid=enc(cond)
            if res!=TRAIN_RES:
                shapes,mid_shape=residual_shapes_for(lat.shape[2],lat.shape[3])
                down=[F.interpolate(d.float(),size=(h,w),mode="bilinear",align_corners=False) for d,(c,h,w) in zip(down,shapes)]
                mid=F.interpolate(mid.float(),size=mid_shape[1:],mode="bilinear",align_corners=False)
            pred=unet(noisy,t,encoder_hidden_states=emb,
                      added_cond_kwargs={"text_embeds":pooled,"time_ids":_time_ids(res,"cuda",torch.float32).repeat(batch,1)},
                      down_block_additional_residuals=down,mid_block_additional_residual=mid).sample
        loss=F.mse_loss(pred.float(),noise)
        if edge_w>0:
            x0=(noisy-(1-ac).sqrt()*pred.float())/ac.sqrt().clamp(min=0.05)
            def sob(z): return torch.cat([z[:,:,:,1:]-z[:,:,:,:-1],z[:,:,1:]-z[:,:,:-1]],dim=2) if False else (z[:,:,:,1:]-z[:,:,:,:-1],z[:,:,1:]-z[:,:,:-1])
            px,py=sob(x0); gx,gy=sob(lat)
            eloss=F.l1_loss(px,gx)+F.l1_loss(py,gy)
            loss=loss+edge_w*eloss
        loss.backward(); torch.nn.utils.clip_grad_norm_(list(unet.parameters())+list(enc.parameters()),1.0)
        opt.step(); opt.zero_grad(set_to_none=True); losses.append(loss.item())
        if step%100==0: print(arm,step,round(float(np.mean(losses[-50:])),4),f"{time.time()-t0:.0f}s",flush=True)
        if step+1 in ckpts:
            d=os.path.join(out,f"ckpt{step+1}"); os.makedirs(d,exist_ok=True)
            unet.half().save_pretrained(os.path.join(d,"unet")); unet.float()
            torch.save({k:v.half().cpu() for k,v in enc.state_dict().items()},os.path.join(d,"cond.pt"))
            json.dump({"in_ch":int(in_ch),"res":list(res)},open(os.path.join(d,"meta.json"),"w"))
    summ={"arm":arm,"steps":steps,"batch":batch,"train_pairs":len(train_idx),"in_ch":int(in_ch),
          "loss_last50":round(float(np.mean(losses[-50:])),4),"elapsed_s":round(time.time()-t0,1),
          "peak_vram_gib":round(torch.cuda.max_memory_allocated()/1024**3,2)}
    json.dump(summ,open(os.path.join(out,"train_summary.json"),"w"),indent=2)
    print(json.dumps(summ),flush=True)
    del unet,enc,opt; torch.cuda.empty_cache()
    return summ

def evaluate(ckpt,conds,pairs,eval_idx,dataset,out,cond_scale=0.2):
    import torch, torch.nn.functional as F
    from diffusers import AutoencoderKL, EulerDiscreteScheduler, UNet2DConditionModel
    meta=json.load(open(os.path.join(ckpt,"meta.json")))
    text_emb=torch.load(f"{CACHE}/text_emb.pt"); fallback=list(text_emb.keys())[0]
    unet=UNet2DConditionModel.from_pretrained(os.path.join(ckpt,"unet"),torch_dtype=torch.float16).cuda().eval()
    enc=build_full_encoder(in_ch=meta["in_ch"]).cuda().float().eval()
    enc.load_state_dict(torch.load(os.path.join(ckpt,"cond.pt")))
    sched=EulerDiscreteScheduler.from_pretrained(MODEL,subfolder="scheduler")
    lat_h,lat_w=INFER_RES[1]//8,INFER_RES[0]//8
    shapes,mid_shape=residual_shapes_for(lat_h,lat_w)
    os.makedirs(out,exist_ok=True); latents_out={}
    with torch.no_grad():
        for i in eval_idx:
            pair=pairs[i]
            e,p=text_emb.get(pair["prompt"],text_emb[fallback]); en,pn=text_emb[NEGATIVE]
            emb=torch.cat([en,e]).cuda().half(); pooled=torch.cat([pn,p]).cuda().half()
            tids=_time_ids(INFER_RES,"cuda",torch.float16).repeat(2,1)
            sched.set_timesteps(20,device="cuda")
            gen=torch.Generator("cuda").manual_seed(0)
            lat=torch.randn((1,4,lat_h,lat_w),generator=gen,device="cuda",dtype=torch.float16)*sched.init_noise_sigma
            cond=torch.from_numpy(conds[i].astype(np.float32))[None].cuda()
            with torch.autocast("cuda",dtype=torch.bfloat16): down,mid=enc(cond,scale=cond_scale)
            down=[F.interpolate(d.float(),size=(h,w),mode="bilinear",align_corners=False).half() for d,(c,h,w) in zip(down,shapes)]
            mid=F.interpolate(mid.float(),size=mid_shape[1:],mode="bilinear",align_corners=False).half()
            down2=[torch.cat([d,d]) for d in down]; mid2=torch.cat([mid,mid])
            for t in sched.timesteps:
                inp=sched.scale_model_input(torch.cat([lat,lat]),t)
                pred=unet(inp,t,encoder_hidden_states=emb,added_cond_kwargs={"text_embeds":pooled,"time_ids":tids},
                          down_block_additional_residuals=down2,mid_block_additional_residual=mid2).sample
                pn_,pp=pred.chunk(2); pred=pn_+7.0*(pp-pn_)
                lat=sched.step(pred,t,lat).prev_sample
            latents_out[i]=lat.cpu()
    del unet,enc; torch.cuda.empty_cache()
    vae=AutoencoderKL.from_pretrained(MODEL,subfolder="vae",torch_dtype=torch.float32,variant="fp16").cuda().eval()
    rows=[]
    with torch.no_grad():
        for i in eval_idx:
            pair=pairs[i]
            img=vae.decode(latents_out[i].cuda().float()/vae.config.scaling_factor).sample[0]
            img=((img.clamp(-1,1)+1)*127.5).permute(1,2,0).cpu().numpy().astype(np.uint8)
            gt=np.asarray(Image.open(os.path.join(dataset,pair["gt"])).convert("RGB").resize(INFER_RES))
            bev=np.asarray(Image.open(os.path.join(dataset,pair["bev"])).convert("RGB").resize(INFER_RES))
            Image.fromarray(img).save(os.path.join(out,f"{pair['id']}_after.png"))
            Image.fromarray(gt).save(os.path.join(out,f"{pair['id']}_gt.png"))
            Image.fromarray(bev).save(os.path.join(out,f"{pair['id']}_bev.png"))
            rows.append({"id":pair["id"],"after":image_metrics(img,gt,bev)})
    del vae; torch.cuda.empty_cache()
    mean={k:round(float(np.mean([r["after"][k] for r in rows])),4) for k in rows[0]["after"]}
    res={"ckpt":ckpt,"cond_scale":cond_scale,"mean_all":mean,"pairs":rows}
    json.dump(res,open(os.path.join(out,"metrics.json"),"w"),indent=2)
    print(out,mean,flush=True)
    return res

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--arms",default="edge,res768,expand,semctl,sem")
    args=ap.parse_args(); arms=args.arms.split(",")
    results={}
    if any(a in arms for a in ("edge","edge2","res768")):
        meta,conds=base_conds(); pairs=_load_manifest(DS)
        # prep 순서와 manifest 순서 동일 가정 검증
        assert [p["id"] for p in meta["pairs"]]==[p["id"] for p in pairs]
        train_idx=[i for i,p in enumerate(pairs) if p["split"]=="train"]
        eval_pairs=select_eval_pairs(pairs,3,3,1); id2i={p["id"]:i for i,p in enumerate(pairs)}
        eval_idx=[id2i[p["id"]] for p in eval_pairs]
        lat512=torch_load_latents()
        if "edge" in arms:
            train("edge",conds,lat512,pairs,train_idx,"c-deep-edge",edge_w=0.5)
            for ck in (400,800):
                for cs in (0.2,0.6):
                    results[f"edge{ck}-{cs}"]=evaluate(f"c-deep-edge/ckpt{ck}",conds,pairs,eval_idx,DS,f"c-deep-edge/eval{ck}-{cs}",cs)["mean_all"]
        if "edge2" in arms:
            train("edge2",conds,lat512,pairs,train_idx,"c-deep-edge2",edge_w=0.05)
            for ck in (400,800):
                for cs in (0.2,0.6):
                    results[f"edge2-{ck}-{cs}"]=evaluate(f"c-deep-edge2/ckpt{ck}",conds,pairs,eval_idx,DS,f"c-deep-edge2/eval{ck}-{cs}",cs)["mean_all"]
        if "res768" in arms:
            lat768=encode_latents(DS,pairs,(768,432))
            train("res768",conds,lat768,pairs,train_idx,"c-deep-res768",steps=1600,batch=2,res=(768,432),ckpts=(800,1600))
            for ck in (800,1600):
                for cs in (0.2,0.6):
                    results[f"res768-{ck}-{cs}"]=evaluate(f"c-deep-res768/ckpt{ck}",conds,pairs,eval_idx,DS,f"c-deep-res768/eval{ck}-{cs}",cs)["mean_all"]
    if "expand" in arms:
        pairs=_load_manifest("lora-dataset-expand")
        conds=dino_bev_conds("lora-dataset-expand",pairs,False)
        train_idx=[i for i,p in enumerate(pairs) if p["split"]=="train"]
        # 평가는 원래 대표7쌍: expand manifest에서 같은 id 찾기, 없으면 eval 앞7
        orig=_load_manifest(DS); eval_pairs=select_eval_pairs(orig,3,3,1)
        id2i={p["id"]:i for i,p in enumerate(pairs)}
        eval_idx=[id2i[p["id"]] for p in eval_pairs if p["id"] in id2i]
        print("expand eval idx",eval_idx,flush=True)
        if len(eval_idx)<7:
            # 원래 eval BEV로 조건을 따로 만들어 붙인다
            extra=dino_bev_conds(DS,eval_pairs,False)
            base=len(pairs)
            for j,p in enumerate(eval_pairs):
                pairs.append(p); conds[base+j]=extra[j]
            eval_idx=list(range(base,base+len(eval_pairs)))
            # 주의: PCA가 따로 맞춰져 expand 평가 조건 분포가 다름을 기록
            results["expand_eval_note"]="eval cond PCA fit separately (ids absent in expand)"
        lat=encode_latents("lora-dataset-expand",pairs[:len(pairs)],TRAIN_RES) if False else None
        # train latent만 인코딩 (eval 쌍은 원래 DS 경로라 아래에서 분리)
        lat={}
        sub=[pairs[i] for i in train_idx]
        lat_sub=encode_latents("lora-dataset-expand",sub,TRAIN_RES)
        for j,i in enumerate(train_idx): lat[i]=lat_sub[j]
        train("expand",conds,lat,pairs,train_idx,"c-deep-expand")
        for ck in (400,800):
            for cs in (0.2,0.6):
                results[f"expand{ck}-{cs}"]=evaluate(f"c-deep-expand/ckpt{ck}",conds,pairs,eval_idx,DS,f"c-deep-expand/eval{ck}-{cs}",cs)["mean_all"]
    if any(a in arms for a in ("semctl","sem")):
        pairs=_load_manifest("d-dataset-20261218")
        train_idx=[i for i,p in enumerate(pairs) if p["split"]=="train"]
        eval_idx=[i for i,p in enumerate(pairs) if p["split"]=="eval"][:7]
        lat_sub=encode_latents("d-dataset-20261218",[pairs[i] for i in train_idx],TRAIN_RES)
        lat={i:lat_sub[j] for j,i in enumerate(train_idx)}
        if "semctl" in arms:
            conds=dino_bev_conds("d-dataset-20261218",pairs,False)
            train("semctl",conds,lat,pairs,train_idx,"c-deep-semctl")
            for ck in (400,800):
                results[f"semctl{ck}"]=evaluate(f"c-deep-semctl/ckpt{ck}",conds,pairs,eval_idx,"d-dataset-20261218",f"c-deep-semctl/eval{ck}",0.2)["mean_all"]
        if "sem" in arms:
            conds=dino_bev_conds("d-dataset-20261218",pairs,True)
            train("sem",conds,lat,pairs,train_idx,"c-deep-sem")
            for ck in (400,800):
                results[f"sem{ck}"]=evaluate(f"c-deep-sem/ckpt{ck}",conds,pairs,eval_idx,"d-dataset-20261218",f"c-deep-sem/eval{ck}",0.2)["mean_all"]
    json.dump(results,open("c-deep-results.json","w"),indent=2)
    print(json.dumps(results,indent=2))

def torch_load_latents():
    import torch
    lat=torch.load(f"{CACHE}/latents.pt")
    return {i:lat[i] for i in range(len(lat))}

if __name__=="__main__":
    main()
