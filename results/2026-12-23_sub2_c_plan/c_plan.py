#!/usr/bin/env python3
"""서브2 C안 계획: 768 긴 학습 + 관측 마스크 보존 + 헤드 렌더 복구 결합."""
import json, os
import numpy as np
from PIL import Image, ImageFilter
from c_deep import base_conds, dino_bev_conds, encode_latents, evaluate, train, DS
from sdxl_lora_train import _load_manifest, image_metrics, select_eval_pairs

def mean(rows): return {k: round(float(np.mean([r[k] for r in rows])),4) for k in rows[0]}

def main():
    results={}
    meta,conds=base_conds(); pairs=_load_manifest(DS)
    assert [p["id"] for p in meta["pairs"]]==[p["id"] for p in pairs]
    train_idx=[i for i,p in enumerate(pairs) if p["split"]=="train"]
    eval_pairs=select_eval_pairs(pairs,3,3,1); id2i={p["id"]:i for i,p in enumerate(pairs)}
    eval_idx=[id2i[p["id"]] for p in eval_pairs]
    # 1) 768 longer: 3200 steps batch2 (6400 samples, 2x previous)
    if not os.path.exists("c-plan-res768long/ckpt3200/meta.json"):
        lat768=encode_latents(DS,pairs,(768,432))
        train("res768long",conds,lat768,pairs,train_idx,"c-plan-res768long",
              steps=3200,batch=2,res=(768,432),ckpts=(1600,2400,3200))
    best=None
    for ck in (1600,2400,3200):
        for cs in (0.2,0.6):
            r=evaluate(f"c-plan-res768long/ckpt{ck}",conds,pairs,eval_idx,DS,
                       f"c-plan-res768long/eval{ck}-{cs}",cs)
            results[f"res768long{ck}-{cs}"]=r["mean_all"]
            if best is None or r["mean_all"]["ssim_gt"]>best[0]: best=(r["mean_all"]["ssim_gt"],ck,cs)
    _,bck,bcs=best; results["best"]={"ckpt":bck,"cond":bcs}
    print("BEST",best,flush=True)
    # 2) observed-mask preservation: blend BEV only where observed, feathered
    evaldir=f"c-plan-res768long/eval{bck}-{bcs}"
    for alpha in (0.2,0.3,0.5,0.7,1.0):
        rows=[]
        for p in eval_pairs:
            gen=np.asarray(Image.open(f"{evaldir}/{p['id']}_after.png")).astype(np.float32)
            bev=np.asarray(Image.open(f"{evaldir}/{p['id']}_bev.png")).astype(np.float32)
            gt=np.asarray(Image.open(f"{evaldir}/{p['id']}_gt.png"))
            mask=(bev.max(2)>8).astype(np.float32)
            mask=np.asarray(Image.fromarray((mask*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))).astype(np.float32)/255
            out=(gen*(1-alpha*mask[...,None])+bev*(alpha*mask[...,None])).clip(0,255).astype(np.uint8)
            if alpha==0.3: Image.fromarray(out).save(f"{evaldir}/{p['id']}_obs03.png")
            rows.append(image_metrics(out,gt,bev.astype(np.uint8)))
        results[f"observed_alpha{alpha}"]=mean(rows); print("OBS",alpha,results[f"observed_alpha{alpha}"],flush=True)
    # 3) head-render recovery: expand model (DINO-on-BEV 70ch) generates fill,
    #    blended only into black holes of town10 head render; head preserved elsewhere.
    os.makedirs("head-dataset",exist_ok=True)
    head_pairs=[]; frames=[0,8,16,24,25,32,40,49]
    import cv2
    for n in frames:
        im=np.asarray(Image.open(f"sub2-best1-out/frames_best/frame_{n:04d}.png").convert("RGB"))
        # 1536x460: label strip on top, GT left / result right, each 768x432
        gt=im[-432:,:768]; head=im[-432:,768:]
        Image.fromarray(head).save(f"head-dataset/head{n}.png")
        Image.fromarray(gt).save(f"head-dataset/gt{n}.png")
        can=cv2.Canny(cv2.cvtColor(head,cv2.COLOR_RGB2GRAY),50,150)
        Image.fromarray(can).save(f"head-dataset/canny{n}.png")
        head_pairs.append({"id":f"head{n}","split":"eval","prompt":"third person view of a car driving on a city street, seen from behind and above, photorealistic, clear sunny day",
                           "bev":os.path.abspath(f"head-dataset/head{n}.png"),
                           "canny":os.path.abspath(f"head-dataset/canny{n}.png"),
                           "gt":os.path.abspath(f"head-dataset/gt{n}.png")})
    expand_pairs=_load_manifest("lora-dataset-expand")
    all_pairs=expand_pairs+head_pairs
    conds2=dino_bev_conds("lora-dataset-expand",all_pairs,False)
    head_idx=list(range(len(expand_pairs),len(all_pairs)))
    r=evaluate("c-deep-expand/ckpt400",conds2,all_pairs,head_idx,"lora-dataset-expand",
               "c-plan-head/gen",0.2)
    results["head_gen_only"]=r["mean_all"]
    for alpha in (0.5,0.7,1.0):
        rows=[]; base_rows=[]
        for p in head_pairs:
            gen=np.asarray(Image.open(f"c-plan-head/gen/{p['id']}_after.png")).astype(np.float32)
            head=np.asarray(Image.open(p["bev"])).astype(np.float32)
            gt=np.asarray(Image.open(p["gt"]))
            hole=(head.max(2)<10).astype(np.float32)
            hole=np.asarray(Image.fromarray((hole*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2))).astype(np.float32)/255
            out=(head*(1-alpha*hole[...,None])+gen*(alpha*hole[...,None])).clip(0,255).astype(np.uint8)
            if alpha==1.0: Image.fromarray(out).save(f"c-plan-head/gen/{p['id']}_recovered.png")
            rows.append(image_metrics(out,gt,head.astype(np.uint8)))
            base_rows.append(image_metrics(head.astype(np.uint8),gt,head.astype(np.uint8)))
        results[f"head_recovery_alpha{alpha}"]=mean(rows)
        results["head_base"]=mean(base_rows)
        print("HEAD",alpha,results[f"head_recovery_alpha{alpha}"],"base",results["head_base"],flush=True)
    json.dump(results,open("c-plan-results.json","w"),indent=2)
    print(json.dumps(results,indent=2))

if __name__=="__main__": main()
