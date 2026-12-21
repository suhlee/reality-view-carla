#!/usr/bin/env python3
"""VGGT+Fisheye3R 1프레임 진단 (2026-12-21 Lee 결정).

모델 문제인지 연결 문제인지 학습 없이 가른다.
1) 깊이 지도·점구름 위 그림을 DA3와 나란히 저장
2) 입력 묶음: 어안4 동시 vs 앞 1장 vs 앞 시간연속 4장
3) 배율: 프레임 공통 vs 카메라별, anchor_frac 기록
4) 공식 prepare_views(518x518 crop_resize) 대조
평가는 지면 픽셀(기하로 거리 아는 픽셀) log 오차·상관.
"""
import argparse, json, math, os, sys, time
import numpy as np
from PIL import Image, ImageDraw
from da3_depth import CAMERAS, RIG, ground_range
from da3_multiview import TARGET_H, TARGET_W
from geo_vggt_fisheye3r import ground_scale

def colorize(d, lo=0.5, hi=30.0):
    x = np.clip((np.log(np.maximum(d,1e-3))-math.log(lo))/(math.log(hi)-math.log(lo)),0,1)
    img = np.zeros((*d.shape,3),np.uint8)
    img[...,0]=(255*x).astype(np.uint8); img[...,1]=(255*(1-abs(x-.5)*2)).astype(np.uint8); img[...,2]=(255*(1-x)).astype(np.uint8)
    img[~np.isfinite(d)]=0
    return img

def metrics(raw, grounds):
    """raw/grounds: 카메라별 배열. 공통·카메라별 배율 지표."""
    scale, af = ground_scale(raw, grounds)
    out={"scale_common":round(scale,4),"anchor_frac":round(af,4),"per_cam":{}}
    for i,name in enumerate(CAMERAS[:len(raw)]):
        s_i, af_i = ground_scale([raw[i]],[grounds[i]])
        for tag,s in (("common",scale),("percam",s_i)):
            pred=raw[i]*s; gt=grounds[i]
            m=np.isfinite(pred)&np.isfinite(gt)&(pred>0)&(gt>2)&(gt<25)
            err=np.abs(np.log(pred[m]/gt[m]))
            corr=float(np.corrcoef(np.log(pred[m]),np.log(gt[m]))[0,1])
            out["per_cam"].setdefault(name,{})[tag]={
              "scale":round(s,4),"anchor_frac":round(af_i,4),
              "log_mae":round(float(err.mean()),4),
              "log_med":round(float(np.median(err)),4),
              "within25":round(float(np.mean(err<math.log(1.25))),4),
              "corr":round(corr,4)}
    return out, scale

def bev(depths, colors):
    """위에서 본 점구름 그림 +-15m, 480px."""
    canvas=np.zeros((360,360,3),np.uint8)
    for name in CAMERAS:
        if name not in depths: continue
        t,theta,dirs=ground_range(name,TARGET_W,TARGET_H)
        d=depths[name]; m=np.isfinite(d)&(d>0.3)&(d<30)
        pts=dirs[m]*d[m][:,None]+np.array(RIG[name]["pos"])
        col=colors[name][m]
        px=((pts[:,1]+15)/30*359).astype(int); py=((15-pts[:,0])/30*359).astype(int)
        ok=(px>=0)&(px<360)&(py>=0)&(py<360)
        canvas[py[ok],px[ok]]=col[ok]
    return canvas

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--out",required=True)
    ap.add_argument("--data-root",default=os.path.expanduser("~/carla-work"))
    ap.add_argument("--frame",type=int,default=68)
    args=ap.parse_args(); os.makedirs(args.out,exist_ok=True)
    run="geo-night-ped-data/town10_day"
    fdir=lambda i: os.path.join(args.data_root,run,f"frame_{i:06d}")
    grounds={}
    for n in CAMERAS:
        gt=ground_range(n,TARGET_W,TARGET_H)[0].copy()
        sem=np.asarray(Image.open(os.path.join(fdir(args.frame),f"{n}_semantic.png")))
        sem=sem[:,:,0] if sem.ndim==3 else sem
        sem=np.asarray(Image.fromarray(sem).resize((TARGET_W,TARGET_H),Image.NEAREST))
        gt[~np.isin(sem,(1,24,25))]=np.nan
        grounds[n]=gt
    colors={n:np.asarray(Image.open(os.path.join(fdir(args.frame),f"{n}.png")).convert("RGB").resize((TARGET_W,TARGET_H))) for n in CAMERAS}
    sys.path.insert(0,os.path.expanduser("~/carla-work/vggt-fisheye3r-exp/fisheye3r"))
    import torch, torch.nn.functional as F
    from inference import load_model, prepare_views
    model,cfg=load_model("vggt",os.path.expanduser("~/carla-work/vggt-fisheye3r-exp/model/vggt"),torch.device("cuda"))
    del model.model.point_head; del model.model.track_head; torch.cuda.empty_cache()
    model.dtype=torch.float32
    def direct(paths,w=392,h=224):
        views=[]
        for p in paths:
            img=Image.open(p).convert("RGB").resize((w,h),Image.BILINEAR)
            arr=np.asarray(img).astype(np.float32)/255.
            views.append({"img":torch.from_numpy(arr.transpose(2,0,1))[None].cuda(),
              "data_norm_type":["identity"],"camera_model":["OPENCV_FISHEYE"]})
        return views
    def infer(views):
        torch.cuda.synchronize(); t0=time.perf_counter()
        with torch.no_grad(): preds=model(views,memory_efficient_inference=True)
        torch.cuda.synchronize(); ms=(time.perf_counter()-t0)*1000
        raws=[]
        for pred in preds:
            d=pred["depth_along_ray"][0,:,:,0].float()
            d=F.interpolate(d[None,None],size=(TARGET_H,TARGET_W),mode="bilinear",align_corners=False)[0,0]
            raws.append(d.cpu().numpy())
        keys=sorted(preds[0].keys())
        return raws,ms,keys
    variants={}
    paths4=[os.path.join(fdir(args.frame),f"{n}.png") for n in CAMERAS]
    variants["surround4_direct392"]=infer(direct(paths4))
    variants["front1_direct392"]=infer(direct([paths4[0]]))
    tpaths=[os.path.join(fdir(i),"front.png") for i in (args.frame-8,args.frame-4,args.frame,args.frame+4)]
    raws,ms,keys=infer(direct(tpaths)); variants["front_temporal4_direct392"]=([raws[2]],ms,keys)
    off=prepare_views(paths4,cfg,torch.device("cuda"),["OPENCV_FISHEYE"]*4,(518,518))
    variants["surround4_official518"]=infer(off)
    summary={"frame":args.frame,"pred_keys":variants["surround4_direct392"][2],"variants":{}}
    panels=[]
    for tag,(raws,ms,_) in variants.items():
        names=CAMERAS[:len(raws)]
        met,scale=metrics(raws,[grounds[n] for n in names])
        met["infer_ms"]=round(ms,1); summary["variants"][tag]=met
        depths={n:raws[i]*scale for i,n in enumerate(names)}
        # 패널: 앞 카메라 깊이 + BEV
        row=np.hstack([colors["front"],colorize(depths["front"]),bev(depths,colors)])
        panels.append((tag,row))
        np.savez_compressed(os.path.join(args.out,f"{tag}.npz"),**{n:depths[n] for n in names})
    del model; torch.cuda.empty_cache()
    # DA3 대조 (같은 프레임 앞 카메라 + 4대 BEV)
    try:
        from geo_da3 import Da3Depth
        # 모델 경로는 기존 실행 기록에서 찾기
        da3=Da3Depth(os.path.expanduser("~/carla-work/da3-weights/DA3-BASE"))
        if da3:
            depths={}
            for n in CAMERAS:
                d,st=da3.fused_depth(fdir(args.frame),n); depths[n]=d
            met,_=metrics([depths[n] for n in CAMERAS],[grounds[n] for n in CAMERAS])
            summary["variants"]["da3_base"]=met
            row=np.hstack([colors["front"],colorize(depths["front"]),bev(depths,colors)])
            panels.append(("da3_base",row))
    except Exception as e:
        summary["da3_error"]=repr(e)[:500]
    # contact sheet with labels
    H=sum(r.shape[0]+28 for _,r in panels); W=panels[0][1].shape[1]
    sheet=Image.new("RGB",(W,H),(255,255,255)); dr=ImageDraw.Draw(sheet); y=0
    for tag,row in panels:
        dr.text((8,y+6),f"{tag}  rgb | front depth | bev",fill=(0,0,0)); y+=28
        sheet.paste(Image.fromarray(row),(0,y)); y+=row.shape[0]
    sheet.save(os.path.join(args.out,"contact_sheet.jpg"),quality=88)
    json.dump(summary,open(os.path.join(args.out,"summary.json"),"w"),ensure_ascii=False,indent=2)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
