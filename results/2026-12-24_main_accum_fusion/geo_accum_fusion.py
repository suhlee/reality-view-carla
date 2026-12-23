#!/usr/bin/env python3
"""메인: MapAnything 누적0.8초 + DA3/MapAnything 깊이 융합 평가.
기존 헤드 재사용(재학습 없음), town10_day 50프레임 자차분리.
팔: map_cur/map_a08, da3_cur/da3_a08, fusion_mean/fusion_anchor (+a08),
융합은 DA3헤드·Map헤드 둘 다."""
import argparse, json, os, statistics, subprocess, sys, time
import numpy as np
from PIL import Image
ROOT=os.path.expanduser("~/carla-work"); sys.path.insert(0,ROOT)
_cu=os.path.join(ROOT,"venv-da3/lib/python3.12/site-packages/nvidia/cu13")
if "CUDA_HOME" not in os.environ and os.path.isdir(_cu): os.environ["CUDA_HOME"]=_cu
from geo_flicker import label_frame
from geo_gaussian_ceiling import INDICES,KEYS,evaluate_sequence,render_gt_view
from geo_nosem import warmup_splat_kernel,points_from_depths_gpu,EGO_HALF,GROUND_Z_MAX,VOXEL
from geo_3dgs_render import build_gaussians
from geo_ego_separated import filter_ego_points
from geo_gaussian_head import features as base_features
import geo_gaussian_head2 as head2
from geo_sidecar_rescue import sidecar_diag
from geo_video import _load_gt,_load_meta
from geo_dynamic_components import EVAL_RUN
from geo_cand_offset_expand import CandHead,make_gs,sample_dino
from geo_depth_unfold_models import UnfoldNet,fuse_frame,frame_points,META
from geo_depth_boundary import VARIANTS,depth_for_variant
from geo_depth_boundary_retrain import geom_features_gpu
from geo_reproject import ego_matrix
CAMS=("front","rear","left","right")
def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--out",required=True); a=ap.parse_args()
 os.makedirs(a.out,exist_ok=True)
 import torch, torch.nn.functional as F
 print("warmup",warmup_splat_kernel(),flush=True)
 from geo_sdxl_combo import make_depth_src
 class A: da3_model=os.path.expanduser("~/carla-work/da3-weights/DA3-BASE"); model="da3"; lora_file=""
 da3=make_depth_src("da3",A())
 dino=head2.DinoFeaturizer(os.path.expanduser("~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth")); assert dino.ok
 dino.fit_pca_from_runs("geo-nosem-data/town15_clear",list(range(0,501,25)))
 needed=sorted({k+o for k in KEYS for o in (0,-4,-8,-12,-16) if k+o>=0})
 print("needed",needed,flush=True)
 mapd={}; da3d={}
 for idx in needed:
  fd=os.path.join(ROOT,EVAL_RUN,f"frame_{idx:06d}")
  dt,rt,_=depth_for_variant(da3,torch,fd,VARIANTS["post_snap_far"])
  da3d[idx]=(dt.cpu().numpy().astype(np.float32),rt.cpu().numpy())
  print("da3 depth",idx,da3d[idx][0].shape,flush=True)
 del da3; torch.cuda.empty_cache()
 net=UnfoldNet("mapanything")
 cache=os.path.expanduser("~/carla-work/geo-mapanything-head-out2/fused-cache")
 for idx in needed:
  cp=os.path.join(cache,f"geo-night-ped-data_town10_day_{idx:06d}.npz")
  if os.path.exists(cp):
   z=np.load(cp); fused={c:{"depth":z[c+"_d"].astype(np.float32),"conf":z[c+"_c"].astype(np.float32),"rgb":z[c+"_r"]} for c in CAMS}
  else:
   fused,_=fuse_frame(net,EVAL_RUN,idx,"all16","rays_pose")
  mapd[idx]=fused; print("map depth",idx,flush=True)
 del net; torch.cuda.empty_cache()
 def pts_map(idx):
  return frame_points(mapd[idx],0.65)
 def pts_da3(idx):
  d,r=da3d[idx]; p,c=points_from_depths_gpu(torch.tensor(d,device="cuda"),torch.tensor(r,device="cuda"))
  p,c=filter_ego_points(p,c); return p.cpu().numpy().astype(np.float32),np.clip(c.cpu().numpy(),0,255).astype(np.uint8)
 def pts_fusion(idx,mode):
  # 카메라별 깊이 융합 후 DA3 rgb로 점 생성
  d_da3,rgb=da3d[idx]; fused=mapd[idx]
  confs=np.concatenate([fused[c]["conf"].ravel() for c in CAMS]); fin=confs[np.isfinite(confs)&(confs>-1e8)]
  thr=np.quantile(fin,0.35)
  out=np.zeros_like(d_da3)
  for i,c in enumerate(CAMS):
   dm=fused[c]["depth"]; cm=fused[c]["conf"]; dd=d_da3[i]
   if dm.shape!=dd.shape: dm=np.asarray(Image.fromarray(dm).resize((dd.shape[1],dd.shape[0]))); cm=np.asarray(Image.fromarray(cm).resize((dd.shape[1],dd.shape[0])))
   valid=np.isfinite(dm)&(dm>0.3)&(dm<80)&(cm>=thr)&np.isfinite(dd)&(dd>0)
   if mode=="mean":
    out[i]=dd; out[i][valid]=np.exp(0.5*np.log(dd[valid])+0.5*np.log(dm[valid]))
   else: # anchor: Map 유효하면 Map, 아니면 DA3
    out[i]=dd; out[i][valid]=dm[valid]
  p,c=points_from_depths_gpu(torch.tensor(out,device="cuda"),torch.tensor(rgb,device="cuda"))
  p,c=filter_ego_points(p,c); return p.cpu().numpy().astype(np.float32),np.clip(c.cpu().numpy(),0,255).astype(np.uint8)
 SOURCES={"map":pts_map,"da3":pts_da3,"fmean":lambda i:pts_fusion(i,"mean"),"fanchor":lambda i:pts_fusion(i,"anchor")}
 pcache={}
 def get_pts(src,idx):
  if (src,idx) not in pcache: pcache[(src,idx)]=SOURCES[src](idx)
  return pcache[(src,idx)]
 def accum_pts(src,idx):
  cur_p,cur_c=get_pts(src,idx)
  pts=[torch.tensor(cur_p,device="cuda")]; cols=[torch.tensor(cur_c,device="cuda")]
  cell=torch.clamp(torch.floor(pts[0]/VOXEL).long()+256,0,511)
  lo=torch.clamp(cell.amin(0)-1,0,511); hi=torch.clamp(cell.amax(0)+1,0,511); dims=(hi-lo+1).tolist()
  grid=torch.zeros(dims,dtype=torch.bool,device="cuda"); q=cell-lo; grid[q[:,0],q[:,1],q[:,2]]=True
  dil=F.max_pool3d(grid.float()[None,None],3,stride=1,padding=1)[0,0]>0
  r_to,t_to=ego_matrix(META[idx])
  for off in (-4,-8,-12,-16):
   j=idx+off
   if j<0: continue
   p,c=get_pts(src,j); p=torch.tensor(p,device="cuda"); c=torch.tensor(c,device="cuda")
   r_from,t_from=ego_matrix(META[j])
   mat=torch.tensor((r_from.T@r_to).astype(np.float32),device="cuda"); offset=torch.tensor(((t_from-t_to)@r_to).astype(np.float32),device="cuda")
   p=p@mat+offset
   ego=~((p[:,0].abs()<EGO_HALF[0]+0.25)&(p[:,1].abs()<EGO_HALF[1]+0.25)&(p[:,2]<EGO_HALF[2]))
   cell=torch.clamp(torch.floor(p/VOXEL).long()+256,0,511); inside=((cell>=lo)&(cell<=hi)).all(1)
   hit=torch.zeros(len(p),dtype=torch.bool,device="cuda"); qq=cell[inside]-lo; hit[inside]=dil[qq[:,0],qq[:,1],qq[:,2]]
   keep=ego&((p[:,2]<GROUND_Z_MAX)|hit); pts.append(p[keep]); cols.append(c[keep])
  return torch.cat(pts).cpu().numpy().astype(np.float32),torch.cat(cols).cpu().numpy().astype(np.uint8)
 def make_item(src,idx,accum):
  p,c=accum_pts(src,idx) if accum else get_pts(src,idx)
  g=build_gaussians(p,np.clip(c,0,255).astype(np.uint8),scale_mode="iso_dist",opacity=0.15,dist_coef=0.009,max_gaussians=1500000)
  maps=dino.patch_maps(EVAL_RUN,idx)
  return {"run":EVAL_RUN,"index":idx,"g":g,"gt":_load_gt(ROOT,EVAL_RUN,idx),
   "base":base_features(g["means"],g["colors"]*255,g["scales"]),"geom":geom_features_gpu(torch,g["means"]),
   "dino_fixed":sample_dino(dino,maps,g["means"],mirror=False),
   "cand":np.zeros(len(g["means"]),bool),"oracle":np.zeros(len(g["means"]),bool)}
 def load_head(path):
  h=CandHead(torch,32); h.net.load_state_dict(torch.load(path,map_location="cuda")); h.net.eval(); return h
 heads={"maphead":load_head(os.path.expanduser("~/carla-work/geo-mapanything-head-out2/head_conf65_amp25.pt")),
        "da3head":load_head(os.path.expanduser("~/carla-work/depth-boundary-retrain-out/head_post_snap_far.pt"))}
 gts=[_load_gt(ROOT,EVAL_RUN,i) for i in INDICES]; metas=[_load_meta(ROOT,EVAL_RUN,i) for i in INDICES]
 summary={"variants":{},"refs":{"da3_best":0.6041,"da3_snap":0.6061,"map_head":0.6019}}; images={}
 def save():
  json.dump(summary,open(os.path.join(a.out,"summary.json"),"w"),ensure_ascii=False,indent=2)
 def evaluate(name,src,accum,headname):
  renders=[];ms=[]
  for idx in KEYS:
   item=make_item(src,idx,accum); t1=time.perf_counter()
   spec={"flag":"none","amp":(0.25,0.25),"reg":(0.03,0.03)}
   gs,feat,cand=make_gs(item,spec,torch)
   with torch.no_grad(): heads[headname].apply(gs,feat,cand,0.25,0.25)
   renders.append(render_gt_view(gs,torch)); ms.append((time.perf_counter()-t1)*1000)
   del gs,feat,cand,item; torch.cuda.empty_cache()
  m,imgs=evaluate_sequence(name,renders,gts,metas,ms); m["sidecar"]=sidecar_diag(imgs,gts)
  m["render_median_ms"]=round(statistics.median(ms),1)
  summary["variants"][name]=m; images[name]=imgs; save()
  print("eval",name,m["ssim_mean"],"edge",m["edge_f1_key"],"cov",m["coverage_mean"],"side",m["sidecar"]["mae"],flush=True)
 for name,src,acc,hn in [("map_cur","map",False,"maphead"),("map_a08","map",True,"maphead"),
   ("da3_cur","da3",False,"da3head"),("da3_a08","da3",True,"da3head"),
   ("fmean_da3head","fmean",False,"da3head"),("fmean_maphead","fmean",False,"maphead"),
   ("fanchor_da3head","fanchor",False,"da3head"),("fanchor_maphead","fanchor",False,"maphead"),
   ("fmean_a08_da3head","fmean",True,"da3head"),("fanchor_a08_da3head","fanchor",True,"da3head")]:
  evaluate(name,src,acc,hn)
 mid=len(INDICES)//2; rows=[]
 for name,imgs in images.items():
  m=summary["variants"][name]
  rows.append(label_frame(gts[mid],imgs[mid],f"main accum-fusion {name} SSIM {m['ssim_mean']} edge {m['edge_f1']} cov {m['coverage_mean']}",smoothing="ego_separated"))
 Image.fromarray(np.vstack(rows)).save(os.path.join(a.out,"compare_frame25.jpg"),quality=88)
 ranked=sorted(images,key=lambda n:-summary["variants"][n]["ssim_mean"])
 for name in ranked[:2]:
  seg=os.path.join(a.out,f"frames_{name}"); os.makedirs(seg,exist_ok=True)
  for n,(img,gt) in enumerate(zip(images[name],gts)):
   Image.fromarray(label_frame(gt,img,f"main accum-fusion {name} frame {INDICES[n]}",smoothing="ego_separated")).save(os.path.join(seg,f"frame_{n:04d}.png"))
  subprocess.run(["ffmpeg","-y","-framerate","10","-i",os.path.join(seg,"frame_%04d.png"),"-c:v","libx264","-pix_fmt","yuv420p","-crf","18",os.path.join(a.out,f"gt_vs_{name}.mp4")],check=True,capture_output=True)
 print("DONE",ranked,flush=True)
if __name__=="__main__": main()
