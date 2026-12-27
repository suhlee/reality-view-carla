import os, subprocess, glob, json
import numpy as np
from PIL import Image, ImageDraw
base = os.path.expanduser("~/carla-work")
out = os.path.join(base, "b-pin-media"); os.makedirs(out, exist_ok=True)
ids = ["town15_clear_frame_000010","town15_clear_frame_000067","town10_rain_frame_000010",
       "town10_rain_frame_000103","town10_clear_frame_000010","town12_cloudy_frame_000298"]
def agg(dirn):
    m=json.load(open(os.path.join(base,dirn,"metrics.json")))
    rows=[r["after"] for r in m["pairs"]]
    keys=["ssim_gt","psnr_gt","edge_f1_gt","hist_corr_gt","ssim_bev"]
    return {k: round(float(np.mean([r[k] for r in rows if k in r])),4) for k in keys if any(k in r for r in rows)}, len(rows)
summary={}
for name,dirn in [("union_eval15","b-pin-eval-union"),("union_disp50","b-pin-eval-union-disp50"),
                  ("controlnet_eval15","b-pin-eval-controlnet"),("controlnet_disp50","b-pin-eval-controlnet-disp50"),
                  ("adapter_eval15","b-pin-eval-adapter"),("adapter_disp50","b-pin-eval-adapter-disp50")]:
    a,n=agg(dirn); summary[name]={**a,"n":n}
print(json.dumps(summary,indent=2))
json.dump(summary,open(os.path.join(out,"union_summary.json"),"w"),indent=2)
u=summary["union_eval15"]["ssim_gt"]; c=summary["controlnet_eval15"]["ssim_gt"]; a=summary["adapter_eval15"]["ssim_gt"]
cols=[("GT","b-pin-eval-controlnet","gt"),("BEV outline","b-pin-eval-controlnet","bev"),
      (f"ControlNet {c:.4f}","b-pin-eval-controlnet","after"),
      (f"T2I-Adapter {a:.4f}","b-pin-eval-adapter","after"),
      (f"Union {u:.4f}","b-pin-eval-union","after")]
W,H,L=384,216,22
sheet=Image.new("RGB",(W*len(cols),(H+L)*len(ids)+L),(20,20,20)); d=ImageDraw.Draw(sheet)
for j,(label,_,_) in enumerate(cols): d.text((j*W+6,4),label,fill=(255,255,0))
for i,pid in enumerate(ids):
    y=L+i*(H+L); d.text((6,y+2),pid,fill=(255,255,255))
    for j,(_,dirn,kind) in enumerate(cols):
        im=Image.open(os.path.join(base,dirn,f"{pid}_{kind}.png")).convert("RGB").resize((W,H))
        sheet.paste(im,(j*W,y+L))
sheet.save(os.path.join(out,"contact_sheet_union.jpg"),quality=88)
frames=sorted(glob.glob(os.path.join(base,"b-pin-eval-union-disp50/*_after.png")))
assert len(frames)==50, len(frames)
tmp=os.path.join(out,"frames-union"); os.makedirs(tmp,exist_ok=True)
for n,f in enumerate(frames):
    gt=f.replace("_after.png","_gt.png")
    aa=Image.open(gt).convert("RGB").resize((512,288)); bb=Image.open(f).convert("RGB").resize((512,288))
    cc=Image.new("RGB",(1024,288)); cc.paste(aa,(0,0)); cc.paste(bb,(512,0))
    dd=ImageDraw.Draw(cc); dd.text((8,6),"GT",fill=(255,255,0)); dd.text((520,6),f"Union {u:.4f}",fill=(255,255,0))
    cc.save(os.path.join(tmp,f"{n:03d}.jpg"),quality=90)
subprocess.run(["ffmpeg","-y","-framerate","5","-i",os.path.join(tmp,"%03d.jpg"),
 "-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",
 os.path.join(out,"gt_vs_bpin_union.mp4")],check=True,capture_output=True)
print("media done",sheet.size)
