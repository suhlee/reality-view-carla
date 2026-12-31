import os, json, glob
import numpy as np
from PIL import Image
base="/mnt/hdd/suhlee/o2-flux-queue-20261230/q14_semantic"
for d in ["cache","sem_cache","g_cache","frames"]:
    p=os.path.join(base,d); fs=sorted(glob.glob(p+"/*")); print(d,len(fs),fs[:3], flush=True)
    for f in fs[:2]:
        if f.endswith(".npz"):
            z=np.load(f); print(" ",os.path.basename(f),[(k,z[k].shape,str(z[k].dtype),float(np.nanmin(z[k])) if z[k].size and np.issubdtype(z[k].dtype,np.number) else None,float(np.nanmax(z[k])) if z[k].size and np.issubdtype(z[k].dtype,np.number) else None) for k in z.files], flush=True)
        elif f.lower().endswith((".png",".jpg")):
            print(" ",os.path.basename(f),Image.open(f).size, flush=True)
for ds in sorted(os.listdir(base+"/data")):
    p=os.path.join(base,"data",ds); print("data",ds,len(glob.glob(p+"/frame_*")), flush=True)
meta=json.load(open(base+"/data/town15_clear/frame_000010/meta.json")); print("meta",json.dumps(meta,indent=2)[:6000], flush=True)
for name in ["summary_q14.json","summary_q10sem.json"]:
    print(name,open(os.path.join(base,name)).read()[:6000], flush=True)
