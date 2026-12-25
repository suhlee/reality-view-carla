#!/usr/bin/env python3
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser("~/carla-work/nurec-prep"))
import render_gt as R
ap=argparse.ArgumentParser(); ap.add_argument("--ply",required=True); ap.add_argument("--tag",required=True)
a=ap.parse_args(); ply=sorted(glob.glob(os.path.expanduser(a.ply)))[0]
means,quats,scales,opac,colors=R.load_ply(ply)
def stats(x): return {"mean":float(np.mean(x)),"median":float(np.median(x)),"p10":float(np.percentile(x,10)),"p90":float(np.percentile(x,90))}
print(json.dumps({"tag":a.tag,"ply":ply,"n":int(len(means)),"opacity":stats(opac),
 "scale_median_axis":float(np.median(scales)),"scale_max_axis_median":float(np.median(scales.max(axis=1))),
 "scale":stats(scales.max(axis=1))},indent=1))
