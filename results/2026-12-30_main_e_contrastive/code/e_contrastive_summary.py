#!/usr/bin/env python3
import json, os
import numpy as np
from PIL import Image
ROOT=os.path.expanduser('~/carla-work')
OUT=os.path.join(ROOT,'e-contrastive-media'); os.makedirs(OUT,exist_ok=True)
def agg(rel):
    return json.load(open(os.path.join(ROOT,rel,'metrics.json')))['agg']
def motion(rel):
    m=json.load(open(os.path.join(ROOT,rel,'metrics.json')))
    gt=[]; after=[]
    for row in m['pairs']:
        pid=row['id']
        gt.append(np.asarray(Image.open(os.path.join(ROOT,rel,pid+'_gt.png')).convert('RGB'),dtype=np.float32))
        after.append(np.asarray(Image.open(os.path.join(ROOT,rel,pid+'_after.png')).convert('RGB'),dtype=np.float32))
    gt=np.stack(gt); after=np.stack(after)
    return {
        'frame_diff_ratio_gt': round(float(np.abs(np.diff(after,axis=0)).mean()/np.abs(np.diff(gt,axis=0)).mean()),4),
        'first_last_ratio_gt': round(float(np.abs(after[-1]-after[0]).mean()/np.abs(gt[-1]-gt[0]).mean()),4),
    }
summary={
 'B_enc0_s0':agg('e-depth1920-eval15-r512-g7-s0/cn0.6-enc0.0'),
 'B_enc0_s1':agg('e-depth1920-eval15-r512-g7-s1/cn0.6-enc0.0'),
 'mask_enc06_s0':agg('e-maskgate-eval15-s0/cn0.6-enc0.6'),
 'mask_enc06_s1':agg('e-maskgate-eval15-s1/cn0.6-enc0.6'),
 'contrastive_enc03_s0':agg('e-contrastive-eval15-s0/cn0.6-enc0.3'),
 'contrastive_enc06_s0':agg('e-contrastive-eval15-s0/cn0.6-enc0.6'),
 'contrastive_enc10_s0':agg('e-contrastive-eval15-s0/cn0.6-enc1.0'),
 'contrastive_enc06_s1':agg('e-contrastive-eval15-s1/cn0.6-enc0.6'),
 'contrastive_shuffle_s0':agg('e-contrastive-eval15-shuffle-s0/cn0.6-enc0.6'),
 'B_disp50':agg('e-depth1920-eval-disp50-r512-g7-s0/cn0.6-enc0.0'),
 'mask_disp50':agg('e-maskgate-eval-disp50-s0/cn0.6-enc0.6'),
 'contrastive_disp50':agg('e-contrastive-eval-disp50-s0/cn0.6-enc0.6'),
 'B_disp50_motion':motion('e-depth1920-eval-disp50-r512-g7-s0/cn0.6-enc0.0'),
 'mask_disp50_motion':motion('e-maskgate-eval-disp50-s0/cn0.6-enc0.6'),
 'contrastive_disp50_motion':motion('e-contrastive-eval-disp50-s0/cn0.6-enc0.6'),
 'train':json.load(open(os.path.join(ROOT,'e-contrastive-train/train_summary.json'))),
}
for prefix,keys in [('B_enc0_avg',('B_enc0_s0','B_enc0_s1')),('mask_enc06_avg',('mask_enc06_s0','mask_enc06_s1')),('contrastive_enc06_avg',('contrastive_enc06_s0','contrastive_enc06_s1'))]:
    summary[prefix]={k:round(float(np.mean([summary[x][k] for x in keys])),4) for k in summary[keys[0]] if isinstance(summary[keys[0]][k],(int,float))}
with open(os.path.join(OUT,'summary.json'),'w') as f: json.dump(summary,f,ensure_ascii=False,indent=2)
print(json.dumps(summary,ensure_ascii=False,indent=2))
