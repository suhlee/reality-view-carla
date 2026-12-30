#!/usr/bin/env python3
import json, os
import numpy as np
from PIL import Image, ImageDraw
ROOT=os.path.expanduser('~/carla-work')
OUT=os.path.join(ROOT,'e-contrastive-media'); os.makedirs(os.path.join(OUT,'frames'),exist_ok=True)
ids="town15_clear_frame_000010,town15_clear_frame_000082,town15_clear_frame_000124,town15_clear_frame_000163,town15_clear_frame_000205,town15_clear_frame_000247,town10_rain_frame_000010,town10_rain_frame_000037,town10_rain_frame_000064,town10_rain_frame_000094,town10_rain_frame_000121,town10_rain_frame_000154,town10_clear_frame_000010,town12_clear_frame_000034,town12_cloudy_frame_000199".split(',')
sel=[ids[i] for i in (0,3,6,9,12,14)]
panels=[('GT','e-contrastive-eval15-s0/cn0.6-enc0.6','_gt.png'),('B enc0','e-depth1920-eval15-r512-g7-s0/cn0.6-enc0.0','_after.png'),('E maskgate enc0.6','e-maskgate-eval15-s0/cn0.6-enc0.6','_after.png'),('E contrastive enc0.6','e-contrastive-eval15-s0/cn0.6-enc0.6','_after.png')]
W,H=384,216; label_h=24
sheet=Image.new('RGB',(W*4,(H+label_h)*len(sel)),(20,20,20)); d=ImageDraw.Draw(sheet)
for r,pid in enumerate(sel):
 for c,(label,rel,suf) in enumerate(panels):
  im=Image.open(os.path.join(ROOT,rel,pid+suf)).convert('RGB').resize((W,H))
  sheet.paste(im,(c*W,r*(H+label_h)+label_h)); d.text((c*W+6,r*(H+label_h)+5),f'{label} | {pid}',fill=(255,255,255))
sheet.save(os.path.join(OUT,'contact_sheet.jpg'),quality=90)
# disp50 video frames GT|maskgate 1024x288
metrics=json.load(open(os.path.join(ROOT,'e-contrastive-eval-disp50-s0/cn0.6-enc0.6/metrics.json')))
for i,row in enumerate(metrics['pairs']):
 pid=row['id']; frame=Image.new('RGB',(1024,288))
 for c,suf in enumerate(('_gt.png','_after.png')):
  im=Image.open(os.path.join(ROOT,'e-contrastive-eval-disp50-s0/cn0.6-enc0.6',pid+suf)).convert('RGB').resize((512,288))
  frame.paste(im,(c*512,0))
 d=ImageDraw.Draw(frame); d.rectangle((0,0,180,22),fill=(0,0,0)); d.text((6,5),'GT | E contrastive',fill=(255,255,255))
 frame.save(os.path.join(OUT,'frames',f'f{i:03d}.png'))
print('media frames',len(metrics['pairs']),'contact',sheet.size)
