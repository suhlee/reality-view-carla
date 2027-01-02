# AB 재실험 96x54 layer=on

```json
{
 "probe": "AB \uc7ac\uc2e4\ud5d8 \uc2dc\uac04\u00b7\uc774\uc804\ud504\ub808\uc784+\uc774\ub3d9\uc575\ucee4 dxyz+\uc575\ucee4\ud574\uc0c1\ub3c4\ucd95",
 "layer_mode": "on",
 "anchor": "96x54",
 "steps": 2,
 "batch": 4,
 "accum": 1,
 "seed": 1,
 "conditions": {
  "cache": "pcache 768x432 \uac10\ub3c5, 1920 \ud314\ub3c4 native1920 \uac10\ub3c5 \uc544\ub2d8",
  "composite": "no_feather/no_harmonic \uad00\uce21\uace0\uc815 \uad6c\uba4d+\uacbd\uacc4\ub9cc",
  "prev": "\uc774\uc804 \ud504\ub808\uc784 base+hole \uc804\uc6a9 \uc778\ucf54\ub354, \uc2dc\uac04 \ud504\ub808\uc784\uc21c\uc11c\u00b7dt, \uc18d\ub3c4 \uce90\uc2dc \uc5c6\uc74c",
  "semantic": "\uc9c4\ub2e8 \uc804\uc6a9, \uc778\uc2a4\ud134\uc2a4\u00b7actor box BLOCKED"
 },
 "diagnostics": {
  "raw_cosine_far": 0.8946965336799622,
  "geometry_cosine_far": 0.9998636841773987,
  "semantic_cosine_far": 0.3947473168373108,
  "prev_cosine_far": 0.5324540734291077
 },
 "hist_tail": [
  {
   "step": 1,
   "loss": 3.9921681880950928,
   "hole_l1": 0.3676276206970215,
   "vram_free_mib": 70976.75,
   "dyn_mean": 0.5,
   "lifespan_mean": 0.5,
   "dxyz_abs_mean": 0.0
  }
 ],
 "arms_eval15": {
  "fusion": {
   "ssim": 0.3179837149878343,
   "hole_mae": 97.20383707682292
  },
  "all_remove": {
   "ssim": 0.30799524386723837,
   "hole_mae": 99.38290812174479
  },
  "all_shuffle": {
   "ssim": 0.318265854070584,
   "hole_mae": 97.11487070719402
  },
  "remove_prev": {
   "ssim": 0.3164331888159116,
   "hole_mae": 97.48969217936198
  },
  "shuffle_prev": {
   "ssim": 0.3179543716212114,
   "hole_mae": 97.18428395589193
  },
  "remove_time": {
   "ssim": 0.31743565102418264,
   "hole_mae": 97.2815180460612
  },
  "remove_raw": {
   "ssim": 0.3161431963245074,
   "hole_mae": 97.8224594116211
  },
  "remove_geometry": {
   "ssim": 0.31417637368043266,
   "hole_mae": 98.03818105061849
  },
  "remove_semantic": {
   "ssim": 0.3154603784283002,
   "hole_mae": 97.61712748209635
  },
  "disp50_fusion": {
   "ssim": 0.502435148358345,
   "hole_mae": 98.12816055297851
  },
  "input": {
   "ssim": 0.6972876191139221
  }
 },
 "gate": {
  "target_ssim": 0.6888,
  "fusion_ge_gate": false,
  "fusion_gt_remove": true,
  "fusion_gt_shuffle": false
 }
}
```
