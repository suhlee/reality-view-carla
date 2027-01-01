#!/usr/bin/env python3
"""Eval-only recovery for T reinforce: checkpoints exist, ffmpeg PATH failure
killed summary write after evaluate_all. No retraining."""
import copy, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t_reinforce as TR
import t_cam_sem_diag as C
import t_stage3_unet as U
import t_targetmap_camsem as TM
ROOT="/mnt/data/suhlee/t-3d-space-20261230"
prep_out=f"{ROOT}/out_cam_sem_diag_a1536_r1920"
out=f"{ROOT}/out_t_reinforce_20270101"
cfg={"data":"/mnt/data/suhlee/g-plan-20261227/b-depth-data-1080",
 "code":"/mnt/data/suhlee/g-plan-20261227/code","out":prep_out,
 "median_out":"","stage2_out":"","ffmpeg":"ffmpeg","g_img":""}
U._init(cfg); C.CFG.update(cfg)
import torch
free,total=torch.cuda.mem_get_info(); print("VRAM",free//2**20,total//2**20,round(free/total,3),flush=True)
assert free>=0.30*total
models={}
for arm,variant,mode,layer_on in TR.ARMS:
    m=TR.build_model(torch,variant,mode,layer_on).cuda()
    d=torch.load(os.path.join(out,arm+".pt"),map_location="cuda")
    m.load_state_dict(d["model"]); m.eval(); models[arm]=m
    print("loaded",arm,"hist",d.get("hist",[])[-1:] ,flush=True)
cf_r=copy.deepcopy(models["sem_completed_unc_on"]); cf_r.mode="remove"
cf_s=copy.deepcopy(models["sem_completed_unc_on"]); cf_s.mode="farshuffle"
models["sem_completed_unc_counter_remove"]=cf_r
models["sem_completed_unc_counter_farshuffle"]=cf_s
rows,agg,finals,media,coverage=C.evaluate_all(models,torch)
hb=TM.hole_boundary(finals,prep_out)
summary={"experiment":"T reinforcement semantic_completed+uncertainty (sub1)",
 "recovery":"eval-only from 1500-step checkpoints 2027-01-02; original run train+eval completed, summary lost when make_media ffmpeg not in PATH (venv ffmpeg exists); no retraining, same checkpoints/eval",
 "condition":"atlas1536 +-15m cell1.95cm render1920x1080 GT1280x720 upscaled; observed fixed rainfb primary, ego separate; semantic_completed propagated from observed diagnostic semantic only + uncertainty; FiLM non-zero init std0.05 chosen by sweep; hole/boundary separated loss; layer ON/OFF; remove/far-shuffle train arms + counterfactual; dropout0.10; nocontrast; 1500 steps bs4 crop768 seed0",
 "diagnostic_3":"BLOCKED: instance/actor-box aligned cache absent (READY_3DIAG_ALIGNED missing); semantic-only diagnostic, NOT 3-diagnostic judgement",
 "agg":agg,"media":media,"hole_boundary":hb,"coverage_sample":coverage[:3],
 "gate":"eval15 base0.7285 +0.01=0.7385, edge_ret>=0.80, disp50 no decline vs 0.6720",
 "evidence_rule":"fusion>remove AND fusion>farshuffle only"}
# summary BEFORE media (lesson)
with open(os.path.join(out,"summary_t_reinforce.json"),"w") as f:
    json.dump(summary,f,ensure_ascii=False,indent=1)
for arm in models:
    print(arm,"eval15",agg["eval15"]["arms"][arm+"_unet_fixed_rainfb"],
          "disp50",agg["disp50"]["arms"][arm+"_unet_fixed_rainfb"],media[arm],hb.get(arm),flush=True)
print("base eval15",agg["eval15"]["arms"].get("base_atlas1536_rainfb"),"disp50",agg["disp50"]["arms"].get("base_atlas1536_rainfb"),flush=True)
try:
    mf=TR.make_media(finals,prep_out,out); print("MEDIA",mf,flush=True)
except Exception as e:
    print("MEDIA_FAILED_NONFATAL",repr(e),flush=True)
print("DONE_RECOVERY",flush=True)
