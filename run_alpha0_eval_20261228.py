import sys, os
sys.path.insert(0, os.path.join(os.environ.get("G_ROOT","/mnt/data/suhlee/g-plan-20261227"),"code"))
import geo_depth_g_depth1920 as D
specs={
 "body":{"head":"body","n":0},
 "cand960_s0_scale08":{"head":"cand960_s0","n":4,"scale":0.8},
 "cand960_s0_scale090":{"head":"cand960_s0","n":4,"scale":0.9},
 "alpha0_s0_scale08":{"head":"alpha0_s0","n":4,"scale":0.8},
 "alpha0_s0_scale090":{"head":"alpha0_s0","n":4,"scale":0.9},
 "depth1920_s0_scale08":{"head":"depth1920_s0","n":4,"scale":0.8},
 "depth1920_s0_scale090":{"head":"depth1920_s0","n":4,"scale":0.9},
 "depth1920_alpha0_s0":{"head":"depth1920_alpha0_s0","n":4},
 "depth1920_alpha0_s0_scale090":{"head":"depth1920_alpha0_s0","n":4,"scale":0.9},
 "depth1920_alpha0_s0_scale08":{"head":"depth1920_alpha0_s0","n":4,"scale":0.8},
}
D.stage_eval([0], tag="eval_alpha0_s0", specs=specs)
