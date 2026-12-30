import sys
sys.path.insert(0,'/home/hatch/workspace/projects/reality-view-carla/results/2026-12-29_main_c12_depth_res_cam1920/code')
from dc import call
cmd=open(sys.argv[1]).read()
call('start_process',{'command':cmd,'timeout_ms':int(sys.argv[2]) if len(sys.argv)>2 else 120000})
