#!/usr/bin/env python3
"""CARLA 1.0 공식 fisheye(rgb_fisheye) + rt_lens 검증.

Town10HD_Opt, Model3 정지, rig.yaml 4카메라 위치.
단계: 블루프린트 목록, GT, fisheye 1대(equidistant 190), fisheye 4대,
rt_lens 1대(kannala_brandt 190, spp 낮게), 가능하면 rt_lens 4대.
각 단계 tick 중앙값과 GPU 메모리 기록, 마지막 프레임 PNG 저장.
"""
import argparse, json, os, queue, subprocess, time
import carla

RIG4 = {
    "front": (2.0, 0.0, 1.5, -10, 0, 0),
    "rear": (-2.2, 0.0, 1.5, -10, 180, 0),
    "left": (0.0, -1.0, 1.5, -15, -90, 0),
    "right": (0.0, 1.0, 1.5, -15, 90, 0),
}
GT = (-8.0, 0.0, 5.0, -25, 0, 0)

def gpu():
    try:
        out = subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True,timeout=10)
        m,u = out.strip().splitlines()[0].split(",")
        return {"mem_mib": int(m), "util_pct": int(u)}
    except Exception:
        return None

def spawn_cam(world, ego, bp_id, pose, w, h, attrs):
    bp = world.get_blueprint_library().find(bp_id)
    bp.set_attribute("image_size_x", str(w)); bp.set_attribute("image_size_y", str(h))
    for k,v in attrs.items():
        bp.set_attribute(k, str(v))
    x,y,z,pitch,yaw,roll = pose
    tf = carla.Transform(carla.Location(x=x,y=y,z=z), carla.Rotation(pitch=pitch,yaw=yaw,roll=roll))
    s = world.spawn_actor(bp, tf, attach_to=ego, attachment_type=carla.AttachmentType.Rigid)
    q = queue.Queue(); s.listen(q.put)
    return s,q

def run_phase(world, ego, name, specs, out, ticks=20, warmup=3):
    sensors, queues = [], {}
    try:
        for n,(bp_id,pose,w,h,attrs) in specs.items():
            s,q = spawn_cam(world,ego,bp_id,pose,w,h,attrs); sensors.append(s); queues[n]=q
        last={}
        for _ in range(warmup):
            f=world.tick(); last={n:q.get(timeout=120) for n,q in queues.items()}
        times=[]
        for _ in range(ticks):
            t0=time.perf_counter(); f=world.tick()
            last={n:q.get(timeout=120) for n,q in queues.items()}
            times.append(time.perf_counter()-t0)
            assert all(i.frame==f for i in last.values()), "frame mismatch"
        files={}
        for n,img in last.items():
            p=os.path.join(out,f"{name}_{n}.png"); img.save_to_disk(p)
            files[n]={"file":os.path.basename(p),"width":img.width,"height":img.height,"frame":img.frame}
        ms=sorted(t*1000 for t in times)
        res={"cameras":files,"tick_ms_median":round(ms[len(ms)//2],1),
             "tick_ms_mean":round(sum(ms)/len(ms),1),"ticks":ticks,"gpu":gpu()}
        print(f"[{name}] median {res['tick_ms_median']}ms gpu {res['gpu']}",flush=True)
        return res
    finally:
        for s in sensors: s.destroy()
        try: world.tick()
        except Exception: pass

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--out",default="carla10-verify")
    ap.add_argument("--port",type=int,default=2000); args=ap.parse_args()
    os.makedirs(args.out,exist_ok=True)
    client=carla.Client("localhost",args.port); client.set_timeout(60.0)
    world=client.get_world()
    report={"map":world.get_map().name,"client_version":client.get_client_version(),
            "server_version":client.get_server_version(),"gpu_start":gpu(),"phases":{}}
    bp_lib=world.get_blueprint_library()
    report["sensor_blueprints"]=sorted(b.id for b in bp_lib.filter("sensor.*"))
    for bp_id in ("sensor.camera.rgb_fisheye","sensor.camera.rt_lens"):
        try:
            bp=bp_lib.find(bp_id)
            report[bp_id+"_attrs"]={a.id:a.as_str() for a in bp}
        except Exception as e:
            report[bp_id+"_attrs"]={"error":str(e)}
    print("sensors:",report["sensor_blueprints"],flush=True)
    original=world.get_settings(); settings=world.get_settings()
    settings.synchronous_mode=True; settings.fixed_delta_seconds=0.05
    world.apply_settings(settings)
    ego=None
    try:
        ego=world.spawn_actor(bp_lib.find("vehicle.tesla.model3"),
                              world.get_map().get_spawn_points()[0])
        ego.apply_control(carla.VehicleControl(hand_brake=True)); world.tick()
        def phase(name,specs,ticks=20):
            try: report["phases"][name]=run_phase(world,ego,name,specs,args.out,ticks=ticks)
            except Exception as e:
                report["phases"][name]={"error":f"{type(e).__name__}: {e}","gpu":gpu()}
                print(f"[{name}] ERROR {e}",flush=True)
        phase("gt",{"gt":("sensor.camera.rgb",GT,1280,720,{"fov":90})},ticks=5)
        fish={"camera_model":"equidistant","fov":190}
        phase("fisheye1",{"front":("sensor.camera.rgb_fisheye",RIG4["front"],1280,720,fish)})
        phase("fisheye4",{n:("sensor.camera.rgb_fisheye",p,1280,720,fish) for n,p in RIG4.items()})
        phase("fisheye4_gt",{**{n:("sensor.camera.rgb_fisheye",p,1280,720,fish) for n,p in RIG4.items()},
                             "gt":("sensor.camera.rgb",GT,1280,720,{"fov":90})})
        rt={"camera_model":"kannala_brandt","fov":190,"samples_per_pixel":8}
        phase("rtlens1",{"front":("sensor.camera.rt_lens",RIG4["front"],1280,720,rt)},ticks=5)
        phase("rtlens4",{n:("sensor.camera.rt_lens",p,1280,720,rt) for n,p in RIG4.items()},ticks=5)
    finally:
        if ego is not None: ego.destroy()
        try: world.apply_settings(original)
        except Exception: pass
        report["gpu_end"]=gpu()
        with open(os.path.join(args.out,"report.json"),"w") as f:
            json.dump(report,f,indent=2,ensure_ascii=False)
        print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
