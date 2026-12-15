#!/usr/bin/env python3
import json, os, queue, subprocess, time
import carla
RIG4={"front":(2.0,0.0,1.5,-10,0,0),"rear":(-2.2,0.0,1.5,-10,180,0),
"left":(0.0,-1.0,1.5,-15,-90,0),"right":(0.0,1.0,1.5,-15,90,0)}
def gpu():
    try:
        o=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True,timeout=10)
        m,u=o.strip().splitlines()[0].split(","); return {"mem_mib":int(m),"util_pct":int(u)}
    except Exception: return None
def phase(world,ego,name,specs,out,ticks=30,warmup=10):
    sensors,queues=[],[]
    queues={}
    try:
        for n,(bp_id,pose,w,h,attrs) in specs.items():
            bp=world.get_blueprint_library().find(bp_id)
            bp.set_attribute("image_size_x",str(w)); bp.set_attribute("image_size_y",str(h))
            for k,v in attrs.items(): bp.set_attribute(k,str(v))
            x,y,z,pitch,yaw,roll=pose
            s=world.spawn_actor(bp,carla.Transform(carla.Location(x=x,y=y,z=z),carla.Rotation(pitch=pitch,yaw=yaw,roll=roll)),attach_to=ego,attachment_type=carla.AttachmentType.Rigid)
            q=queue.Queue(); s.listen(q.put); sensors.append(s); queues[n]=q
        for _ in range(warmup):
            world.tick(); [q.get(timeout=120) for q in queues.values()]
        times=[]; last={}
        for _ in range(ticks):
            t0=time.perf_counter(); f=world.tick()
            last={n:q.get(timeout=120) for n,q in queues.items()}
            times.append(time.perf_counter()-t0)
        for n,img in last.items(): img.save_to_disk(os.path.join(out,f"{name}_{n}.png"))
        ms=sorted(t*1000 for t in times)
        r={"tick_ms_median":round(ms[len(ms)//2],1),"tick_ms_mean":round(sum(ms)/len(ms),1),
           "tick_ms_p90":round(ms[int(len(ms)*0.9)],1),"gpu":gpu()}
        print(name,r,flush=True); return r
    finally:
        for s in sensors: s.destroy()
        try: world.tick()
        except Exception: pass
def main():
    out="carla10-verify2"; os.makedirs(out,exist_ok=True)
    client=carla.Client("localhost",2000); client.set_timeout(60)
    world=client.get_world()
    rep={"map":world.get_map().name,"available_maps":client.get_available_maps(),
         "client_version":client.get_client_version(),"server_version":client.get_server_version(),
         "gpu_start":gpu(),"phases":{}}
    print("maps",rep["available_maps"],flush=True)
    orig=world.get_settings(); st=world.get_settings()
    st.synchronous_mode=True; st.fixed_delta_seconds=0.05; world.apply_settings(st)
    ego=world.spawn_actor(world.get_blueprint_library().find("vehicle.tesla.model3"),
                          world.get_map().get_spawn_points()[0])
    ego.apply_control(carla.VehicleControl(hand_brake=True)); world.tick()
    fish={"camera_model":"equidistant","fov":190,"face_size":512}
    try:
        for name,specs in [
            ("gt",{"gt":("sensor.camera.rgb",(-8.0,0.0,5.0,-25,0,0),1280,720,{"fov":90})}),
            ("fisheye1",{"front":("sensor.camera.rgb_fisheye",RIG4["front"],1280,720,fish)}),
            ("fisheye4_720p_a",{n:("sensor.camera.rgb_fisheye",p,1280,720,fish) for n,p in RIG4.items()}),
            ("fisheye4_720p_b",{n:("sensor.camera.rgb_fisheye",p,1280,720,fish) for n,p in RIG4.items()}),
            ("fisheye4_480p",{n:("sensor.camera.rgb_fisheye",p,854,480,fish) for n,p in RIG4.items()}),
            ("rgb4_720p",{n:("sensor.camera.rgb",p,1280,720,{"fov":90}) for n,p in RIG4.items()}),
        ]:
            try: rep["phases"][name]=phase(world,ego,name,specs,out)
            except Exception as e:
                rep["phases"][name]={"error":f"{type(e).__name__}: {e}","gpu":gpu()}
                print(name,"ERROR",e,flush=True)
    finally:
        ego.destroy()
        try: world.apply_settings(orig)
        except Exception: pass
        rep["gpu_end"]=gpu()
        json.dump(rep,open(os.path.join(out,"report.json"),"w"),indent=2,ensure_ascii=False)
        print(json.dumps(rep,indent=2,ensure_ascii=False))
if __name__=="__main__": main()
