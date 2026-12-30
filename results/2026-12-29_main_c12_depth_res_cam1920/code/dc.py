import json, subprocess, sys, os
DEV="3d5280c4-1d28-4832-b826-fbf8738a180b"
ARGS=os.path.expanduser("~/workspace/projects/reality-view-carla/results/2026-12-29_main_c12_depth_res_cam1920/code/args.json")
def call(name, args):
    args=dict(args); args["deviceId"]=DEV
    open(ARGS,"w").write(json.dumps(args))
    r=subprocess.run(["python3",os.path.expanduser("~/workspace/custom-connectors/custom.desktop-commander-remote/bin/client.py"),"call-tool","--name",name,"--arguments-file",ARGS],capture_output=True,text=True,timeout=900)
    out=r.stdout.strip()
    try:
        j=json.loads(out)
        txt="\n".join(c.get("text","") for c in j.get("content",[]) if c.get("type")=="text")
        print(txt)
        if r.returncode!=0: print("EXIT",r.returncode,r.stderr[:2000],file=sys.stderr)
        return txt
    except Exception:
        print(out); print(r.stderr[:2000],file=sys.stderr)
        return out
def write(path, content):
    return call("write_file", {"path": path, "content": content, "mode": "rewrite"})
if __name__=="__main__":
    cmd=sys.stdin.read() if len(sys.argv)<2 else sys.argv[1]
    timeout=float(sys.argv[2]) if len(sys.argv)>2 else 120000
    call("start_process",{"command":cmd,"timeout_ms":timeout})
