import base64, hashlib, json, os, subprocess, sys
DEV="3d5280c4-1d28-4832-b826-fbf8738a180b"
CLIENT=os.path.expanduser("~/workspace/custom-connectors/custom.desktop-commander-remote/bin/client.py")
ARGS="/tmp/e_fetch_args.json"
OUT=os.path.expanduser("~/workspace/projects/reality-view-carla/results/2026-12-30_main_e_depth1920_reverify")
os.makedirs(os.path.join(OUT,"media"),exist_ok=True)

def call_tool(name,args):
    json.dump(args,open(ARGS,"w"))
    r=subprocess.run(["python3",CLIENT,"call-tool","--name",name,"--arguments-file",ARGS],capture_output=True,text=True,timeout=180)
    if r.returncode!=0:
        raise RuntimeError(f"rc={r.returncode} stdout_len={len(r.stdout)} stdout_tail={r.stdout[-1000:]} stderr={r.stderr[:2000]}")
    j=json.loads(r.stdout)
    return "\n".join(c.get("text","") for c in j.get("content",[]) if c.get("type")=="text")

def dc(cmd):
    txt=call_tool("start_process",{"command":cmd,"timeout_ms":120000,"deviceId":DEV})
    import re,time
    while ("still running" in txt or "still pending" in txt or "still executing" in txt):
        m=re.search(r'call_id="([^"]+)"',txt) or re.search(r'Remote tool call ([0-9a-f-]{36})',txt)
        if not m: break
        time.sleep(5)
        txt=call_tool("get_tool_result",{"call_id":m.group(1)})
    return txt

# create tar on main and get metadata
meta=dc("cd ~/carla-work/e-depth1920-media && tar -czf /tmp/e-depth1920-media.tar.gz summary.json contact_sheet.jpg gt_vs_e_depth1920.mp4 && stat -c %s /tmp/e-depth1920-media.tar.gz && sha256sum /tmp/e-depth1920-media.tar.gz summary.json contact_sheet.jpg gt_vs_e_depth1920.mp4")
print(meta)
lines=[x.strip() for x in meta.splitlines() if x.strip()]
size=None; tar_sha=None
for line in lines:
    if line.isdigit(): size=int(line)
    if line.endswith("e-depth1920-media.tar.gz") and len(line.split()[0])==64: tar_sha=line.split()[0]
if not size or not tar_sha: raise RuntimeError("metadata parse failed")
chunk=60000
parts=[]
for off in range(0,size,chunk):
    n=min(chunk,size-off)
    txt=dc(f"python3 -c \"import base64; d=open('/tmp/e-depth1920-media.tar.gz','rb'); d.seek({off}); print(base64.b64encode(d.read({n})).decode())\"")
    # extract longest base64-looking line
    cand=[x.strip() for x in txt.splitlines() if len(x.strip())>100 and all(c.isalnum() or c in '+/=' for c in x.strip())]
    if not cand: raise RuntimeError(f"chunk {off} parse failed: {txt[:500]}")
    b=base64.b64decode(max(cand,key=len))
    if len(b)!=n: raise RuntimeError(f"chunk {off} len {len(b)} != {n}")
    parts.append(b); print("chunk",off,n,"ok")
blob=b"".join(parts)
sha=hashlib.sha256(blob).hexdigest(); print("tar",len(blob),sha,"expected",tar_sha)
if sha!=tar_sha: raise RuntimeError("sha mismatch")
open("/tmp/e-depth1920-media.tar.gz","wb").write(blob)
subprocess.run(["tar","-xzf","/tmp/e-depth1920-media.tar.gz","-C",os.path.join(OUT,"media")],check=True)
for root,dirs,files in os.walk(os.path.join(OUT,"media")):
    for f in sorted(files):
        p=os.path.join(root,f); data=open(p,"rb").read(); print(p,len(data),hashlib.sha256(data).hexdigest())
