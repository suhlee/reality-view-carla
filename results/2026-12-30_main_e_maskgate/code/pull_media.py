import base64, json, os, re, subprocess, sys
DEV="3d5280c4-1d28-4832-b826-fbf8738a180b"
CLIENT=os.path.expanduser('~/workspace/custom-connectors/custom.desktop-commander-remote/bin/client.py')
def run(cmd):
 open('/tmp/dc-args.json','w').write(json.dumps({'command':cmd,'timeout_ms':60000,'deviceId':DEV}))
 r=subprocess.run(['python3',CLIENT,'call-tool','--name','start_process','--arguments-file','/tmp/dc-args.json'],capture_output=True,text=True)
 d=json.loads(r.stdout); txt=d['content'][0]['text']
 # extract between Initial output and success marker
 txt=txt.split('Initial output:\n',1)[1]
 m=re.search(r'[A-Za-z0-9+/=]{100,}',txt)
 return m.group(0) if m else txt.strip().splitlines()[0].strip()
def pull(remote,local):
 size=int(run(f"stat -c %s {remote}"))
 chunks=[]; off=0; step=30000
 while off<size:
  b64=run(f"python3 -c \"import base64,sys; d=open('{remote}','rb').read()[{off}:{off+step}]; sys.stdout.write(base64.b64encode(d).decode())\"")
  chunks.append(base64.b64decode(b64)); off+=step; print(local,off,'/',size)
 os.makedirs(os.path.dirname(local),exist_ok=True)
 open(local,'wb').write(b''.join(chunks))
base=os.path.expanduser('~/workspace/projects/reality-view-carla/results/2026-12-30_main_e_maskgate')
pull('/home/suhyung/carla-work/e-maskgate-media/contact_sheet.jpg',base+'/media/contact_sheet.jpg')
pull('/home/suhyung/carla-work/e-maskgate-media/gt_vs_e_maskgate.mp4',base+'/media/gt_vs_e_maskgate.mp4')
pull('/home/suhyung/carla-work/e-maskgate-media/summary.json',base+'/media/summary.json')
pull('/home/suhyung/carla-work/e_depth1920_maskgate_cond.py',base+'/code/e_depth1920_maskgate_cond.py')
pull('/home/suhyung/carla-work/run_e_maskgate.sh',base+'/code/run_e_maskgate.sh')
pull('/home/suhyung/carla-work/e_maskgate_media.py',base+'/code/e_maskgate_media.py')
