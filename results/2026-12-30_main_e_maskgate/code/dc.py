import json, subprocess, sys, os
DEV="3d5280c4-1d28-4832-b826-fbf8738a180b"
def call(name,args):
 args=dict(args); args['deviceId']=DEV
 open('/tmp/dc-args.json','w').write(json.dumps(args))
 r=subprocess.run(['python3',os.path.expanduser('~/workspace/custom-connectors/custom.desktop-commander-remote/bin/client.py'),'call-tool','--name',name,'--arguments-file','/tmp/dc-args.json'],capture_output=True,text=True)
 print(r.stdout); print(r.stderr,file=sys.stderr); return r
if __name__=='__main__':
 cmd=sys.argv[1]
 if cmd=='run':
  timeout=int(sys.argv[2]) if len(sys.argv)>2 else 120000
  call('start_process',{'command':sys.stdin.read(),'timeout_ms':timeout})
 elif cmd=='write':
  call('write_file',{'path':sys.argv[2],'content':open(sys.argv[3]).read(),'mode':'rewrite'})
