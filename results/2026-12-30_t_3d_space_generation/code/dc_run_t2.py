import json, subprocess, sys
cmd = sys.stdin.read()
args = {"command": cmd, "timeout_ms": 3000, "deviceId": "3d5280c4-1d28-4832-b826-fbf8738a180b"}
open("/tmp/dc-args-t2.json","w").write(json.dumps(args))
r = subprocess.run(["python3", "/home/hatch/workspace/custom-connectors/custom.desktop-commander-remote/bin/client.py", "call-tool", "--name", "start_process", "--arguments-file", "/tmp/dc-args-t2.json"], capture_output=True, text=True)
print(r.stdout); print(r.stderr, file=sys.stderr)
