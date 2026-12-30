import base64, json, subprocess, sys
local, remote = sys.argv[1], sys.argv[2]
data = open(local, "rb").read()
b64 = base64.b64encode(data).decode()
chunks = [b64[i:i+8000] for i in range(0, len(b64), 8000)]
for i, ch in enumerate(chunks):
    redir = ">" if i == 0 else ">>"
    cmd = f"ssh -o BatchMode=yes su_tesla 'base64 -d {redir} {remote}' <<'EOF'\n{ch}\nEOF"
    args = {"command": cmd, "timeout_ms": 3000,
            "deviceId": "3d5280c4-1d28-4832-b826-fbf8738a180b"}
    open("/tmp/dc-args-t2.json", "w").write(json.dumps(args))
    r = subprocess.run(["python3", "/home/hatch/workspace/custom-connectors/custom.desktop-commander-remote/bin/client.py",
                        "call-tool", "--name", "start_process",
                        "--arguments-file", "/tmp/dc-args-t2.json"],
                       capture_output=True, text=True)
    print(i, r.returncode)
print("bytes", len(data), "chunks", len(chunks))
