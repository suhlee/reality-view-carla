import base64, json, re, subprocess, sys
remote, local = sys.argv[1], sys.argv[2]
def dc(cmd):
    args = {"command": cmd, "timeout_ms": 3000,
            "deviceId": "3d5280c4-1d28-4832-b826-fbf8738a180b"}
    open("/tmp/dc-args-t2.json", "w").write(json.dumps(args))
    r = subprocess.run(["python3", "/home/hatch/workspace/custom-connectors/custom.desktop-commander-remote/bin/client.py",
                        "call-tool", "--name", "start_process",
                        "--arguments-file", "/tmp/dc-args-t2.json"],
                       capture_output=True, text=True)
    return json.loads(r.stdout)["content"][0]["text"]
text = dc(f"ssh -o BatchMode=yes su_tesla 'base64 -w0 {remote} > /tmp/fetch_t2.b64; wc -c < /tmp/fetch_t2.b64'")
size = int(re.search(r"Initial output:\n.*?(\d+)", text, re.S).group(1))
parts, off = [], 0
while off < size:
    want = min(6000, size - off)
    for attempt in range(6):
        text = dc(f"ssh -o BatchMode=yes su_tesla 'dd if=/tmp/fetch_t2.b64 bs=6000 skip={off//6000} count=1 2>/dev/null'")
        m = re.search(r"terminal\.\s+([A-Za-z0-9+/=\r\n]+)", text)
        chunk = re.sub(r"[^A-Za-z0-9+/=]", "", m.group(1)) if m else ""
        if len(chunk) == want:
            break
        print("retry", off, len(chunk), want)
    else:
        raise RuntimeError(f"chunk {off} failed")
    parts.append(chunk)
    off += 6000
data = base64.b64decode("".join(parts))
open(local, "wb").write(data)
print("wrote", local, len(data))
