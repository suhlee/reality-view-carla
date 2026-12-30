#!/usr/bin/env python3
"""서브1 clear6 영상 6개를 Desktop Commander(메인 경유 SSH)로
512KB base64 청크 전송해 워크스페이스 media/에 저장, SHA-256 대조."""
import base64, hashlib, json, os, re, subprocess, sys

MAIN = "3d5280c4-1d28-4832-b826-fbf8738a180b"
REMOTE_DIR = ("/mnt/data/suhlee/g-plan-20261227/out_g_headfeat_data/"
              "clear6_videos_feat_view")
LOCAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "media")
CHUNK = 524288
FILES = [f"{i:02d}_clear6_{n}_gt_feat_view_30s.mp4" for i, n in
         [(1, "town15_s0"), (2, "town15_s500"), (3, "town12_s100"),
          (4, "town12_s3000"), (5, "town10_s14"), (6, "town10_s44")]]

def dc(cmd):
    open("/tmp/dc-call.json", "w").write(json.dumps(
        {"command": cmd, "timeout_ms": 120000, "deviceId": MAIN}))
    r = subprocess.run(
        ["python3", os.path.expanduser(
            "~/workspace/custom-connectors/custom.desktop-commander-remote"
            "/bin/client.py"), "call-tool", "--name", "start_process",
         "--arguments-file", "/tmp/dc-call.json"],
        capture_output=True, text=True, timeout=180)
    d = json.loads(r.stdout)
    return "\n".join(c.get("text", "") for c in d.get("content", []))

def ssh(remote):
    return dc(f"ssh -o BatchMode=yes su_tesla '{remote}'")

def pull(name):
    remote = f"{REMOTE_DIR}/{name}"
    out = ssh(f"stat -c %s {remote}; sha256sum {remote}")
    size = int(re.search(r"\n(\d+)\n", out).group(1))
    sha = re.search(r"\b([0-9a-f]{64})\b", out).group(1)
    print(name, size, sha, flush=True)
    data = bytearray()
    for off in range(0, size, CHUNK):
        for attempt in range(3):
            txt = ssh(f"dd if={remote} bs={CHUNK} skip={off // CHUNK} "
                      f"count=1 2>/dev/null | base64 -w0; echo")
            lines = [ln.strip() for ln in txt.splitlines()
                     if re.fullmatch(r"[A-Za-z0-9+/=]{100,}", ln.strip())]
            if lines:
                try:
                    chunk = base64.b64decode(max(lines, key=len),
                                             validate=True)
                except Exception:
                    chunk = b""
                if len(chunk) == min(CHUNK, size - off):
                    data += chunk
                    break
            print(" retry", name, off, attempt, flush=True)
        else:
            raise RuntimeError(f"chunk failed {name} {off}")
    assert len(data) == size
    got = hashlib.sha256(bytes(data)).hexdigest()
    assert got == sha, (name, got, sha)
    os.makedirs(LOCAL_DIR, exist_ok=True)
    with open(os.path.join(LOCAL_DIR, name), "wb") as f:
        f.write(data)
    print("OK", name, size, got, flush=True)
    return {"file": name, "bytes": size, "sha256": sha}

if __name__ == "__main__":
    names = sys.argv[1:] or FILES
    res = [pull(n) for n in names]
    print(json.dumps(res, indent=1))
