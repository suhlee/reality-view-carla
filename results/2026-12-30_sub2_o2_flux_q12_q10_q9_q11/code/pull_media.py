#!/usr/bin/env python3
"""Pull selected Q12/Q10/Q9/Q11 artifacts from main Desktop via Desktop
Commander base64 chunks; verify byte count and SHA-256 for every file."""
import base64, hashlib, json, os, re, subprocess, tempfile

DEV = "3d5280c4-1d28-4832-b826-fbf8738a180b"  # main server
CLIENT = os.path.expanduser(
    "~/workspace/custom-connectors/custom.desktop-commander-remote/bin/client.py")
SRC = "/home/suhyung/Desktop/12-30/O2_Q12_Q10_Q9_Q11"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
CHUNK = 262144
FILES = [
    ("q12_lane_loss/summary_q12.json", "summary_q12.json"),
    ("q12_lane_loss/media_q5_contact.jpg", "media/media_q12_contact.jpg"),
    ("q12_lane_loss/media_q5_video.mp4", "media/media_q12_video.mp4"),
    ("q10_seed/summary_q10.json", "summary_q10.json"),
    ("q10_seed/media_q10median4_contact.jpg", "media/media_q10median4_contact.jpg"),
    ("q10_seed/media_q10median4_video.mp4", "media/media_q10median4_video.mp4"),
    ("q9_prompt/summary_q9.json", "summary_q9.json"),
    ("q9_prompt/media_q9continuity_contact.jpg", "media/media_q9continuity_contact.jpg"),
    ("q9_prompt/media_q9continuity_video.mp4", "media/media_q9continuity_video.mp4"),
    ("q11_sd3/summary_q11.json", "summary_q11.json"),
]


def dc(command):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"command": command, "timeout_ms": 120000,
                   "deviceId": DEV}, f)
        path = f.name
    try:
        r = subprocess.run(["python3", CLIENT, "call-tool", "--name",
                            "start_process", "--arguments-file", path],
                           capture_output=True, text=True, timeout=180)
    finally:
        os.unlink(path)
    if r.returncode != 0:
        raise RuntimeError(r.stdout + r.stderr)
    d = json.loads(r.stdout)
    return "\n".join(c.get("text", "") for c in d.get("content", []))


def pull(remote_rel, local_rel):
    remote = f"{SRC}/{remote_rel}"
    meta = dc(f"stat -c %s {remote}; sha256sum {remote}")
    size = int(re.search(r"\n(\d+)\n", meta).group(1))
    sha = re.search(r"\b([0-9a-f]{64})\b", meta).group(1)
    data = bytearray()
    for off in range(0, size, CHUNK):
        want = min(CHUNK, size - off)
        for attempt in range(3):
            txt = dc("python3 -c \"import base64,sys; "
                     f"d=open('{remote}','rb').read()[{off}:{off + CHUNK}]; "
                     "sys.stdout.write(base64.b64encode(d).decode())\"")
            lines = [ln.strip() for ln in txt.splitlines()
                     if re.fullmatch(r"[A-Za-z0-9+/=]{20,}", ln.strip())]
            chunk = b""
            if lines:
                try:
                    chunk = base64.b64decode(max(lines, key=len), validate=True)
                except Exception:
                    chunk = b""
            if len(chunk) == want:
                data += chunk
                break
            print("retry", remote_rel, off, attempt, flush=True)
        else:
            raise RuntimeError(f"chunk failed {remote_rel} {off}")
    assert len(data) == size
    got = hashlib.sha256(bytes(data)).hexdigest()
    assert got == sha, (remote_rel, got, sha)
    local = os.path.join(OUT, local_rel)
    os.makedirs(os.path.dirname(local), exist_ok=True)
    with open(local, "wb") as f:
        f.write(data)
    print("PULL_OK", local_rel, size, got, flush=True)
    return {"source": remote_rel, "file": local_rel,
            "bytes": size, "sha256": got}


if __name__ == "__main__":
    results = [pull(src, dst) for src, dst in FILES]
    print(json.dumps(results, ensure_ascii=False, indent=1))
