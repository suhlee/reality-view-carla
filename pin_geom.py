"""pin8 핀홀 기하 (B/C 핀홀 공용). 좌표 x전방 y오른쪽 z위."""
import math
import numpy as np
from pin_rigs import PIN_RIGS

def pin_dirs(prefix, w, h):
    """픽셀 중심 광선 단위벡터 (h,w,3), 광축 cos (h,w), pos, forward."""
    spec = {p: (pos, pitch, yaw, fov) for p, pos, pitch, yaw, fov
            in PIN_RIGS["pin8"]}[prefix]
    pos, pitch, yaw, fov = spec
    tan_h = math.tan(math.radians(fov) / 2)
    tan_v = tan_h * h / w
    u = (np.arange(w) + 0.5) / w * 2 - 1
    v = (np.arange(h) + 0.5) / h * 2 - 1
    # 카메라 로컬: x전방, y오른쪽, z위
    local = np.stack([np.ones((h, w)),
                      np.broadcast_to(u[None, :] * tan_h, (h, w)),
                      np.broadcast_to(-v[:, None] * tan_v, (h, w))], -1)
    local = local / np.linalg.norm(local, axis=-1, keepdims=True)
    p, y = math.radians(pitch), math.radians(yaw)
    # pitch: 오른쪽(y)축 회전, pitch<0이면 전방이 아래로
    cp, sp = math.cos(p), math.sin(p)
    pitched = np.stack([cp * local[..., 0] - sp * local[..., 2],
                        local[..., 1],
                        sp * local[..., 0] + cp * local[..., 2]], -1)
    cy, sy = math.cos(y), math.sin(y)
    dirs = np.stack([cy * pitched[..., 0] - sy * pitched[..., 1],
                     sy * pitched[..., 0] + cy * pitched[..., 1],
                     pitched[..., 2]], -1)
    forward = np.array([cy * cp, sy * cp, sp])
    cos_axis = dirs @ forward
    return dirs.astype(np.float32), cos_axis.astype(np.float32), \
        np.array(pos, dtype=np.float32), forward

def depth_to_range(depth, cos_axis, mode):
    """CARLA depth -> 광선 거리. mode: ray(그대로) / planar(전방 성분)."""
    if mode == "planar":
        return depth / np.maximum(cos_axis, 0.05)
    return depth

def detect_depth_mode(frame_dirs):
    """지면 점 z~0 비율로 ray/planar 판정. (mode, scores) 반환."""
    from PIL import Image
    from da3_multiview import decode_carla_depth
    scores = {"ray": [], "planar": []}
    for fd in frame_dirs[:6]:
        for prefix, pos, pitch, yaw, fov in PIN_RIGS["pin8"]:
            depth = decode_carla_depth(np.asarray(Image.open(
                f"{fd}/{prefix}_depth.png").convert("RGB")))
            h, w = depth.shape
            dirs, cos_axis, campos, _ = pin_dirs(prefix, w, h)
            for mode in scores:
                rng = depth_to_range(depth, cos_axis, mode)
                pts = campos + dirs * rng[..., None]
                sel = (depth > 3) & (depth < 20) & (dirs[..., 2] < -0.05)
                sel &= ~((np.abs(pts[..., 0]) < 2.6)
                         & (np.abs(pts[..., 1]) < 1.2))
                if sel.sum() > 100:
                    scores[mode].append(
                        float((np.abs(pts[..., 2][sel]) < 0.2).mean()))
    avg = {k: float(np.mean(v)) if v else 0.0 for k, v in scores.items()}
    mode = max(avg, key=avg.get)
    return mode, avg
