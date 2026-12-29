#!/usr/bin/env python3
"""H안 DriveStudio PVG (Periodic Vibration Gaussians) 서브2 실험 (2026-12-29).

Lee 승인(2026-12-29 08:17 KST)으로 외부 코드 DriveStudio(MIT, e59bda4)의
PVG 단일 표현을 이식한다. 원본은 torch2.0/gsplat1.3 시절 코드라 설치된
torch2.16/gsplat1.5.3(camera_model='fisheye' 지원)에 맞춰 PVG 수식
(temporal_means/temporal_opacities/temporal smoothing, models/gaussians/
pvg.py)과 pvg.yaml 하이퍼파라미터를 그대로 옮긴 파서+학습기다.
원본 trainer/dataset(Waymo 등) 코드는 실행하지 않는다.

조건: 깊이센서 모드, 어안4 RGB1920x1080 + 깊이1920x1080(깊이만, 시맨틱
GT 금지), exact pose(meta location+pitch/yaw, roll ~0.3도 무시=N안 규약),
CARLA Model3 에고 합성, GT 후방8m·상방5m 768x432 평가.
per-scene 최적화 상한선: 런마다 따로 학습하고 평가 프레임이 학습 프레임에
포함된다(겹침 명시). 동적 객체는 PVG life-span/velocity로만 처리(별도
객체 분리 없음). 깊이 점군 초기화 + 깊이 감독 모두 사용.
"""
import argparse, json, math, os, sys, time
import numpy as np
from PIL import Image, ImageDraw

SRC = "/mnt/hdd/suhlee/n-lichtfeld-20261228/data_d1920_src"
ROOT = os.environ.get("H_ROOT", "/mnt/hdd/suhlee/h-drivestudio-20261229")
OUT = os.path.join(ROOT, os.environ.get("H_OUT", "out_retry"))
BASE_IMG = "/mnt/hdd/suhlee/o-pixel-texture-20261228/out/img"
CAMS = ["front", "rear", "left", "right"]
F1920 = 540.0 / math.radians(95.0)  # equidistant rho=f*theta, 190deg
EVAL15 = [("town15_clear", 10), ("town15_clear", 82), ("town15_clear", 124),
          ("town15_clear", 163), ("town15_clear", 205), ("town15_clear", 247),
          ("town10_rain", 10), ("town10_rain", 37), ("town10_rain", 64),
          ("town10_rain", 94), ("town10_rain", 121), ("town10_rain", 154),
          ("town10_clear", 10), ("town12_clear", 34), ("town12_cloudy", 199)]
DISP = [("town10_disp", i) for i in range(30, 80)]
VAL29 = [("town10_sunset", 10), ("town10_sunset", 88), ("town10_sunset", 148),
         ("town10_sunset", 208), ("town10_sunset", 268), ("town12_clear", 55),
         ("town12_clear", 115), ("town12_clear", 175), ("town12_clear", 235),
         ("town12_clear", 295), ("town12_cloudy", 64), ("town12_cloudy", 124),
         ("town12_cloudy", 184), ("town10_clear", 70), ("town10_clear", 130),
         ("town12_sunset", 31), ("town12_sunset", 91), ("town12_sunset", 151),
         ("town12_sunset", 298), ("town10_rain_tr", 67), ("town10_rain_tr", 127),
         ("town10_cloudy", 19), ("town10_cloudy", 79), ("town10_cloudy", 139),
         ("town10_cloudy", 199), ("town12_rain_tr", 25), ("town12_rain_tr", 85),
         ("town12_rain_tr", 145), ("town12_rain_tr", 205)]
REP = [("town15_clear", 10), ("town15_clear", 124), ("town10_rain", 64),
       ("town10_rain", 121), ("town12_clear", 34), ("town12_cloudy", 199),
       ("town10_disp", 40)]
RUNS = sorted({r for r, _ in EVAL15 + DISP + VAL29})
RIG = {"front": ((2.40, 0.0, 0.75), -10.0, 0.0),
       "rear": ((-2.40, 0.0, 0.85), -10.0, 180.0),
       "left": ((0.0, -1.0, 1.5), -15.0, -90.0),
       "right": ((0.0, 1.0, 1.5), -15.0, 90.0)}


def axes(pitch, yaw):
    p, y = math.radians(pitch), math.radians(yaw)
    f = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y),
                  math.sin(p)])
    r = np.array([-math.sin(y), math.cos(y), 0.0])
    u = np.cross(f, r)
    return f, r, u


def to_world(v):
    return np.array([v[0], -v[1], v[2]], dtype=np.float64)


def cam_pose(meta, cam, origin):
    """meta exact pose -> (C world RH, Rwc cols=[right,down,fwd] world)."""
    c = meta["cameras"][cam]
    loc, rot = c["location"], c["rotation"]
    C = to_world([loc["x"], loc["y"], loc["z"]]) - origin
    f, r, u = axes(rot["pitch"], rot["yaw"])
    Rwc = np.stack([to_world(r), to_world(-u), to_world(f)], axis=1)
    return C, Rwc


def viewmat(C, Rwc):
    v = np.eye(4)
    v[:3, :3] = Rwc.T
    v[:3, 3] = -Rwc.T @ C
    return v


def decode_depth(rgb):
    a = rgb.astype(np.float64)
    return (a[..., 0] + a[..., 1] * 256 + a[..., 2] * 256 ** 2) / \
        (256 ** 3 - 1) * 1000.0


def list_frames(run):
    d = os.path.join(SRC, run)
    return sorted(int(x.split("_")[1]) for x in os.listdir(d)
                  if x.startswith("frame_"))


def load_meta(run, idx):
    return json.load(open(os.path.join(SRC, run, f"frame_{idx:06d}",
                                       "meta.json")))


def origin_of(run):
    frames = list_frames(run)
    e = load_meta(run, frames[0])["ego_location"]
    return to_world([e["x"], e["y"], e["z"]]), frames


_RAYS = {}


def fisheye_rays(W, H):
    """equidistant local dirs in (right,down,fwd) cam frame + theta."""
    if (W, H) in _RAYS:
        return _RAYS[(W, H)]
    f_px = (H / 2) / math.radians(95.0)
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    du, dv = us - W / 2.0 + 0.5, vs - H / 2.0 + 0.5
    rho = np.hypot(du, dv)
    theta = rho / f_px
    s = np.where(rho > 1e-9, np.sin(theta) / np.maximum(rho, 1e-9), 0)
    dirs = np.stack([s * du, s * dv, np.cos(theta)], -1)
    _RAYS[(W, H)] = (dirs, theta, f_px)
    return dirs, theta, f_px


def ego_mask_local(cam, dirs, dep, valid):
    """점이 자차 상자 안이면 True (N안 make_dataset과 동일 규약)."""
    rp, rpitch, ryaw = RIG[cam]
    rf, rr, ru = axes(rpitch, ryaw)
    # dirs are (right,down,fwd) in cam frame; convert to (fwd,right,up)
    pl = np.stack([dirs[..., 2], dirs[..., 0], -dirs[..., 1]], -1) * \
        np.where(valid, dep, 0)[..., None]
    pe = np.array(rp) + pl[..., 0:1] * rf + pl[..., 1:2] * rr + \
        pl[..., 2:3] * ru
    return valid & (np.abs(pe[..., 0]) <= 2.75) & \
        (np.abs(pe[..., 1]) <= 1.20) & (pe[..., 2] >= -0.2) & \
        (pe[..., 2] <= 1.70)


def parse_check():
    rows = {}
    for run in RUNS:
        origin, frames = origin_of(run)
        m = load_meta(run, frames[0])
        fd = os.path.join(SRC, run, f"frame_{frames[0]:06d}")
        sizes = {}
        for cam in CAMS + ["gt"]:
            sizes[cam] = Image.open(os.path.join(fd, cam + ".png")).size
            if cam != "gt":
                sizes[cam + "_depth"] = Image.open(
                    os.path.join(fd, cam + "_depth.png")).size
        eval_idx = [i for r, i in EVAL15 + DISP + VAL29 if r == run]
        rows[run] = {"frames": len(frames), "first": frames[0],
                     "last": frames[-1], "sizes": sizes,
                     "semantic": m.get("semantic"), "depth": m.get("depth"),
                     "fisheye_fov": m.get("fisheye_fov"),
                     "eval_idx": eval_idx,
                     "eval_in_train": [i in frames for i in eval_idx]}
        print(run, rows[run], flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, "parse_check.json"), "w"),
              indent=1)
    return rows


# ---------------- fisheye re-render verification ----------------
def fisheye_verify(run="town15_clear", idx=10):
    import torch
    from gsplat import rasterization
    sys.path.insert(0, os.path.expanduser("~/carla-work"))
    from sdxl_lora_train import ssim_gray
    origin, _ = origin_of(run)
    meta = load_meta(run, idx)
    fd = os.path.join(SRC, run, f"frame_{idx:06d}")
    results = {}
    for cam in CAMS:
        rgb = np.asarray(Image.open(os.path.join(fd, cam + ".png"))
                         .convert("RGB"))
        dep = decode_depth(np.asarray(Image.open(
            os.path.join(fd, cam + "_depth.png")).convert("RGB")))
        H, W = dep.shape
        dirs, theta, f_px = fisheye_rays(W, H)
        valid = np.isfinite(dep) & (dep > 0.3) & (dep < 80.0) & \
            (theta <= math.radians(95))
        valid &= ~ego_mask_local(cam, dirs, dep, valid)
        sel = np.zeros_like(valid)
        sel[::2, ::2] = True
        sel &= valid
        C, Rwc = cam_pose(meta, cam, origin)
        pts_cam = dirs[sel] * dep[sel][:, None]
        pts = pts_cam @ Rwc.T + C
        cols = rgb[sel].astype(np.float32) / 255.0
        scale = np.clip(dep[sel] / f_px * 1.4, 0.01, 0.5).astype(np.float32)
        dev = "cuda"
        means = torch.tensor(pts, dtype=torch.float32, device=dev)
        quats = torch.zeros(len(pts), 4, device=dev)
        quats[:, 0] = 1
        scales = torch.tensor(np.repeat(scale[:, None], 3, 1), device=dev)
        opac = torch.full((len(pts),), 0.99, device=dev)
        colors = torch.tensor(cols, device=dev)
        vm = torch.tensor(viewmat(C, Rwc)[None], dtype=torch.float32,
                          device=dev)
        K = torch.tensor([[[f_px, 0, W / 2], [0, f_px, H / 2], [0, 0, 1]]],
                         dtype=torch.float32, device=dev)
        for model_name in ("fisheye", "pinhole"):
            with torch.no_grad():
                img, alpha, _ = rasterization(
                    means, quats, scales, opac, colors, vm, K, W, H,
                    camera_model=model_name, packed=True)
            ren = (img[0].clamp(0, 1).cpu().numpy() * 255)
            m = theta <= math.radians(95)
            al = alpha[0, ..., 0].cpu().numpy()
            s = ssim_gray(np.where(m, ren.mean(-1), 0),
                          np.where(m, rgb.mean(-1).astype(float), 0))
            mm = m & valid & (al > 0.5)
            s_masked = ssim_gray(np.where(mm, ren.mean(-1), 128),
                                 np.where(mm, rgb.mean(-1).astype(float), 128))
            cov = float((al[m] > 0.5).mean())
            results[f"{cam}_{model_name}"] = {
                "ssim": round(s, 4), "ssim_masked_valid": round(s_masked, 4),
                "cov": round(cov, 4),
                "valid_frac": round(float(valid[m].mean()), 4),
                "points": int(len(pts))}
            print(cam, model_name, results[f"{cam}_{model_name}"], flush=True)
            if model_name == "fisheye":
                Image.fromarray(ren.astype(np.uint8)).save(os.path.join(
                    OUT, f"fisheye_verify_{run}_{idx}_{cam}.jpg"), quality=88)
        del means, quats, scales, opac, colors
        torch.cuda.empty_cache()
    json.dump(results, open(os.path.join(OUT, "fisheye_verify.json"), "w"),
              indent=1)
    return results


# ---------------- PVG model ----------------
def _init_worker(args):
    run, fi, idx, cam, origin, stride, nframes = args
    meta = load_meta(run, idx)
    fd = os.path.join(SRC, run, f"frame_{idx:06d}")
    dep_full = decode_depth(np.asarray(Image.open(
        os.path.join(fd, cam + "_depth.png")).convert("RGB")))
    rgb = np.asarray(Image.open(os.path.join(fd, cam + ".png"))
                     .convert("RGB"))
    H, W = dep_full.shape
    dirs, theta, f_px = fisheye_rays(W, H)
    dep_s = dep_full[::stride, ::stride]
    dirs_s = dirs[::stride, ::stride]
    theta_s = theta[::stride, ::stride]
    valid = np.isfinite(dep_s) & (dep_s > 0.3) & (dep_s < 80.0) & \
        (theta_s <= math.radians(95))
    valid &= ~ego_mask_local(cam, dirs_s, dep_s, valid)
    C, Rwc = cam_pose(meta, cam, origin)
    pts = (dirs_s[valid] * dep_s[valid][:, None]) @ Rwc.T + C
    return (pts.astype(np.float32), rgb[::stride, ::stride][valid],
            np.full(len(pts), fi / max(nframes - 1, 1), dtype=np.float32),
            dep_s[valid].astype(np.float32))


def build_init(run, cap=350000, stride=6, seed=0, voxel=0.12):
    """깊이 점군 초기화: 전 프레임·4캠 서브샘플, 복셀 0.12m, cap."""
    from multiprocessing import Pool
    origin, frames = origin_of(run)
    rng = np.random.default_rng(seed)
    jobs = [(run, fi, idx, cam, origin, stride, len(frames))
            for fi, idx in enumerate(frames) for cam in CAMS]
    with Pool(8) as pool:
        parts = pool.map(_init_worker, jobs)
    pts = np.concatenate([x[0] for x in parts])
    cols = np.concatenate([x[1] for x in parts])
    ts = np.concatenate([x[2] for x in parts])
    deps = np.concatenate([x[3] for x in parts])
    keys = np.floor(pts / voxel).astype(np.int64)
    _, uniq = np.unique(keys, axis=0, return_index=True)
    pts, cols, ts, deps = pts[uniq], cols[uniq], ts[uniq], deps[uniq]
    if len(pts) > cap:
        pick = rng.choice(len(pts), cap, replace=False)
        pts, cols, ts, deps = pts[pick], cols[pick], ts[pick], deps[pick]
    # far shell (원본 Sky EnvLight + far_randoms 대체): 반경 70m 구면 점,
    # deps 음수로 표시해 큰 스케일·긴 life-span 부여
    n_far = 0  # v1 far shell fog occlusion 확인 후 제거 (bg 색 합성만)
    dirs_f = rng.normal(size=(n_far, 3)).astype(np.float32)
    dirs_f[:, 2] = np.abs(dirs_f[:, 2]) * 0.7 + 0.05
    dirs_f /= np.linalg.norm(dirs_f, axis=1, keepdims=True)
    center = pts.mean(0)
    far_pts = center + dirs_f * 70.0
    far_cols = np.tile(np.array([150, 180, 210], dtype=np.uint8),
                       (n_far, 1))
    pts = np.concatenate([pts, far_pts])
    cols = np.concatenate([cols, far_cols])
    ts = np.concatenate([ts, rng.random(n_far).astype(np.float32)])
    deps = np.concatenate([deps, np.full(n_far, -70.0, dtype=np.float32)])
    print(run, "init points", len(pts), "cap", cap, "stride", stride,
          "voxel", voxel, "frames", len(frames), flush=True)
    return origin, frames, pts, cols, ts, deps


class PVG:
    """DriveStudio pvg.py 수식 이식. T=0.2, time_interval=0.02 (pvg.yaml)."""

    def __init__(self, pts, cols, ts_norm, deps, num_timestamps, sh_degree=2):
        import torch
        self.torch = torch
        dev = "cuda"
        self.sh_degree = sh_degree
        self.T = 0.2
        self.time_interval = 0.02
        self.train_time_scale = self.time_interval / (1.0 /
                                                      (num_timestamps - 1))
        n = len(pts)
        self.means = torch.nn.Parameter(
            torch.tensor(pts, dtype=torch.float32, device=dev))
        scale0 = np.clip(np.abs(deps) / F1920 * 6.0, 0.02, 0.6)
        scale0 = np.where(deps < 0, 3.0, scale0).astype(np.float32)
        self.scales = torch.nn.Parameter(torch.tensor(
            np.log(np.repeat(scale0[:, None], 3, 1)), device=dev))
        q = np.zeros((n, 4), dtype=np.float32)
        q[:, 0] = 1
        self.quats = torch.nn.Parameter(torch.tensor(q, device=dev))
        self.opac = torch.nn.Parameter(
            torch.full((n, 1), -1.0, device=dev))  # sigmoid=0.27
        C0 = 0.28209479177387814
        dc = ((cols.astype(np.float32) / 255.0 - 0.5) / C0)
        k = (sh_degree + 1) ** 2
        feats = np.zeros((n, k, 3), dtype=np.float32)
        feats[:, 0] = dc
        self.feats = torch.nn.Parameter(torch.tensor(feats, device=dev))
        self.velocity = torch.nn.Parameter(
            torch.zeros(n, 3, device=dev))
        self.taus = torch.nn.Parameter(torch.tensor(
            (ts_norm * self.train_time_scale).reshape(-1, 1),
            dtype=torch.float32, device=dev))
        beta0 = np.where(deps < 0, math.log(2.0),
                         math.log(math.sqrt(0.1))).astype(np.float32)
        self.betas = torch.nn.Parameter(torch.tensor(
            beta0.reshape(-1, 1), device=dev))
        self.bg = torch.nn.Parameter(torch.tensor(
            [0.55, 0.65, 0.75], device=dev))
        self.in_smooth = False
        self.delta_t = 0.0
        self.cur_time = 0.0
        self.scale_cap = None  # 구조 변경 팔: 렌더 스케일 상한(m)

    def params(self):
        return [self.means, self.scales, self.quats, self.opac, self.feats,
                self.velocity, self.taus, self.betas, self.bg]

    def set_time(self, frame_i, num_timestamps, train=False, rng=None):
        scaled = (frame_i / max(num_timestamps - 1, 1)) * \
            self.train_time_scale
        if train and rng is not None and rng.random() < 0.5:
            bound = 1.5 * self.time_interval  # distribution_span=1.5
            self.in_smooth = True
            self.cur_time = scaled + float(rng.uniform(-bound, bound))
            self.delta_t = scaled - self.cur_time
        else:
            self.in_smooth = False
            self.cur_time = scaled
            self.delta_t = 0.0

    def temporal(self):
        torch = self.torch
        a = 2 * math.pi / self.T
        means = self.means + self.velocity * torch.sin(
            (self.cur_time - self.taus) * a) / a
        beta = torch.exp(self.betas)
        if self.in_smooth:
            rho = beta / self.T
            vel = self.velocity * torch.exp(-0.5 * rho)
            means = means + vel * self.delta_t
        opac = torch.sigmoid(self.opac) * torch.exp(
            -0.5 * (self.cur_time - self.taus) ** 2 / beta ** 2)
        return means, opac.squeeze(1)

    def render(self, C, Rwc, W, H, f_px, camera_model="fisheye",
               render_mode="RGB+ED"):
        from gsplat import rasterization
        torch = self.torch
        means, opac = self.temporal()
        vm = torch.tensor(viewmat(C, Rwc)[None], dtype=torch.float32,
                          device="cuda")
        K = torch.tensor([[[f_px, 0, W / 2], [0, f_px, H / 2], [0, 0, 1]]],
                         dtype=torch.float32, device="cuda")
        eff_scales = torch.exp(self.scales)
        if getattr(self, "scale_cap", None):
            eff_scales = eff_scales.clamp(max=self.scale_cap)
        img, alpha, info = rasterization(
            means, self.quats / self.quats.norm(dim=-1, keepdim=True),
            eff_scales, opac, self.feats, vm, K, W, H,
            sh_degree=self.sh_degree, packed=True,
            camera_model=camera_model, render_mode=render_mode,
            )
        out = img[0]
        a = alpha[0, ..., 0]
        rgb = out[..., :3] + (1 - a)[..., None] * torch.sigmoid(self.bg)
        if out.shape[-1] > 3:
            out = torch.cat([rgb, out[..., 3:]], -1)
        else:
            out = rgb
        return out, a, info


def ssim_loss(x, y):
    """가우시안 블러 SSIM 손실 (x,y: HxWx3 0..1)."""
    import torch
    import torch.nn.functional as F
    k = torch.tensor([0.01, 0.08, 0.24, 0.34, 0.24, 0.08, 0.01],
                     device=x.device)
    k = k / k.sum()
    kern = (k[:, None] * k[None, :]).expand(3, 1, 7, 7).contiguous()

    def blur(t):
        return F.conv2d(F.pad(t, (3, 3, 3, 3), mode="reflect"), kern,
                        groups=3)
    a = x.permute(2, 0, 1)[None]
    b = y.permute(2, 0, 1)[None]
    mu_a, mu_b = blur(a), blur(b)
    va = blur(a * a) - mu_a ** 2
    vb = blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / \
        ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return 1.0 - s.mean()


def load_train_image(run, idx, cam, origin, TW=960, TH=540):
    fd = os.path.join(SRC, run, f"frame_{idx:06d}")
    rgb = np.asarray(Image.open(os.path.join(fd, cam + ".png"))
                     .convert("RGB").resize((TW, TH), Image.BILINEAR))
    dep_full = decode_depth(np.asarray(Image.open(
        os.path.join(fd, cam + "_depth.png")).convert("RGB")))
    dep = np.asarray(Image.fromarray(dep_full.astype(np.float32))
                     .resize((TW, TH), Image.NEAREST))
    dirs, theta, f_px = fisheye_rays(TW, TH)
    valid = np.isfinite(dep) & (dep > 0.3) & (dep < 80.0) & \
        (theta <= math.radians(95))
    ego = ego_mask_local(cam, dirs, dep, valid)
    import cv2
    ego = cv2.dilate(ego.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    meta = load_meta(run, idx)
    C, Rwc = cam_pose(meta, cam, origin)
    return rgb, dep, valid & ~ego, C, Rwc, f_px


def build_vcam_target(run, idx, origin, cache, fi, TW=384, TH=216, stride=3):
    """같은 타임스탬프 어안4+깊이 점군을 GT 시점 가상 카메라에 투영한
    기하 렌더. GT 사진 미사용. 반환 (rgb uint8 HxWx3, mask bool)."""
    meta = load_meta(run, idx)
    Cg, Rwg = cam_pose(meta, "gt", origin)
    f_px = TW / 2.0
    img = np.zeros((TH, TW, 3), dtype=np.uint8)
    zbuf = np.full((TH, TW), 1e9, dtype=np.float64)
    dirs_full, _, _ = fisheye_rays(960, 540)
    for cam in CAMS:
        rgb, dep, valid, C, Rwc, _ = cache[(fi, cam)]
        d = dirs_full[::stride, ::stride]
        dep_s = dep[::stride, ::stride]
        val_s = valid[::stride, ::stride]
        rgb_s = rgb[::stride, ::stride]
        pts = (d[val_s] * dep_s[val_s][:, None]) @ Rwc.T + C
        cols = rgb_s[val_s]
        pc = (pts - Cg) @ Rwg
        z = pc[:, 2]
        ok = z > 0.5
        pc, cols, z = pc[ok], cols[ok], z[ok]
        u = np.round(f_px * pc[:, 0] / z + TW / 2).astype(int)
        v = np.round(f_px * pc[:, 1] / z + TH / 2).astype(int)
        ok = (u >= 0) & (u < TW) & (v >= 0) & (v < TH)
        u, v, z, cols = u[ok], v[ok], z[ok], cols[ok]
        order = np.argsort(-z)  # 먼 것부터, 가까운 것이 덮음
        u, v, z, cols = u[order], v[order], z[order], cols[order]
        img[v, u] = cols
        zbuf[v, u] = z
    mask = zbuf < 1e8
    return img, mask, Cg, Rwg


def train_run(run, iters=8000, cap=350000, seed=0, tag="", stride=6,
              voxel=0.12, densify_q=0.995, max_points=600000,
              train_w=960, train_h=540, scale_cap=None,
              reg_aniso=False, vcam_weight=0.0, vcam_interval=4,
              vcam_w=384, vcam_h=216, vcam_stride=3):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    origin, frames, pts, cols, ts, deps = build_init(
        run, cap=cap, seed=seed, stride=stride, voxel=voxel)
    init_points = len(pts)
    model = PVG(pts, cols, ts, deps, len(frames))
    model.scale_cap = scale_cap
    vcam_cache = {}
    # pvg.yaml lr (scene_radius~60 가정 scale_factor 반영: xyz lr*30)
    groups = [
        {"params": [model.means], "lr": 1.6e-4 * 30, "name": "xyz"},
        {"params": [model.feats], "lr": 0.0025, "name": "sh"},
        {"params": [model.opac], "lr": 0.005, "name": "opac"},
        {"params": [model.scales], "lr": 0.005, "name": "scale"},
        {"params": [model.quats], "lr": 0.001, "name": "rot"},
        {"params": [model.velocity], "lr": 1e-3 * 30, "name": "vel"},
        {"params": [model.taus], "lr": 8e-4, "name": "tau"},
        {"params": [model.betas], "lr": 2e-3, "name": "beta"},
        {"params": [model.bg], "lr": 0.01, "name": "bg"},
    ]
    opt = torch.optim.Adam(groups, eps=1e-15)
    from multiprocessing import Pool as _Pool
    jobs = [(run, frames[fi], cam, origin, train_w, train_h)
            for fi in range(len(frames)) for cam in CAMS]
    with _Pool(8) as _pool:
        loaded = _pool.starmap(load_train_image, jobs)
    cache = {jobs[i][:1] and (i // 4, CAMS[i % 4]): loaded[i]
             for i in range(len(jobs))}
    print(run, "preloaded", len(cache), "images", flush=True)
    losses = []
    for step in range(iters):
        fi = int(rng.integers(len(frames)))
        cam = CAMS[int(rng.integers(4))]
        key = (fi, cam)
        if key not in cache:
            cache[key] = load_train_image(run, frames[fi], cam, origin,
                                          train_w, train_h)
        rgb, dep, valid, C, Rwc, f_px = cache[key]
        model.set_time(fi, len(frames), train=True, rng=rng)
        img, alpha, info = model.render(C, Rwc, train_w, train_h, f_px)
        gt = torch.tensor(rgb, dtype=torch.float32, device="cuda") / 255.0
        mask = torch.tensor(valid, device="cuda")
        rgb_r = img[..., :3]
        dep_r = img[..., 3]
        l1 = (rgb_r - gt).abs().mean(-1)[mask].mean()
        l_ssim = ssim_loss(rgb_r, gt)
        dep_gt = torch.tensor(dep, dtype=torch.float32, device="cuda")
        inv_r = 1.0 / dep_r.clamp(min=0.3)
        inv_g = 1.0 / dep_gt.clamp(min=0.3)
        l_depth = (inv_r - inv_g).abs()[mask].mean()
        # opacity entropy (pvg.yaml w=0.05) + velocity reg (w=0.001)
        op = alpha.clamp(1e-6, 1 - 1e-6)
        l_ent = -(op * op.log() + (1 - op) * (1 - op).log()).mean()
        l_vel = (model.velocity ** 2).mean()
        # sharp shape reg (w=1, ratio>10)
        sc = torch.exp(model.scales)
        ratio = sc.amax(-1) / sc.amin(-1).clamp(min=1e-6)
        if reg_aniso:
            l_sharp = torch.clamp(ratio - 3.0, min=0).mean()
            l_opac_reg = torch.sigmoid(model.opac).mean()
            loss = 0.8 * l1 + 0.2 * l_ssim + 0.1 * l_depth + \
                0.05 * l_ent + 0.001 * l_vel + 0.1 * l_sharp + \
                0.02 * l_opac_reg
        else:
            l_sharp = torch.clamp(ratio - 10.0, min=0).mean()
            loss = 0.8 * l1 + 0.2 * l_ssim + 0.1 * l_depth + \
                0.05 * l_ent + 0.001 * l_vel + 0.01 * l_sharp
        if vcam_weight > 0 and step % vcam_interval == vcam_interval - 1:
            if fi not in vcam_cache:
                vcam_cache[fi] = build_vcam_target(
                    run, frames[fi], origin, cache, fi,
                    TW=vcam_w, TH=vcam_h, stride=vcam_stride)
            vimg, vmask, Cg, Rwg = vcam_cache[fi]
            model.set_time(fi, len(frames), train=False)
            vren, _, _ = model.render(Cg, Rwg, vcam_w, vcam_h,
                                      vcam_w / 2.0,
                                      camera_model="pinhole",
                                      render_mode="RGB+ED")
            vgt = torch.tensor(vimg, dtype=torch.float32,
                               device="cuda") / 255.0
            vm_ = torch.tensor(vmask, device="cuda")
            l_vcam = (vren[..., :3] - vgt).abs().mean(-1)[vm_].mean()
            loss = loss + vcam_weight * l_vcam
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # means grad norm for densify decision (absgrad 대용)
        if step % 500 == 499 and 1000 <= step < iters - 1000:
            with torch.no_grad():
                g = model.means.grad
                gn = g.norm(dim=-1) if g is not None else None
        opt.step()
        # lr decay xyz/tau (lr_final 비율)
        if step in (iters // 2, 3 * iters // 4):
            for g_ in opt.param_groups:
                g_["lr"] *= 0.35
        if step % 500 == 0 or step == iters - 1:
            rec = {"step": step, "loss": round(float(loss), 4),
                   "l1": round(float(l1), 4),
                   "ssim_loss": round(float(l_ssim), 4),
                   "depth": round(float(l_depth), 4),
                   "alpha_cov": round(float((alpha > 0.5).float().mean()), 4),
                   "points": int(len(model.means)),
                   "sec": round(time.time() - t0, 1)}
            losses.append(rec)
            print(run, rec, flush=True)
        # densify: split high-grad large, dup high-grad small (간소화)
        if step % 1000 == 999 and 1000 <= step < iters - 1500 and \
                len(model.means) < max_points:
            densify(model, opt, rng, densify_q)
    ckpt = os.path.join(OUT, f"ckpt_{run}{tag}.pt")
    torch.save({"run": run, "frames": frames, "origin": origin,
                "iters": iters, "losses": losses, "init_points": init_points,
                "final_points": int(len(model.means)),
                "config": {"cap": cap, "stride": stride, "voxel": voxel,
                           "densify_q": densify_q,
                           "max_points": max_points,
                           "train_w": train_w, "train_h": train_h,
                           "scale_cap": scale_cap,
                           "reg_aniso": reg_aniso,
                           "vcam_weight": vcam_weight,
                           "vcam_interval": vcam_interval,
                           "vcam_w": vcam_w, "vcam_h": vcam_h,
                           "vcam_stride": vcam_stride},
                "state": {k: getattr(model, k).detach().cpu()
                          for k in ("means", "scales", "quats", "opac",
                                    "feats", "velocity", "taus", "betas",
                                    "bg")},
                "train_sec": time.time() - t0}, ckpt)
    print(run, "saved", ckpt, "sec", round(time.time() - t0, 1), flush=True)
    return ckpt


def densify(model, opt, rng, q=0.995):
    import torch
    with torch.no_grad():
        g = model.means.grad
        if g is None:
            return
        gn = g.norm(dim=-1)
        thresh = torch.quantile(gn.float(), q)
        cand = gn > thresh
        sc = torch.exp(model.scales).amax(-1)
        splits = cand & (sc > 0.15)
        dups = cand & (sc <= 0.15)
        n_new = int(splits.sum()) * 2 + int(dups.sum())
        if n_new == 0 or n_new > 60000:
            print("densify skip", n_new, flush=True)
            return
        print(f"densify split {int(splits.sum())} dup {int(dups.sum())}",
              flush=True)
        # cull very transparent
        keep = torch.sigmoid(model.opac.squeeze(1)) > 0.003
        idx_keep = torch.nonzero(keep).squeeze(1)
        split_idx = torch.nonzero(splits & keep).squeeze(1)
        dup_idx = torch.nonzero(dups & keep).squeeze(1)
        new_idx = torch.cat([idx_keep, split_idx.repeat_interleave(2),
                             dup_idx])
        # shrink split originals+copies
        shrink = torch.ones(len(new_idx), device="cuda")
        shrink[len(idx_keep):len(idx_keep) + 2 * len(split_idx)] = 1 / 1.6
        jitter = torch.zeros(len(new_idx), 3, device="cuda")
        if len(split_idx):
            s = torch.exp(model.scales[split_idx]).repeat_interleave(2, 0)
            jitter[len(idx_keep):len(idx_keep) + 2 * len(split_idx)] = \
                torch.randn_like(s) * s * 0.5
        for name in ("means", "scales", "quats", "opac", "feats",
                     "velocity", "taus", "betas"):
            p = getattr(model, name)
            new = p.detach()[new_idx].clone()
            if name == "means":
                new = new + jitter
            if name == "scales":
                new = new + torch.log(shrink)[:, None]
            setattr(model, name, torch.nn.Parameter(new))
        # rebuild optimizer (momentum reset, 기록)
        lrs = [g["lr"] for g in opt.param_groups]
        groups = [{"params": [p], "lr": lr} for p, lr in
                  zip(model.params(), lrs)]
        opt.param_groups.clear()
        opt.state.clear()
        for g in groups:
            opt.add_param_group(g)


def load_model(run, tag=""):
    import torch
    ck = torch.load(os.path.join(OUT, f"ckpt_{run}{tag}.pt"),
                    map_location="cuda", weights_only=False)
    frames = ck["frames"]
    st = ck["state"]
    n = len(st["means"])
    model = PVG.__new__(PVG)
    model.torch = torch
    model.sh_degree = 2
    model.T = 0.2
    model.time_interval = 0.02
    model.train_time_scale = 0.02 / (1.0 / (len(frames) - 1))
    for k, v in st.items():
        setattr(model, k, torch.nn.Parameter(v.cuda()))
    model.in_smooth = False
    model.delta_t = 0.0
    model.cur_time = 0.0
    model.scale_cap = ck.get("config", {}).get("scale_cap")
    return model, frames, ck["origin"], ck


def apply_ego(img):
    sys.path.insert(0, os.path.expanduser("~/carla-work"))
    os.environ.setdefault("G_ROOT", "/mnt/hdd/suhlee/o-mesh-fill-20261228")
    sys.path.insert(0, "/mnt/hdd/suhlee/o-mesh-boundary-20261228/code")
    from geo_depth_o_boundary_color import apply_ego as ae
    return ae(img)


def render_gt(model, frames, origin, run, idx):
    import torch
    meta = load_meta(run, idx)
    C, Rwc = cam_pose(meta, "gt", origin)
    fi = frames.index(idx) if idx in frames else \
        min(range(len(frames)), key=lambda i: abs(frames[i] - idx))
    model.set_time(fi, len(frames), train=False)
    with torch.no_grad():
        img, alpha, _ = model.render(C, Rwc, 768, 432, 384.0,
                                     camera_model="pinhole",
                                     render_mode="RGB+ED")
    raw = (img[..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    cov = float((alpha.cpu().numpy() > 0.5).mean())
    return raw, cov, fi


def evaluate(tag="", runs=None):
    sys.path.insert(0, os.path.expanduser("~/carla-work"))
    from sdxl_lora_train import image_metrics
    img_dir = os.path.join(OUT, "img" + tag)
    os.makedirs(img_dir, exist_ok=True)
    rows = []
    t0 = time.time()
    render_secs = []
    for run in (runs or RUNS):
        model, frames, origin, ck = load_model(run, tag)
        idxs = sorted({i for r, i in EVAL15 + DISP + VAL29 if r == run})
        print(run, "points", len(model.means), "eval", idxs, flush=True)
        for idx in idxs:
            ts = time.time()
            raw, cov, fi = render_gt(model, frames, origin, run, idx)
            render_secs.append(time.time() - ts)
            final = apply_ego(raw)
            gt = np.asarray(Image.open(os.path.join(
                SRC, run, f"frame_{idx:06d}", "gt.png")).convert("RGB")
                .resize((768, 432), Image.LANCZOS))
            pid = f"{run}_frame_{idx:06d}"
            Image.fromarray(final).save(os.path.join(img_dir, pid + "_h.png"))
            Image.fromarray(raw).save(os.path.join(img_dir, pid + "_h_raw.png"))
            Image.fromarray(gt).save(os.path.join(img_dir, pid + "_gt.png"))
            bp = os.path.join(BASE_IMG, pid + "_pixtex_trilinear.png")
            base = np.asarray(Image.open(bp).convert("RGB")) \
                if os.path.exists(bp) else None
            m = image_metrics(final, gt, gt)
            mb = image_metrics(base, gt, gt) if base is not None else None
            row = {"pid": pid, "run": run, "index": idx, "frame_i": fi,
                   "in_train": idx in frames, "ssim": m["ssim_gt"],
                   "psnr": m["psnr_gt"], "edge": m["edge_f1_gt"],
                   "cov": round(cov, 4),
                   "base_ssim": mb["ssim_gt"] if mb else None,
                   "base_edge": mb["edge_f1_gt"] if mb else None}
            rows.append(row)
            print(pid, row, flush=True)
        del model
        import torch
        torch.cuda.empty_cache()

    def agg(sel):
        r = [x for x in rows if sel(x)]
        if not r:
            return None
        b = [x for x in r if x["base_ssim"] is not None]
        return {"n": len(r),
                "ssim": round(float(np.mean([x["ssim"] for x in r])), 4),
                "psnr": round(float(np.mean([x["psnr"] for x in r])), 3),
                "edge": round(float(np.mean([x["edge"] for x in r])), 4),
                "cov": round(float(np.mean([x["cov"] for x in r])), 4),
                "base_ssim": round(float(np.mean(
                    [x["base_ssim"] for x in b])), 4) if b else None,
                "base_edge": round(float(np.mean(
                    [x["base_edge"] for x in b])), 4) if b else None,
                "base_n": len(b)}
    summary = {
        "eval15": agg(lambda x: (x["run"], x["index"]) in set(EVAL15)),
        "clear9": agg(lambda x: (x["run"], x["index"]) in set(EVAL15)
                      and "rain" not in x["run"]),
        "rain6": agg(lambda x: (x["run"], x["index"]) in set(EVAL15)
                     and "rain" in x["run"]),
        "disp50": agg(lambda x: (x["run"], x["index"]) in set(DISP)),
        "val29": agg(lambda x: (x["run"], x["index"]) in set(VAL29)),
    }
    # background motion: disp50, ego 제외 (하단 중앙 자차 영역 제외 마스크)
    def motion(imgs):
        mask = np.ones((432, 768), bool)
        mask[250:, 220:550] = False  # ego body approx
        diffs = [np.abs(imgs[i + 1].astype(float) - imgs[i].astype(float))
                 [mask].mean() for i in range(len(imgs) - 1)]
        first_last = np.abs(imgs[-1].astype(float) -
                            imgs[0].astype(float))[mask].mean()
        return float(np.mean(diffs)), float(first_last)
    gt_imgs, h_imgs, base_imgs = [], [], []
    for run, idx in DISP:
        pid = f"{run}_frame_{idx:06d}"
        gt_imgs.append(np.asarray(Image.open(os.path.join(
            img_dir, pid + "_gt.png"))))
        h_imgs.append(np.asarray(Image.open(os.path.join(
            img_dir, pid + "_h.png"))))
        bp = os.path.join(BASE_IMG, pid + "_pixtex_trilinear.png")
        if os.path.exists(bp):
            base_imgs.append(np.asarray(Image.open(bp).convert("RGB")))
    gm = motion(gt_imgs)
    hm = motion(h_imgs)
    bm = motion(base_imgs) if len(base_imgs) == len(gt_imgs) else None
    motion_res = {"gt_frame_diff": round(gm[0], 3),
                  "h_frame_diff": round(hm[0], 3),
                  "h_frame_diff_ratio": round(hm[0] / gm[0], 4),
                  "gt_first_last": round(gm[1], 3),
                  "h_first_last": round(hm[1], 3),
                  "h_first_last_ratio": round(hm[1] / gm[1], 4),
                  "base_frame_diff_ratio": round(bm[0] / gm[0], 4)
                  if bm else None,
                  "base_first_last_ratio": round(bm[1] / gm[1], 4)
                  if bm else None}
    out = {"summary": summary, "motion_disp50": motion_res, "rows": rows,
           "render_sec_mean": round(float(np.mean(render_secs)), 4),
           "eval_sec": round(time.time() - t0, 1)}
    json.dump(out, open(os.path.join(OUT, "summary" + tag + ".json"), "w"),
              indent=1)
    print(json.dumps(summary, indent=1))
    print(json.dumps(motion_res, indent=1))
    return out


def media(tag="", label="H PVG"):
    import subprocess
    img_dir = os.path.join(OUT, "img" + tag)
    tiles = []
    for run, idx in REP:
        pid = f"{run}_frame_{idx:06d}"
        gt = np.asarray(Image.open(os.path.join(img_dir, pid + "_gt.png")))
        bp = os.path.join(BASE_IMG, pid + "_pixtex_trilinear.png")
        base = np.asarray(Image.open(bp).convert("RGB")) \
            if os.path.exists(bp) else gt
        h = np.asarray(Image.open(os.path.join(img_dir, pid + "_h.png")))
        cells = []
        for im, name in ((gt, "GT"), (base, "O trilinear"), (h, label)):
            small = np.asarray(Image.fromarray(im).resize(
                (512, 288), Image.LANCZOS))
            pil = Image.fromarray(small)
            dr = ImageDraw.Draw(pil)
            dr.rectangle([0, 0, 340, 18], fill=(0, 0, 0))
            dr.text((4, 4), f"{pid} {name}", fill=(255, 255, 0))
            cells.append(np.asarray(pil))
        tiles.append(np.hstack(cells))
    contact = os.path.join(OUT, "contact_gt_base_h" + tag + ".jpg")
    Image.fromarray(np.vstack(tiles)).save(contact, quality=88)
    print("contact", contact)
    # video GT|H 1024x288
    frames_dir = os.path.join(OUT, "video_frames" + tag)
    os.makedirs(frames_dir, exist_ok=True)
    for n, (run, idx) in enumerate(DISP):
        pid = f"{run}_frame_{idx:06d}"
        gt = np.asarray(Image.open(os.path.join(img_dir, pid + "_gt.png"))
                        .resize((512, 288), Image.LANCZOS))
        h = np.asarray(Image.open(os.path.join(img_dir, pid + "_h.png"))
                       .resize((512, 288), Image.LANCZOS))
        canvas = np.hstack([gt, h])
        pil = Image.fromarray(canvas)
        dr = ImageDraw.Draw(pil)
        dr.rectangle([0, 0, 300, 18], fill=(0, 0, 0))
        dr.text((4, 4), f"GT | {label} {pid}", fill=(255, 255, 0))
        pil.save(os.path.join(frames_dir, f"{n:04d}.png"))
    video = os.path.join(OUT, "gt_vs_h" + tag + ".mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(frames_dir, "%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "10",
                    "-movflags", "+faststart", video], check=True,
                   capture_output=True)
    print("video", video)
    return contact, video


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["parse", "verify", "smoke", "train",
                                    "eval", "media", "all"])
    ap.add_argument("--run", default=None)
    ap.add_argument("--iters", type=int, default=8000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--runs", default=None, help="comma-separated run names")
    ap.add_argument("--cap", type=int, default=350000)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--voxel", type=float, default=0.12)
    ap.add_argument("--densify-q", type=float, default=0.995)
    ap.add_argument("--max-points", type=int, default=600000)
    ap.add_argument("--train-w", type=int, default=960)
    ap.add_argument("--train-h", type=int, default=540)
    ap.add_argument("--label", default="H PVG")
    ap.add_argument("--scale-cap", type=float, default=None)
    ap.add_argument("--reg-aniso", action="store_true")
    ap.add_argument("--vcam-weight", type=float, default=0.0)
    ap.add_argument("--vcam-interval", type=int, default=4)
    ap.add_argument("--vcam-w", type=int, default=384)
    ap.add_argument("--vcam-h", type=int, default=216)
    ap.add_argument("--vcam-stride", type=int, default=3)
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.cmd == "parse":
        parse_check()
    elif a.cmd == "verify":
        fisheye_verify()
    elif a.cmd == "smoke":
        train_run(a.run or "town10_disp", iters=600, cap=200000,
                  tag="_smoke")
        model, frames, origin, ck = load_model(a.run or "town10_disp",
                                               "_smoke")
        raw, cov, fi = render_gt(model, frames, origin,
                                 a.run or "town10_disp", 40)
        Image.fromarray(apply_ego(raw)).save(
            os.path.join(OUT, "smoke_gt_view.jpg"), quality=88)
        print("SMOKE cov", cov, "points", len(model.means))
    elif a.cmd == "train":
        runs = [a.run] if a.run else (a.runs.split(",") if a.runs else RUNS)
        for r in runs:
            ckpt = os.path.join(OUT, f"ckpt_{r}{a.tag}.pt")
            if a.skip_existing and os.path.exists(ckpt):
                print(r, "skip existing", ckpt, flush=True)
                continue
            train_run(r, iters=a.iters, tag=a.tag, cap=a.cap,
                      stride=a.stride, voxel=a.voxel,
                      densify_q=a.densify_q, max_points=a.max_points,
                      train_w=a.train_w, train_h=a.train_h,
                      scale_cap=a.scale_cap, reg_aniso=a.reg_aniso,
                      vcam_weight=a.vcam_weight,
                      vcam_interval=a.vcam_interval, vcam_w=a.vcam_w,
                      vcam_h=a.vcam_h, vcam_stride=a.vcam_stride)
    elif a.cmd == "eval":
        evaluate(a.tag, runs=a.runs.split(",") if a.runs else None)
    elif a.cmd == "media":
        media(a.tag, label=a.label)
    elif a.cmd == "all":
        parse_check()
        fisheye_verify()
        for r in RUNS:
            train_run(r, iters=a.iters, tag=a.tag)
        evaluate(a.tag)
        media(a.tag)
