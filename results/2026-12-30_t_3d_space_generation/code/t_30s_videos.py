#!/usr/bin/env python3
"""T안 30초 영상 4개 (2026-12-30 Lee 지시).

서브1 clear6_town15_s0 맑음 연속 300프레임(10fps=30초, stride3 수집이라
실시간 45초 구간을 30초로 재생하는 기존 관례)으로:
 1) GT | 오라클 상한(atlas768_oracle: 현재 관측 고정+미관측 정답 색 주입, 진단)
 2) GT | FLUX 최고 팔(2단계 대표15 최고 cur_s07_blend25; 맑음/표시 최고
    accum_conf_s07_fixed_near10도 함께 생성해 SSIM만 비교 보고)
 3) 오라클 시점변경: 중간 프레임 장면 고정, 눈이 자차 주위 360도 궤도 30초
 4) FLUX 시점변경: 같은 궤도, FLUX 완성 아틀라스
조건: 어안4 RGB1920+깊이1920(깊이만, 시맨틱 GT 금지; 오라클만 정답 진단),
Model3 자차, 기본 시점 뒤8m·위5m, 768x432 평가/렌더, 영상 1024x288
H.264 yuv420p 10fps faststart. 메시 격자는 깊이1920 stride2(=2단계
깊이960 stride1과 같은 격자), 지면점은 stride2.
체크포인트 재개 가능, 삭제 없음. VRAM 가드 여유<6,144MiB면 자기 중단.
"""
import argparse, json, math, os, shutil, subprocess, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # t_stage1의 "" 기본값보다 먼저
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
import cv2
import t_stage1 as S
import t_stage2_flux as T2

RUN = "clear6_town15_s0"
RES = 768
CFG = {}
_GROUND_CACHE = {}


def _init(cfg):
    CFG.update(cfg)
    S.CFG.update(cfg)
    T2.CFG.update(cfg)
    cv2.setNumThreads(1)


def ground_cached(idx, min_depth):
    if idx not in _GROUND_CACHE:
        if len(_GROUND_CACHE) > 40:
            _GROUND_CACHE.pop(next(iter(_GROUND_CACHE)))
        _GROUND_CACHE[idx] = S.ground_points(RUN, idx, min_depth=min_depth)
    return _GROUND_CACHE[idx]


def rel_points(pts_cols_w, rel):
    p, col, w = pts_cols_w
    Rrel, trel = rel
    p = p @ Rrel.T + trel
    keep = (np.abs(p[:, 0]) <= S.ATLAS_HALF) & (np.abs(p[:, 1]) <= S.ATLAS_HALF) \
        & (p[:, 2] >= -0.6) & (p[:, 2] <= 0.5)
    return p[keep], col[keep], w[keep]


def prep_one(idx, save_mesh=False):
    pid = f"{RUN}_frame_{idx:06d}"
    path = os.path.join(CFG["out"], "prep", pid + ".npz")
    if os.path.isfile(path) and not save_mesh:
        return pid
    t0 = time.perf_counter()
    rain = S.rain_detect(RUN, idx)
    spec = dict(stride=2, cut=0.05 if not rain else 0.01, accum=0,
                min_depth=2.0 if not rain else 5.0)
    verts, tris, uvs, tri_cam, textures = S.build_mesh_uv(RUN, idx, spec)
    if save_mesh:
        np.savez_compressed(
            os.path.join(CFG["out"], "orbit_mesh.npz"),
            verts=verts, tris=tris, uvs=uvs, tri_cam=tri_cam,
            textures=np.stack(textures), idx=idx)
    frag = S.FragRenderer().fragments(verts, tris, uvs)
    raw, hole = S.pixtex_raw(frag, uvs, tri_cam, textures)
    base = S.harmonic_fill(raw, hole)
    gx, gy, gvalid = S.ground_hole_map(hole)
    cur = ground_cached(idx, spec["min_depth"])
    R_cur, t_cur = S.pose(RUN, idx)
    past = []
    for pi in S.past_indices(RUN, idx, 8):
        R_p, t_p = S.pose(RUN, pi)
        rel = (R_cur.T @ R_p, R_cur.T @ (t_p - t_cur))
        past.append(rel_points(ground_cached(pi, spec["min_depth"]), rel))
    col_c, obs_c, _, cnt_c = S.build_atlas([cur], RES)
    col_a, obs_a, _, cnt_a = S.build_atlas([cur] + past, RES)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path, base=base, hole=hole, gvalid=gvalid,
        gx=gx.astype(np.float32), gy=gy.astype(np.float32),
        col_c=col_c, obs_c=obs_c, cnt_c=cnt_c,
        col_a=col_a, obs_a=obs_a, cnt_a=cnt_a,
        rain=np.bool_(rain), sec=np.float32(time.perf_counter() - t0))
    print("prep", pid, "rain" if rain else "clear",
          round(time.perf_counter() - t0, 1), "s", flush=True)
    return pid


def prep_block(block):
    orbit_idx, idxs = block
    return [prep_one(i, save_mesh=(i == orbit_idx)) for i in idxs]


def oracle_atlas(prep, gt):
    """atlas768_oracle과 같은 채움. 화면 밖 셀 조화 채움만 빠른 근사로
    대체(샘플링되는 셀은 정답 주입 셀과 동일)."""
    color, obs = prep["col_c"], prep["obs_c"]
    ora, fill_frac, rest_frac = S.atlas_oracle(color, obs, gt) \
        if False else (None, None, None)
    # atlas_oracle의 rest 조화(768 CG)가 프레임당 수 초라, inframe 채움만
    # 동일하게 재현하고 rest는 fast harmonic으로 메운다.
    res = RES
    cell = 2 * S.ATLAS_HALF / res
    xs = -S.ATLAS_HALF + (np.arange(res) + 0.5) * cell
    X, Y = np.meshgrid(xs, xs)
    eye = np.array([-8.0, 0.0, 5.0])
    p = math.radians(-25.0)
    f = np.array([math.cos(p), 0.0, math.sin(p)])
    rvec = np.array([0.0, 1.0, 0.0])
    u = np.cross(f, rvec)
    d = np.stack([X - eye[0], Y - eye[1], -eye[2] * np.ones_like(X)], -1)
    dep = d @ f
    pu = 384.0 + 384.0 * (d @ rvec) / np.maximum(dep, 1e-6)
    pv = 216.0 - 384.0 * (d @ u) / np.maximum(dep, 1e-6)
    inframe = (dep > 0.5) & (pu >= 0) & (pu < 768) & (pv >= 0) & (pv < 432)
    sampled = cv2.remap(gt, pu.astype(np.float32), pv.astype(np.float32),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    out = T2.fast_atlas_harmonic(color, obs)
    fill = (~obs) & inframe
    out[fill] = sampled[fill].astype(np.float32)
    out[obs] = color[obs]
    return np.clip(out, 0, 255)


def flux_atlas(prep, arm, gen):
    comp = T2.composite_atlas(prep, arm, gen)
    if arm == "flux_cur_s07":
        return comp["blend25"], None
    return comp["fixed"], "near10"


def final_frame(prep, atlas, near10=False):
    gvalid = prep["gvalid"]
    if near10:
        gvalid = gvalid & (np.hypot(prep["gx"], prep["gy"]) <= 10.0)
    img = S.apply_atlas(prep["base"], atlas, prep["gx"], prep["gy"], gvalid)
    return T2.apply_ego_fast(img)


def save_pair(gt, img, label, path):
    pair = np.hstack([
        S.label(np.asarray(Image.fromarray(gt).resize((512, 288))), "GT"),
        S.label(np.asarray(Image.fromarray(img).resize((512, 288))), label)])
    Image.fromarray(pair).save(path)


def encode(frame_dir, out_mp4, ffmpeg):
    subprocess.run([ffmpeg, "-y", "-framerate", "10", "-i",
                    os.path.join(frame_dir, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", out_mp4],
                   check=True, capture_output=True)


# ---------- 시점변경(궤도) ----------
class OrbitRenderer(S.FragRenderer):
    def __init__(self, eye, target):
        super().__init__()
        self.eye = np.asarray(eye, float)
        f = np.asarray(target, float) - self.eye
        self.f = f / np.linalg.norm(f)
        rvec = np.array([-self.f[1], self.f[0], 0.0])
        self.rvec = rvec / max(np.linalg.norm(rvec), 1e-9)
        self.u = np.cross(self.f, self.rvec)


def frag_depth(renderer, verts, tris, frag):
    d = verts - renderer.eye
    depth = d @ renderer.f
    tri_d = depth[frag["t_kept"]]  # t_kept는 삼각형 정점 인덱스 Nx3
    inv = 1.0 / np.maximum(tri_d, 1e-6)
    return 1.0 / np.maximum((frag["pw"].numpy() * inv).sum(1), 1e-9)


def ground_map(renderer, hole):
    px, py = np.meshgrid(np.arange(768), np.arange(432))
    a = (px + 0.5 - 384.0) / 384.0
    b = (216.0 - (py + 0.5)) / 384.0
    dirs = renderer.f[None, None, :] + a[..., None] * renderer.rvec \
        + b[..., None] * renderer.u
    dz = dirs[..., 2]
    t = np.where(dz < -1e-6, -renderer.eye[2] / np.where(dz < -1e-6, dz, -1),
                 np.inf)
    gx = renderer.eye[0] + t * dirs[..., 0]
    gy = renderer.eye[1] + t * dirs[..., 1]
    valid = hole & np.isfinite(t) & (np.abs(gx) <= S.ATLAS_HALF) \
        & (np.abs(gy) <= S.ATLAS_HALF)
    return gx, gy, valid


def fast_fill(img, hole):
    """남은 구멍 다중스케일 채움(궤도 영상용 근사)."""
    out = img.astype(np.float32)
    w = (~hole).astype(np.float32)
    for s in (96, 192, 384):
        num = cv2.resize(out * w[..., None], (s, s * 432 // 768),
                         interpolation=cv2.INTER_AREA)
        den = cv2.resize(w, (s, s * 432 // 768),
                         interpolation=cv2.INTER_AREA)
        small = num / np.maximum(den[..., None], 1e-6)
        up = cv2.resize(small, (768, 432), interpolation=cv2.INTER_LINEAR)
        m = hole & (cv2.resize(den, (768, 432),
                               interpolation=cv2.INTER_LINEAR) > 0.02)
        out[m] = up[m]
        w = w + m.astype(np.float32)
        hole = hole & ~m
        if not hole.any():
            break
    return np.clip(out, 0, 255).astype(np.uint8)


_EGO = None


def ego_parts():
    global _EGO
    if _EGO is None:
        sys.path.insert(0, CFG["code"])
        import geo_ego_extracted as E
        parts = E.get_parts()
        Vs, Fs, Cs, Ns, off = [], [], [], [], 0
        for verts, faces, vcol, alpha, ss, sp, normals, mat in parts:
            Vs.append(verts); Fs.append(faces + off)
            Cs.append(vcol); Ns.append(normals)
            off += len(verts)
        _EGO = (np.concatenate(Vs).astype(np.float32),
                np.concatenate(Fs), np.concatenate(Cs).astype(np.float32),
                np.concatenate(Ns).astype(np.float32))
    return _EGO


def orbit_frame(job):
    n, total, atlas_o_path, atlas_f_path = job
    out_o = os.path.join(CFG["out"], "frames_orbit_oracle", f"{n:03d}.png")
    out_f = os.path.join(CFG["out"], "frames_orbit_flux", f"{n:03d}.png")
    if os.path.isfile(out_o) and os.path.isfile(out_f):
        return n
    mesh = np.load(os.path.join(CFG["out"], "orbit_mesh.npz"))
    verts, tris, uvs = mesh["verts"], mesh["tris"], mesh["uvs"]
    tri_cam, textures = mesh["tri_cam"], list(mesh["textures"])
    ang = math.radians(180.0 + 360.0 * n / total)
    height = 5.0 + 2.0 * math.sin(2 * math.pi * n / total)
    eye = np.array([8.0 * math.cos(ang), 8.0 * math.sin(ang), height])
    renderer = OrbitRenderer(eye, (0.0, 0.0, 0.8))
    frag = renderer.fragments(verts, tris, uvs)
    raw, hole = S.pixtex_raw(frag, uvs, tri_cam, textures)
    scene_depth = np.full(432 * 768, np.inf)
    scene_depth[frag["pix"].numpy()] = frag_depth(renderer, verts, tris, frag)
    gx, gy, gvalid = ground_map(renderer, hole)
    gdepth = ((np.stack([gx, gy, np.zeros_like(gx)], -1) - eye)
              @ renderer.f).reshape(-1)
    scene_depth = np.minimum(
        scene_depth, np.where(gvalid.reshape(-1), gdepth, np.inf))
    # 자차(Model3 추출 메시, 궤도 시점 래스터; 음영은 근사)
    ev, ef, ec, en = ego_parts()
    sun = np.array([0.5, 0.3, 0.8]); sun = sun / np.linalg.norm(sun)
    light = 0.46 + 0.62 * np.clip(en @ sun, 0, 1) \
        + 0.10 * np.clip(en[:, 2], 0, 1)
    ecol = np.clip(ec * light[:, None], 0, 255)
    efrag = renderer.fragments(ev, ef, np.zeros((len(ev), 2), np.float32))
    epix = efrag["pix"].numpy()
    edepth = frag_depth(renderer, ev, ef, efrag)
    tri_c = ecol[efrag["t_kept"]]
    ecolor = (efrag["pw"].numpy()[..., None] * tri_c).sum(1)
    evis = edepth < scene_depth[epix]
    for atlas_path, out_path, label in (
            (atlas_o_path, out_o, "ORACLE orbit"),
            (atlas_f_path, out_f, "FLUX orbit")):
        atlas = np.load(atlas_path)
        img = S.apply_atlas(raw, atlas, gx, gy, gvalid)
        rest = hole & ~gvalid
        if rest.any():
            img = fast_fill(img, rest)
        flat = img.reshape(-1, 3)
        flat[epix[evis]] = np.clip(ecolor[evis], 0, 255).astype(np.uint8)
        img = flat.reshape(432, 768, 3)
        deg = int(round(math.degrees(ang) % 360))
        pair = np.hstack([
            S.label(np.asarray(Image.fromarray(img).resize((512, 288))),
                    f"{label} eye{deg}deg h{height:.1f}m"),
            S.label(np.asarray(Image.fromarray(
                np.clip(atlas, 0, 255).astype(np.uint8)).resize((512, 288))),
                "atlas top-down")])
        Image.fromarray(pair).save(out_path)
    if n % 30 == 0:
        print("orbit", n, flush=True)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ffmpeg", default="")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    cfg = {"data": os.path.abspath(args.data),
           "code": os.path.abspath(args.code),
           "out": os.path.abspath(args.out), "ffmpeg": args.ffmpeg,
           "g_img": ""}
    _init(cfg)
    os.makedirs(cfg["out"], exist_ok=True)
    # ego 오버레이 캐시 재사용(2단계 산출물)
    src_overlay = os.path.join(os.path.dirname(cfg["out"]),
                               "out_stage2", "ego_overlay.npz")
    dst_overlay = os.path.join(cfg["out"], "ego_overlay.npz")
    if os.path.isfile(src_overlay) and not os.path.isfile(dst_overlay):
        shutil.copyfile(src_overlay, dst_overlay)
    inds = sorted(int(x.split("_")[1]) for x in
                  os.listdir(os.path.join(cfg["data"], RUN))
                  if x.startswith("frame_"))
    frames = inds[10:310]
    assert len(frames) == 300, len(frames)
    orbit_idx = frames[150]
    print("run", RUN, "frames", frames[0], frames[-1], "orbit", orbit_idx,
          flush=True)
    t0 = time.time()
    blocks = []
    per = math.ceil(len(frames) / args.workers)
    for i in range(0, len(frames), per):
        blocks.append((orbit_idx, frames[i:i + per]))
    import multiprocessing as mp
    with mp.Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool:
        pool.map(prep_block, blocks)
    print("prep done", round(time.time() - t0, 1), "s", flush=True)
    preps = {}
    for idx in frames:
        pid = f"{RUN}_frame_{idx:06d}"
        preps[pid] = dict(np.load(os.path.join(cfg["out"], "prep",
                                               pid + ".npz")))
    # FLUX 생성 2팔
    arms = ["flux_cur_s07", "flux_accum_conf_s07"]
    if os.environ.get("SKIP_ACCUM") == "1":
        arms = ["flux_cur_s07"]  # jk 우선 점유로 보조 팔 생성 중단 시
    gen_dir = os.path.join(cfg["out"], "gen")
    os.makedirs(gen_dir, exist_ok=True)
    missing = [(i, a) for i in frames for a in arms
               if not os.path.isfile(os.path.join(
                   gen_dir, f"{RUN}_frame_{i:06d}_{a}.png"))]
    if missing:
        import torch
        from diffusers import FluxInpaintPipeline
        free, total = torch.cuda.mem_get_info()
        print("VRAM free MiB", free // 2**20, "total", total // 2**20,
              flush=True)
        if free < 6144 * 1024 * 1024:
            raise RuntimeError("VRAM guard at start")
        pipe = FluxInpaintPipeline.from_pretrained(
            "unsloth/FLUX.1-schnell", torch_dtype=torch.bfloat16).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        print("pipe loaded", round(time.time() - t0, 1), "s", flush=True)
        T2.ARMS = arms
        jobs = [(RUN, i) for i in frames]
        timing = T2.generate(pipe, torch, jobs, preps)
        print("gen timing", timing, flush=True)
        del pipe
        torch.cuda.empty_cache()
    # 주행 프레임 + 지표
    T2.ego_overlay()
    dirs = {k: os.path.join(cfg["out"], f"frames_{k}")
            for k in ("oracle", "flux")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    rows = {"base_harmonic": [], "oracle": [], "flux_cur_s07_blend25": [],
            "flux_accum_conf_s07_fixed_near10": []}
    seqs = {k: [] for k in rows}
    gt_seq = []
    orbit_atlas = {}
    for n, idx in enumerate(frames):
        pid = f"{RUN}_frame_{idx:06d}"
        prep = preps[pid]
        gt = S.load_gt(RUN, idx)
        gt_seq.append(gt.astype(np.float32))
        finals = {"base_harmonic": T2.apply_ego_fast(prep["base"].copy())}
        oa = oracle_atlas(prep, gt)
        finals["oracle"] = final_frame(prep, oa)
        for arm, key in (("flux_cur_s07", "flux_cur_s07_blend25"),
                         ("flux_accum_conf_s07",
                          "flux_accum_conf_s07_fixed_near10")):
            gen_path = os.path.join(gen_dir, f"{pid}_{arm}.png")
            if not os.path.isfile(gen_path):
                continue
            gen = np.asarray(Image.open(gen_path).convert("RGB"))
            atlas, near = flux_atlas(prep, arm, gen)
            finals[key] = final_frame(prep, atlas, near10=(near == "near10"))
            if idx == orbit_idx and arm == "flux_cur_s07":
                orbit_atlas["flux"] = atlas
        if idx == orbit_idx:
            orbit_atlas["oracle"] = oa
        for k, img in finals.items():
            rows[k].append(S.metrics(img, gt, prep["hole"]))
            seqs[k].append(img.astype(np.float32))
        save_pair(gt, finals["oracle"], "T ORACLE (GT fill)",
                  os.path.join(dirs["oracle"], f"{n:03d}.png"))
        save_pair(gt, finals["flux_cur_s07_blend25"],
                  "T FLUX cur_s07_blend25",
                  os.path.join(dirs["flux"], f"{n:03d}.png"))
        if n % 50 == 0:
            print("drive frames", n, round(time.time() - t0, 1), "s",
                  flush=True)
    for name, atlas in orbit_atlas.items():
        np.save(os.path.join(cfg["out"], f"orbit_atlas_{name}.npy"), atlas)
    ffmpeg = cfg["ffmpeg"] or shutil.which("ffmpeg") or "ffmpeg"
    encode(dirs["oracle"], os.path.join(
        cfg["out"], "gt_vs_t_oracle_clear6_30s.mp4"), ffmpeg)
    encode(dirs["flux"], os.path.join(
        cfg["out"], "gt_vs_t_flux_best_clear6_30s.mp4"), ffmpeg)
    print("drive videos done", round(time.time() - t0, 1), "s", flush=True)
    # 궤도 시점변경 300프레임
    for d in ("frames_orbit_oracle", "frames_orbit_flux"):
        os.makedirs(os.path.join(cfg["out"], d), exist_ok=True)
    jobs = [(n, 300, os.path.join(cfg["out"], "orbit_atlas_oracle.npy"),
             os.path.join(cfg["out"], "orbit_atlas_flux.npy"))
            for n in range(300)]
    with mp.Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool:
        pool.map(orbit_frame, jobs, chunksize=2)
    encode(os.path.join(cfg["out"], "frames_orbit_oracle"), os.path.join(
        cfg["out"], "t_oracle_orbit_viewpoint_30s.mp4"), ffmpeg)
    encode(os.path.join(cfg["out"], "frames_orbit_flux"), os.path.join(
        cfg["out"], "t_flux_orbit_viewpoint_30s.mp4"), ffmpeg)

    def motion(seq):
        return float(np.mean([np.abs(seq[i + 1] - seq[i]).mean()
                              for i in range(len(seq) - 1)]))
    agg = {}
    for k, rs in rows.items():
        agg[k] = {m: round(float(np.mean([r[m] for r in rs])), 4)
                  for m in ("ssim_gt", "psnr_gt", "edge_f1_gt")}
        agg[k]["n"] = len(rs)
        agg[k]["motion_ratio_vs_gt"] = round(
            motion(seqs[k]) / max(motion(gt_seq[:len(seqs[k])]), 1e-9), 4)
    summary = {
        "experiment": "T 30s videos x4 (oracle/FLUX drive + orbit viewpoint)",
        "run": RUN, "frames": [frames[0], frames[-1]], "n": 300,
        "orbit_frame": orbit_idx,
        "condition": "fisheye4 RGB1920+depth1920 only, no semantic GT "
                     "(oracle = GT diagnostic), Model3 ego, rear8m up5m, "
                     "768x432, mesh stride2, ground stride2",
        "flux_video_arm": "flux_cur_s07_blend25 (stage2 eval15 best)",
        "agg300": agg, "total_sec": round(time.time() - t0, 1)}
    with open(os.path.join(cfg["out"], "summary_30s.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(agg, indent=1), flush=True)
    print("DONE", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
