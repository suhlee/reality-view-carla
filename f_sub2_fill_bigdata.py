#!/usr/bin/env python3
"""(깊이센서) 서브2 F안 학습 채움 (2026-12-27).

F안: 기하 본체(헤드 color025_edge4, 대표15 SSIM 0.6240)가 관측
영역을 고정하고, 학습 채움이 안 보이는 영역(구멍/저신뢰)만 채운다.
깊이센서 조건: 어안4+깊이센서, 깊이만, 시맨틱 GT 없음, 에고 Model3,
GT 뒤8m·위5m.

2026-12-26 메인 학습 복원 기각 원인 교정:
1. 마스크 정의 통일: 학습·평가 모두 헤드 렌더 알파 기준.
   구멍 = 알파<0.05, 저신뢰 = (0.05<=알파<0.5) 또는 깊이 경계
   1px 팽창, 둘 다 에고 제외. train/eval 동일 함수 masks_from().
   (이전 평가는 규칙 렌더 알파 f-depth-cache 기준이라 불일치였다.)
2. 데이터 확대: 헤드 풀 전체(학습 517 + 검증 29 = 546 수준).
   검증은 풀 every-20 held-out(비 학습 런 town10_rain_tr/
   town12_rain_tr 포함), 체크포인트는 검증 SSIM 최고로 선택.
   대표15/표시50은 학습 풀에서 +-6프레임까지 제외됨(헤드 풀
   정의 그대로) — 겹침 assert.
3. 잔차 진폭 팔: tanh*0.25 vs tanh*0.5, 구멍만 vs 구멍+저신뢰.
4. 시간 메모리 팔: 이전 프레임 렌더 RGB+알파를 추가 입력 채널로
   (지면 점 스플랫 아님). 학습은 같은 런 직전 풀 프레임,
   표시50은 직전 표시 프레임, 대표15는 고립 프레임이라 이전
   정보 없음(0 입력) — 그 한계를 명시하고 표시50에서 평가.
5. 최고 팔 씨앗 0/1/2 재학습 흔들림 확인.
6. 팔별 사진(GT|본체|팔)·영상(GT|팔 2분할 H.264/yuv420p/faststart).

합성은 마스크(1px 팽창, 에고 제외) 안에서만, 밖은 바이트 동일
assert. zero-shot 생성(SDXL/Cosmos/Difix) 사용 없음.
게이트: ΔSSIM>=+0.01, 엣지 유지>=80%, 커버리지>=0.85.

모드:
  gen   : 헤드 렌더 쌍 생성 (gsplat 필요, 서브2)
  train : 전 팔 학습+평가+미디어+씨앗 재학습 (서브2)
환경변수: F_FILL_ROOT(기본 /mnt/hdd/suhlee/f-fill),
          HEAD_W(기본 $F_FILL_ROOT/color025_edge4.pt)
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.expanduser("~/carla-work")
sys.path.insert(0, ROOT)
OLD_BASE = "/mnt/hdd/suhlee/f-fill"
BASE = os.environ.get("F_FILL_BIG_ROOT", "/mnt/hdd/suhlee/f-fill-big")
PAIRS = os.path.join(BASE, "pairs")
OUT = os.path.join(BASE, "out")
HEAD_W = os.environ.get("HEAD_W", os.path.join(OLD_BASE, "color025_edge4.pt"))

EVAL15 = [("town15_clear", 10), ("town15_clear", 82),
          ("town15_clear", 124), ("town15_clear", 163),
          ("town15_clear", 205), ("town15_clear", 247),
          ("town10_rain", 10), ("town10_rain", 37),
          ("town10_rain", 64), ("town10_rain", 94),
          ("town10_rain", 121), ("town10_rain", 154),
          ("town10_clear", 10), ("town12_clear", 34),
          ("town12_cloudy", 199)]
DISP = [("town10_disp", i) for i in range(30, 80)]
REP = ["town15_clear_frame_000010", "town15_clear_frame_000124",
       "town10_rain_frame_000064", "town10_rain_frame_000121",
       "town12_clear_frame_000034", "town12_cloudy_frame_000199"]

# 팔 정의: (마스크 종류, 잔차 진폭, 시간 메모리 여부)
ARMS = {
    "hole_a25_big": ("hole", 0.25, False),
    "holelow_a25_big": ("holelow", 0.25, False),
    "hole_a25_bigprop": ("hole", 0.25, False),
}
NEW_RUNS = ["town15_rain_tr", "town15_cloudy_tr", "town15_sunset_tr",
            "town10_hardrain_tr", "town12_clear2_tr", "town10_fog_tr"]


def dilate_np(m, it=1):
    for _ in range(it):
        p = np.pad(m, 1)
        m = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] |
             p[1:-1, :-2] | p[1:-1, 2:] | p[:-2, :-2] |
             p[:-2, 2:] | p[2:, :-2] | p[2:, 2:])
    return m


def masks_from(alpha, zbuf, ego_m):
    """학습·평가 공통 마스크 정의 (헤드 렌더 알파 기준).

    구멍 hole: 알파<0.05 (에고 제외)
    저신뢰 low: 0.05<=알파<0.5 또는 깊이 경계(|grad z|>1.5) 1px
                팽창, 구멍·에고 제외
    """
    hole = (alpha < 0.05) & ~ego_m
    z = np.nan_to_num(np.where(np.isfinite(zbuf), zbuf, np.nan))
    edge = (np.abs(np.gradient(z, axis=1)) +
            np.abs(np.gradient(z, axis=0))) > 1.5
    low = (((alpha >= 0.05) & (alpha < 0.5)) |
           dilate_np(edge, 1)) & ~hole & ~ego_m
    return hole, low


def arm_mask(pair, kind):
    if kind == "hole":
        return pair["hole"]
    return pair["hole"] | pair["low"]


# ---------------- 쌍 생성 (gen) ----------------

def gen_pairs():
    """새 수집 런만 헤드 렌더 쌍으로 만든다. 기존 쌍은 재사용."""
    os.makedirs(PAIRS, exist_ok=True)
    import torch
    import geo_depth_head as H
    from geo_depth_head_color2 import HeadC, head_gaussians_c
    from geo_depth_common import DATA, finish_eval
    from geo_3dgs_render import render_gsplat
    from geo_ego_separated import ego_pixel_mask
    from geo_gaussian_head2 import DinoFeaturizer

    frames=[]
    per_run={}
    for run in NEW_RUNS:
        run_dir=os.path.join(DATA,run)
        idxs=[]
        if os.path.isdir(run_dir):
            for d in sorted(os.listdir(run_dir)):
                if d.startswith("frame_"):
                    idxs.append(int(d.split("_")[1]))
        per_run[run]=len(idxs)
        frames += [(run,i) for i in idxs]
    print("new per_run",per_run,"total",len(frames),flush=True)
    # 평가와 같은 런/프레임이 아님을 assert (새 런 이름 자체가 다름)
    for run,idx in frames:
        for erun,eidx in EVAL15+DISP:
            assert not (run==erun and abs(idx-eidx)<=6)
    # 새 데이터 every-20 held-out을 새 검증으로, 나머지를 새 학습으로
    sel=[]
    for k,(run,idx) in enumerate(frames):
        sel.append(("newval" if k%20==0 else "newtrain",run,idx))
    with open(os.path.join(BASE,"new_frames.json"),"w") as f:
        json.dump({"per_run":per_run,"sel":sel},f)
    done={f[:-4] for f in os.listdir(PAIRS) if f.endswith(".npz")}
    todo=[(sp,r,i) for sp,r,i in sel if f"{sp}_{r}_frame_{i:06d}" not in done]
    print("new pairs total",len(sel),"todo",len(todo),flush=True)
    if not todo:
        return
    dino=DinoFeaturizer(os.path.expanduser("~/carla-work/dinov2-weights/dinov2_vits14_pretrain.pth"))
    assert dino.ok
    # 기존과 같은 PCA 기저
    import geo_depth_head_div as DIV
    train_list,_val,_per=DIV.train_frames()
    dino.fit_pca_from_runs("b-depth-data/town10_sunset",
        [i for r,i in train_list[:20] if r=="town10_sunset"])
    head=HeadC(torch,32,offset_amp=0.15,color=True,color_amp=0.25)
    head.net.load_state_dict(torch.load(HEAD_W)); head.net.eval()
    ego_m=ego_pixel_mask(); np.save(os.path.join(BASE,"ego_mask.npy"),ego_m)
    for n in range(0,len(todo),20):
        chunk=todo[n:n+20]
        items=H.collect([(r,i) for _,r,i in chunk],dino,"pairs-big")
        for (split,run,idx),item in zip(chunk,items):
            g=head_gaussians_c(item,"offset",head,torch)
            raw,_h,zbuf,alpha=render_gsplat(g,alpha_threshold=0.05,normalize=True)
            final,_m,_c=finish_eval(raw,alpha<0.05,item["gt"])
            hole,low=masks_from(alpha,zbuf,ego_m)
            np.savez_compressed(os.path.join(PAIRS,f"{split}_{run}_frame_{idx:06d}.npz"),
                inp=final,gt=item["gt"],alpha=alpha.astype(np.float16),hole=hole,low=low)
        print("pairs done",min(n+20,len(todo)),"/",len(todo),flush=True)
        del items; torch.cuda.empty_cache()


# ---------------- 학습/평가 (train) ----------------

def load_pairs(split, base=None):
    pair_dir = os.path.join(base, "pairs") if base else PAIRS
    out = []
    for f in sorted(os.listdir(pair_dir)):
        if f.startswith(split + "_") and f.endswith(".npz"):
            d = np.load(os.path.join(pair_dir, f))
            out.append({k: d[k] for k in d.files} |
                       {"id": f[:-4], "key": f[len(split) + 1:-4]})
    return out


def load_pair_file(fname, base=None):
    pair_dir = os.path.join(base, "pairs") if base else PAIRS
    d = np.load(os.path.join(pair_dir, fname + ".npz"))
    return {k: d[k] for k in d.files}


def build_unet(torch, in_ch, amp, base=32):
    nn = torch.nn
    def blk(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout),
            nn.SiLU(), nn.Conv2d(cout, cout, 3, padding=1),
            nn.GroupNorm(8, cout), nn.SiLU())
    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1, self.e2 = blk(in_ch, base), blk(base, base * 2)
            self.e3, self.mid = blk(base * 2, base * 4), blk(base * 4, base * 4)
            self.d3 = blk(base * 8, base * 2)
            self.d2 = blk(base * 4, base)
            self.d1 = blk(base * 2, base)
            self.out = nn.Conv2d(base, 3, 3, padding=1)
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
            self.pool = nn.MaxPool2d(2)
            self.up = nn.Upsample(scale_factor=2, mode="bilinear",
                                  align_corners=False)
            self.amp = amp
        def forward(self, x):
            e1 = self.e1(x); e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2)); m = self.mid(self.pool(e3))
            d3 = self.d3(torch.cat([self.up(m), e3], 1))
            d2 = self.d2(torch.cat([self.up(d3), e2], 1))
            d1 = self.d1(torch.cat([self.up(d2), e1], 1))
            return torch.tanh(self.out(d1)) * self.amp
    return UNet().cuda()


def make_x(pair, kind, temporal, prev_pair):
    """입력 텐서 (C,H,W) float32 0..1. 채널: RGB+마스크+알파
    (+시간: 이전 RGB+이전 알파). 이전 없으면 0."""
    mask = arm_mask(pair, kind)
    chans = [pair["inp"].transpose(2, 0, 1).astype(np.float32) / 255.0,
             mask[None].astype(np.float32),
             np.clip(pair["alpha"].astype(np.float32), 0, 1)[None]]
    if temporal:
        if prev_pair is not None:
            chans.append(prev_pair["inp"].transpose(2, 0, 1)
                         .astype(np.float32) / 255.0)
            chans.append(np.clip(prev_pair["alpha"].astype(np.float32),
                                 0, 1)[None])
        else:
            h, w = pair["inp"].shape[:2]
            chans.append(np.zeros((3, h, w), np.float32))
            chans.append(np.zeros((1, h, w), np.float32))
    return np.concatenate(chans, 0)


class Data:
    def __init__(self, pairs, kind, temporal, prev_file):
        xs, ys, ms = [], [], []
        for p in pairs:
            pf = prev_file.get(p["key"]) if temporal else None
            prev = load_pair_file(pf) if pf else None
            xs.append(make_x(p, kind, temporal, prev))
            ys.append(p["gt"].transpose(2, 0, 1).astype(np.float32) / 255.0)
            ms.append(arm_mask(p, kind)[None].astype(np.float32))
        self.x = np.stack(xs); self.y = np.stack(ys); self.m = np.stack(ms)


def composite(torch, model, x, m, ego_t):
    inp = x[:, :3]
    cand = (inp + model(x)).clamp(0, 1)
    md = torch.nn.functional.max_pool2d(m, 3, stride=1, padding=1)
    md = md * (1 - ego_t)
    return inp * (1 - md) + cand * md, md


def ssim_batch(torch, out, y):
    """image_metrics와 같은 box-window 그레이 SSIM (텐서판)."""
    def blur(a):
        return torch.nn.functional.avg_pool2d(
            torch.nn.functional.pad(a, (5, 5, 5, 5), mode="replicate"),
            11, stride=1)
    a = out.mean(1, keepdim=True) * 255.0
    b = y.mean(1, keepdim=True) * 255.0
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = blur(a), blur(b)
    var_a = (blur(a * a) - mu_a ** 2).clamp(min=0)
    var_b = (blur(b * b) - mu_b ** 2).clamp(min=0)
    cov = blur(a * b) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    return (num / den).mean(dim=(1, 2, 3))


def val_ssim(torch, model, data, ego_t):
    model.eval(); vals = []
    with torch.no_grad():
        for i in range(0, len(data.x), 16):
            x = torch.tensor(data.x[i:i + 16]).cuda()
            y = torch.tensor(data.y[i:i + 16]).cuda()
            m = torch.tensor(data.m[i:i + 16]).cuda()
            out, _ = composite(torch, model, x, m, ego_t)
            vals.extend(ssim_batch(torch, out, y).cpu().tolist())
    model.train()
    return float(np.mean(vals))


def train_arm(torch, arm, train_pairs, val_pairs, prev_file, ego_t,
              seed=0, steps=6000):
    kind, amp, temporal = ARMS[arm]
    torch.manual_seed(seed)
    td = Data(train_pairs, kind, temporal, prev_file)
    vd = Data(val_pairs, kind, temporal, prev_file)
    in_ch = td.x.shape[1]
    print(arm, "seed", seed, "train", len(td.x), "val", len(vd.x),
          "in_ch", in_ch, "mask_frac", round(float(td.m.mean()), 4),
          flush=True)
    base_val = val_ssim(torch, build_unet(torch, in_ch, amp), vd, ego_t)
    print(arm, "val head(identity)", round(base_val, 4), flush=True)
    model = build_unet(torch, in_ch, amp)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rng = np.random.default_rng(seed)
    tx = torch.tensor(td.x); ty = torch.tensor(td.y); tm = torch.tensor(td.m)
    best, best_state, hist = -1, None, []
    for step in range(1, steps + 1):
        idx = rng.integers(0, len(tx), 8)
        x, y, m = tx[idx].cuda(), ty[idx].cuda(), tm[idx].cuda()
        if rng.random() < 0.5:
            x, y, m = x.flip(-1), y.flip(-1), m.flip(-1)
        out, md = composite(torch, model, x, m, ego_t)
        denom = md.sum() * 3 + 1e-6
        l1 = ((out - y).abs() * md).sum() / denom
        gx = ((out[..., 1:] - out[..., :-1]) -
              (y[..., 1:] - y[..., :-1])).abs()
        gy = ((out[..., 1:, :] - out[..., :-1, :]) -
              (y[..., 1:, :] - y[..., :-1, :])).abs()
        edge = (gx * md[..., 1:]).sum() / (md[..., 1:].sum() * 3 + 1e-6) + \
               (gy * md[..., 1:, :]).sum() / (md[..., 1:, :].sum() * 3 + 1e-6)
        loss = l1 + 2.0 * edge
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sched.step()
        if step % 500 == 0 or step == steps:
            v = val_ssim(torch, model, vd, ego_t)
            hist.append({"step": step, "loss": round(float(loss), 5),
                         "val_ssim": round(v, 4)})
            print(arm, "seed", seed, hist[-1], flush=True)
            if v > best:
                best = v
                best_state = {k: t.detach().cpu().clone()
                              for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(OUT, f"fill_{arm}_seed{seed}.pt"))
    return model, {"val_head": round(base_val, 4),
                   "val_best": round(best, 4), "hist": hist}


def predict(torch, model, pair, kind, temporal, prev_pair, ego_m, ego_t):
    x = make_x(pair, kind, temporal, prev_pair)
    mask = arm_mask(pair, kind)
    with torch.no_grad():
        xt = torch.tensor(x[None]).cuda()
        mt = torch.tensor(mask[None, None].astype(np.float32)).cuda()
        out, md = composite(torch, model, xt, mt, ego_t)
    img = (out[0].cpu().numpy().transpose(1, 2, 0) * 255).round()
    img = np.clip(img, 0, 255).astype(np.uint8)
    m = md[0, 0].cpu().numpy() > 0.5
    img[~m] = pair["inp"][~m]  # 마스크 밖 바이트 동일 보장
    assert np.array_equal(img[~m], pair["inp"][~m])
    assert np.array_equal(img[ego_m], pair["inp"][ego_m])
    return img


def evaluate(torch, models, prev_file, ego_m, ego_t, tag=""):
    from sdxl_lora_train import image_metrics
    splits = {"eval15": load_pairs("eval15", OLD_BASE),
              "disp50": load_pairs("disp50", OLD_BASE),
              "val29": load_pairs("val", OLD_BASE)}
    # 맑음9 = 대표15 중 비 6 제외, 비6 = town10_rain
    splits["clear9"] = [p for p in splits["eval15"]
                        if not p["key"].startswith("town10_rain")]
    splits["rain6"] = [p for p in splits["eval15"]
                       if p["key"].startswith("town10_rain")]
    result = {}
    for split, pairs in splits.items():
        rows = []
        for p in pairs:
            gt, head = p["gt"], p["inp"]
            row = {"id": p["key"], "arms": {}, "coverage": {}}
            met = image_metrics(head, gt, gt); met.pop("ssim_bev")
            row["arms"]["head"] = met
            cov = float((~p["hole"]).mean())
            row["coverage"]["head"] = round(
                cov * (1 - float(ego_m.mean())) + float(ego_m.mean()), 4)
            for arm, model in models.items():
                kind, _amp, temporal = ARMS[arm]
                pf = prev_file.get(p["key"]) if temporal else None
                prev = load_pair_file(pf) if pf else None
                img = predict(torch, model, p, kind, temporal, prev,
                              ego_m, ego_t)
                met = image_metrics(img, gt, gt); met.pop("ssim_bev")
                met["mask_frac"] = round(float(
                    (dilate_np(arm_mask(p, kind), 1) & ~ego_m).mean()), 4)
                row["arms"][arm] = met
                if split in ("eval15", "disp50") and not tag:
                    Image.fromarray(img).save(os.path.join(
                        OUT, f"{p['key']}_{arm}.png"))
                # oracle (같은 마스크 정의)
                m = dilate_np(arm_mask(p, kind), 1) & ~ego_m
                oimg = head.copy(); oimg[m] = gt[m]
                met = image_metrics(oimg, gt, gt); met.pop("ssim_bev")
                row["arms"][f"oracle_{kind}"] = met
            rows.append(row)
        agg = {}
        for name in rows[0]["arms"]:
            agg[name] = {mm: round(float(np.mean(
                [r["arms"][name][mm] for r in rows])), 4)
                for mm in ("ssim_gt", "psnr_gt", "edge_f1_gt",
                           "hist_corr_gt")}
            agg[name]["wins_vs_head"] = int(sum(
                1 for r in rows
                if r["arms"][name]["ssim_gt"] > r["arms"]["head"]["ssim_gt"]))
            agg[name]["delta_vs_head"] = round(
                agg[name]["ssim_gt"] - agg["head"]["ssim_gt"], 4)
            agg[name]["edge_retention_vs_head"] = round(
                agg[name]["edge_f1_gt"] / agg["head"]["edge_f1_gt"], 4)
        agg["head"]["coverage"] = round(float(np.mean(
            [r["coverage"]["head"] for r in rows])), 4)
        result[split] = {"agg": agg, "rows": rows}
        print(split, json.dumps(agg), flush=True)
    return result


def label(img, text):
    out = Image.fromarray(img).copy()
    d = ImageDraw.Draw(out)
    d.rectangle([0, 0, 8 + 7 * len(text), 20], fill=(0, 0, 0))
    d.text((4, 4), text, fill=(255, 255, 0))
    return np.asarray(out)


def make_media(arm):
    rows = []
    for pid in REP:
        p = load_pair_file(f"eval15_{pid}", OLD_BASE)
        gt = np.asarray(Image.fromarray(p["gt"]).resize((512, 288),
                                                        Image.LANCZOS))
        head = np.asarray(Image.fromarray(p["inp"]).resize((512, 288),
                                                           Image.LANCZOS))
        fill = np.asarray(Image.open(os.path.join(
            OUT, f"{pid}_{arm}.png")).convert("RGB")
            .resize((512, 288), Image.LANCZOS))
        rows.append(np.hstack([label(gt, f"{pid} GT"),
                               label(head, "head"),
                               label(fill, arm)]))
    sheet = os.path.join(OUT, f"contact_{arm}.jpg")
    Image.fromarray(np.vstack(rows)).save(sheet, quality=88)
    frames = os.path.join(OUT, f"frames_{arm}")
    os.makedirs(frames, exist_ok=True)
    for n, idx in enumerate(range(30, 80)):
        pid = f"town10_disp_frame_{idx:06d}"
        p = load_pair_file(f"disp50_{pid}", OLD_BASE)
        gt = np.asarray(Image.fromarray(p["gt"]).resize((512, 288),
                                                        Image.LANCZOS))
        im = np.asarray(Image.open(os.path.join(
            OUT, f"{pid}_{arm}.png")).convert("RGB")
            .resize((512, 288), Image.LANCZOS))
        Image.fromarray(np.hstack([label(gt, f"GT {pid}"),
                                   label(im, f"{arm} {pid}")])).save(
            os.path.join(frames, f"{n:03d}.png"))
    video = os.path.join(OUT, f"gt_vs_{arm}.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", "10", "-i",
                    os.path.join(frames, "%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", video],
                   check=True, capture_output=True)
    return sheet, video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gen", "train"])
    ap.add_argument("--steps", type=int, default=6000)
    args = ap.parse_args()
    os.makedirs(BASE, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    if args.mode == "gen":
        t0 = time.time(); gen_pairs()
        print("gen sec", round(time.time() - t0, 1), flush=True)
        return
    import torch
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    ego_m = np.load(os.path.join(OLD_BASE, "ego_mask.npy"))
    ego_t = torch.tensor(ego_m[None, None].astype(np.float32)).cuda()
    prev_file = {}
    old_train, old_val = load_pairs("train", OLD_BASE), load_pairs("val", OLD_BASE)
    new_train, new_val = load_pairs("newtrain"), load_pairs("newval")
    train_pairs = old_train + new_train
    val_pairs = old_val + new_val
    print("old_train",len(old_train),"new_train",len(new_train),
          "old_val",len(old_val),"new_val",len(new_val),flush=True)
    print("loaded train", len(train_pairs), "val", len(val_pairs),
          "prev_map", len(prev_file), flush=True)
    models, train_info = {}, {}
    prop_steps = int(round(args.steps * len(train_pairs) / max(1, len(old_train))))
    print("base_steps",args.steps,"prop_steps",prop_steps,flush=True)
    for arm in ARMS:
        t0 = time.time()
        arm_steps = prop_steps if arm.endswith("bigprop") else args.steps
        models[arm], train_info[arm] = train_arm(
            torch, arm, train_pairs, val_pairs, prev_file, ego_t,
            seed=0, steps=arm_steps)
        train_info[arm]["steps"] = arm_steps
        train_info[arm]["train_sec"] = round(time.time() - t0, 1)
        # 추론 속도 실측 (768x432, 워밍업 후 20회)
        kind, _a, temporal = ARMS[arm]
        p = val_pairs[0]
        pf = prev_file.get(p["key"]) if temporal else None
        prev = load_pair_file(pf) if pf else None
        predict(torch, models[arm], p, kind, temporal, prev, ego_m, ego_t)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(20):
            predict(torch, models[arm], p, kind, temporal, prev,
                    ego_m, ego_t)
        torch.cuda.synchronize()
        train_info[arm]["infer_ms"] = round((time.time() - t0) / 20 * 1000, 1)
        print(arm, train_info[arm]["val_head"], "->",
              train_info[arm]["val_best"], "infer_ms",
              train_info[arm]["infer_ms"], flush=True)
    result = evaluate(torch, models, prev_file, ego_m, ego_t)
    agg = result["eval15"]["agg"]
    primary = max(ARMS, key=lambda a: agg[a]["ssim_gt"])
    gate = {a: bool(agg[a]["delta_vs_head"] >= 0.01 and
                    agg[a]["edge_retention_vs_head"] >= 0.80 and
                    agg["head"]["coverage"] >= 0.85) for a in ARMS}
    media = {arm: make_media(arm) for arm in ARMS}
    # 최고 팔 씨앗 1/2 재학습 (씨앗 0은 위 결과)
    seed_info = {}
    for seed in (1, 2):
        t0 = time.time()
        m, info = train_arm(torch, primary, train_pairs, val_pairs,
                            prev_file, ego_t, seed=seed,
                            steps=train_info[primary]["steps"])
        info["train_sec"] = round(time.time() - t0, 1)
        r = evaluate(torch, {primary: m}, prev_file, ego_m, ego_t,
                     tag=f"seed{seed}")
        seed_info[str(seed)] = {
            "train": info,
            "agg": {s: r[s]["agg"] for s in r}}
        print("seed", seed, "eval15", r["eval15"]["agg"][primary],
              flush=True)
    summary = {"primary": primary, "gate_vs_head": gate,
               "data": {"old_train": len(old_train), "new_train": len(new_train),
                        "old_val": len(old_val), "new_val": len(new_val),
                        "base_steps": args.steps, "prop_steps": prop_steps},
               "train": train_info, "seed_rerun": seed_info,
               "media": media,
               "agg": {s: result[s]["agg"] for s in result},
               "rows": {s: result[s]["rows"] for s in result}}
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print("PRIMARY", primary, "gate", gate, flush=True)
    print("DONE f-sub2-learned-fill", flush=True)


if __name__ == "__main__":
    main()
