#!/usr/bin/env python3
"""AE안 Gaussian occupancy streaming probe (자체 구현, reduced).

- 이전 화면 shortcut을 이전 Gaussian으로 교체: 직전 프레임에서 예측한
  Gaussian 상태(앵커 색3/점유(opacity)1/정적·동적1/lifespan1, 중심 고정
  96x54)를 lifespan 감쇠해 prev_gaussian branch로 전달(streaming).
  이전 생성 화면(이미지)은 입력으로 쓰지 않는다.
- 라이선스 미확인: 외부 코드/가중치 사용 전 감사 필수, 확인 전 구조 참고만.
  이 probe는 외부 코드/가중치 없는 자체 구현 reduced splat이다.
- geometry cosine 붕괴 교정 시도(AB/AC 0.99998): 진단 통과 조합
  base RGB+xy+LayerNorm+centering+far InfoNCE 0.5 적용(AB는 0.05였음),
  xy 가중 0.1->0.5, grad retain_grad 수정, overfit8 재계산 수정.
- 구멍 보간/feather 제거: 관측 고정 복사, 구멍+경계(dilate9)만 생성,
  판정은 구멍 L1 + remove/far-shuffle gap 우선, 전체 SSIM 병기.
- 층 주입 ON/OFF 팔 분리, branch(raw/geometry/semantic진단) remove/far-shuffle.
- 기존 pcache 재사용(768x432, native1920 아님), 출력은 홈 nvme.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np

PCACHE = "/mnt/hdd/suhlee/v-orv-probe-20261231/probe3_parallel/pcache"
EVAL15 = [("town15_clear",10),("town15_clear",82),("town15_clear",124),
          ("town15_clear",163),("town15_clear",205),("town15_clear",247),
          ("town10_rain",10),("town10_rain",37),("town10_rain",64),
          ("town10_rain",94),("town10_rain",121),("town10_rain",154),
          ("town10_clear",10),("town12_clear",34),("town12_cloudy",199)]
DISP = [("town10_disp", i) for i in range(30, 80)]
AH, AW = 54, 96          # anchor grid (고정 중심)
RH, RW = 216, 384        # splat render 해상도

def load_cache():
    with open(os.path.join(PCACHE, "DONE.json")) as f:
        pids = json.load(f)["pids"]
    assert len(pids) == 665, len(pids)
    mm = {}
    spec = {"base": ((432,768,3), np.uint8), "gt": ((432,768,3), np.uint8),
            "hole": ((432,768), np.bool_),
            "rgb_small": ((4,144,256,3), np.uint8),
            "depth_small": ((4,144,256), np.float16),
            "sem_idx": ((4,72,128), np.uint8),
            "cam_pose": ((4,5), np.float32)}
    for name,(tail,dt) in spec.items():
        mm[name] = np.lib.format.open_memmap(os.path.join(PCACHE,name+".npy"),
                                             mode="r", dtype=dt, shape=(665,)+tail)
    dino = np.lib.format.open_memmap(os.path.join(PCACHE,"dino_tok.npy"),
        mode="r", dtype=np.float16, shape=(665,4,8,14,384))
    return pids, mm, dino

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", choices=["on","off"], required=True)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    free, total = torch.cuda.mem_get_info()
    print(f"VRAM free={free/1048576:.0f}MiB total={total/1048576:.0f}MiB "
          f"free_frac={free/total:.3f} rule>=0.30", flush=True)
    if free < 0.30 * total:
        print("VRAM_RULE_WAIT free<30%, abort start", flush=True); return 4
    dev = "cuda"
    pids, mm, dino = load_cache()

    def batch(idxs, src=None):
        src = src if src is not None else idxs
        b = {}
        b["base"] = torch.as_tensor(np.stack([np.asarray(mm["base"][i]) for i in idxs]), device=dev).float()/255.
        b["gt"] = torch.as_tensor(np.stack([np.asarray(mm["gt"][i]) for i in idxs]), device=dev).float()/255.
        b["hole"] = torch.as_tensor(np.stack([np.asarray(mm["hole"][i]) for i in idxs]), device=dev)
        rgb = np.stack([np.asarray(mm["rgb_small"][i]) for i in src])  # B,4,144,256,3
        b["rgb"] = torch.as_tensor(rgb, device=dev).float().permute(0,1,4,2,3).reshape(len(idxs),12,144,256)/127.5-1
        dep = np.stack([np.asarray(mm["depth_small"][i], np.float32) for i in src])
        b["depth"] = torch.as_tensor(dep, device=dev)
        b["depth"] = torch.clamp(b["depth"]/50.0, 0, 2)-0.5
        sem = np.stack([np.asarray(mm["sem_idx"][i]) for i in src])
        b["sem"] = torch.as_tensor(sem.astype(np.int64), device=dev)  # B,4,72,128
        dn = np.stack([np.asarray(dino[i], np.float32) for i in src])  # B,4,8,14,384
        b["dino"] = torch.as_tensor(dn, device=dev).mean(1).permute(0,3,1,2)  # B,384,8,14
        return b

    def cnn(cin, cout=64):
        return nn.Sequential(
            nn.Conv2d(cin,64,3,padding=1), nn.GELU(),
            nn.Conv2d(64,64,3,stride=2,padding=1), nn.GELU(),
            nn.Conv2d(64,cout,3,stride=2,padding=1), nn.GELU())
    class Net(nn.Module):
        def __init__(self, layer_on):
            super().__init__(); self.layer_on = layer_on
            self.raw = cnn(12); self.geo = cnn(4+3+1); self.sem_cnn = cnn(32); self.prev_cnn = cnn(6)
            self.sem_emb = nn.Embedding(64, 8)
            self.dino_proj = nn.Conv2d(384, 64, 1)
            self.film1 = nn.Conv2d(256, 256, 1); self.film2 = nn.Conv2d(256, 256, 1)
            self.head1 = nn.Conv2d(256,128,3,padding=1)
            self.head2 = nn.Conv2d(128,128,3,padding=1)
            self.head3 = nn.Conv2d(128,8,3,padding=1)
            nn.init.zeros_(self.head3.weight); nn.init.zeros_(self.head3.bias)
        def branches(self, b, drop=()):
            B = b["base"].shape[0]
            base_s = F.interpolate(b["base"].permute(0,3,1,2), (144,256), mode="area")
            hole_s = F.interpolate(b["hole"].float()[:,None], (144,256), mode="nearest")
            raw = self.raw(b["rgb"]) + F.interpolate(self.dino_proj(b["dino"]), (36,64), mode="bilinear", align_corners=False)
            geo = self.geo(torch.cat([b["depth"], base_s*2-1, hole_s], 1))
            sem = self.sem_emb(b["sem"].clamp(0,63))  # B,4,72,128,8
            sem = sem.permute(0,1,4,2,3).reshape(B,32,72,128)
            sem = self.sem_cnn(sem)
            prev = self.prev_cnn(b["prev_g"]) if "prev_g" in b else torch.zeros(B,64,36,64,device=b["base"].device)
            toks = {}
            for name, t in [("raw",raw),("geometry",geo),("semantic",sem),("prev_gaussian",prev)]:
                t = F.interpolate(t, (AH,AW), mode="bilinear", align_corners=False)
                # LayerNorm -> centering -> xy (교훈: 붕괴 방지 순서)
                t = F.layer_norm(t.permute(0,2,3,1), (64,)).permute(0,3,1,2)
                t = t - t.mean(dim=(2,3), keepdim=True)
                yy, xx = torch.meshgrid(torch.linspace(-1,1,AH,device=t.device),
                                        torch.linspace(-1,1,AW,device=t.device), indexing="ij")
                xy = torch.zeros(B,64,AH,AW,device=t.device); xy[:,0]=xx; xy[:,1]=yy
                t = t + 0.5*xy
                if name in drop: t = torch.zeros_like(t)
                toks[name] = t
            return toks
        def forward(self, b, drop=()):
            toks = self.branches(b, drop)
            fused = torch.cat([toks["raw"], toks["geometry"], toks["semantic"], toks["prev_gaussian"]], 1)
            h = F.gelu(self.head1(fused))
            if self.layer_on:
                g, be = self.film1(fused).chunk(2,1); h = h*(1+0.1*torch.tanh(g)) + 0.1*be
            h = F.gelu(self.head2(h))
            if self.layer_on:
                g, be = self.film2(fused).chunk(2,1); h = h*(1+0.1*torch.tanh(g)) + 0.1*be
            out = self.head3(h)  # B,8,AH,AW 잔차만 (중심 고정)
            return out, toks

    def render(b, out):
        # 앵커 기본색: 관측 base 샘플, 구멍 앵커는 0 (보간 없음)
        base_a = F.interpolate(b["base"].permute(0,3,1,2), (AH,AW), mode="area")
        hole_a = F.interpolate(b["hole"].float()[:,None], (AH,AW), mode="area")
        base_a = base_a * (1 - (hole_a > 0.5).float())
        dcolor = torch.tanh(out[:, :3])
        color_a = torch.clamp(base_a + dcolor, 0, 1)
        # 스케일: 3개 고정 커널 혼합 가중 (dscale 2채널 + 0)
        sw = F.softmax(torch.cat([out[:,3:5], torch.zeros_like(out[:,:1])],1), 1)
        opacity = torch.sigmoid(out[:,5:6])
        dyn = torch.sigmoid(out[:,6:7]); lifespan = 0.85*torch.sigmoid(out[:,7:8])
        opacity = opacity * (1 - dyn*(1-lifespan))  # 동적+짧은 lifespan 감쇠
        color_r = F.interpolate(color_a, (RH,RW), mode="bilinear", align_corners=False)
        op_r = F.interpolate(opacity, (RH,RW), mode="bilinear", align_corners=False)
        sw_r = F.interpolate(sw, (RH,RW), mode="bilinear", align_corners=False)
        def blur(x,k):
            pad=k//2; ker=torch.ones(1,1,k,k,device=x.device)/(k*k)
            return F.conv2d(F.pad(x,(pad,pad,pad,pad),mode="reflect"), ker.expand(3,1,k,k), groups=3)
        splat = sw_r[:,0:1]*color_r + sw_r[:,1:2]*blur(color_r,3) + sw_r[:,2:3]*blur(color_r,5)
        gen = torch.clamp(splat*op_r + color_r*(1-op_r), 0, 1)
        gen_full = F.interpolate(gen, (432,768), mode="bilinear", align_corners=False)
        # 구멍+경계(dilate9)만 생성, 관측 고정 복사, feather 없음
        hole = b["hole"].float()[:,None]
        repair = F.max_pool2d(hole, 9, stride=1, padding=4)
        final = b["base"].permute(0,3,1,2)*(1-repair) + gen_full*repair
        state = torch.cat([color_a, opacity, dyn, lifespan],1).detach()  # B,6,AH,AW 이전 Gaussian 상태
        return final, gen_full, repair, {"dyn_mean": float(dyn.mean()), "lifespan_mean": float(lifespan.mean()),
                                        "occ_mean": float(opacity.mean())}, state

    net = Net(args.layer=="on").to(dev)
    def prev_state(idxs, src=None):
        # 직전 프레임 Gaussian 상태: 같은 net으로 i-1 예측(detach), lifespan 감쇠
        pidx=[max(i-1,0) for i in (src if src is not None else idxs)]
        with torch.no_grad():
            pb=batch(pidx); pout,_=net(pb,("prev_gaussian",))
            _,_,_,_,st=render(pb,pout)
        decay=st[:,5:6]  # lifespan
        st=st.clone(); st[:,3:4]=st[:,3:4]*decay  # occupancy 감쇠
        return F.interpolate(st,(144,256),mode="bilinear",align_corners=False)
    def attach_prev(b, idxs, drop=(), shuffle=None):
        if "prev_gaussian" in drop:
            b["prev_g"]=torch.zeros(len(idxs),6,144,256,device=dev)
        elif shuffle:
            b["prev_g"]=prev_state(idxs,[shuffle[i] for i in idxs])
        else:
            b["prev_g"]=prev_state(idxs)
        return b
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)

    # --- 본학습 전 토큰 진단: cosine correct vs far-shuffle, gradient, entropy
    diag = {}
    with torch.no_grad():
        idx = list(range(16)); far = [(i+300) % 600 for i in idx]
        t1 = net.branches(attach_prev(batch(idx),idx)); t2 = net.branches(attach_prev(batch(idx, far),idx,shuffle={i:f for i,f in zip(idx,far)}))
        for k in t1:
            a = t1[k].flatten(1); c = t2[k].flatten(1)
            diag[k+"_cosine_far"] = float(F.cosine_similarity(a,c,1).mean())
            p = F.softmax(a,1); diag[k+"_entropy_norm"] = float((-(p*p.clamp_min(1e-9).log()).sum(1)/np.log(a.shape[1])).mean())
    print("DIAG", json.dumps(diag), flush=True)
    try:  # 8-scene overfit probe (step마다 branches 재계산, AC 오류 수정)
        import copy as _copy
        probe=_copy.deepcopy(net); popt=torch.optim.AdamW(probe.parameters(),lr=1e-3)
        pidx=list(range(8)); pb=attach_prev(batch(pidx),pidx)
        def _hl(m):
            o,_=m(pb); f,_,_,_,_=render(pb,o); gt=pb["gt"].permute(0,3,1,2); h=pb["hole"].float()[:,None]
            return ((f-gt).abs()*h).sum()/h.sum().clamp_min(1)/3
        l0=float(_hl(probe))
        for _ in range(60):
            loss=_hl(probe); popt.zero_grad(); loss.backward(); popt.step()
        l1=float(_hl(probe)); diag["overfit8_hole_l1_before"]=l0; diag["overfit8_hole_l1_after"]=l1
        diag["overfit8_reduction_frac"]=(l0-l1)/max(l0,1e-9)
        del probe,popt
    except Exception as e:
        diag["overfit8_error"]=repr(e)
    print("DIAG2", json.dumps({k:v for k,v in diag.items() if "overfit" in k}), flush=True)

    hist = []
    for step in range(1, args.steps+1):
        idx = rng.integers(0,600,4).tolist()
        b = batch(idx)
        drop = ()
        if rng.random() < 0.25:  # branch dropout
            drop = (["raw","geometry","semantic","prev_gaussian"][rng.integers(0,4)],)
        attach_prev(b, idx, drop)
        out, toks = net(b, drop)
        final, gen, repair, stats, _st = render(b, out)
        gt = b["gt"].permute(0,3,1,2); hole = b["hole"].float()[:,None]
        hole_l1 = ((final-gt).abs()*hole).sum()/hole.sum().clamp_min(1)/3
        bnd = (repair-hole).clamp(0,1)
        bnd_l1 = ((final-gt).abs()*bnd).sum()/bnd.sum().clamp_min(1)/3
        # far-shuffle InfoNCE 0.5 (fused token)
        far = [(i+300) % 600 for i in idx]
        with torch.no_grad():
            tf = net.branches(attach_prev(batch(idx, far),idx,shuffle={i:f for i,f in zip(idx,far)}))
        f1 = torch.cat([toks[k].mean((2,3)) for k in toks],1)
        f2 = torch.cat([tf[k].mean((2,3)) for k in tf],1)
        logits = F.normalize(f1,dim=1) @ F.normalize(f2,dim=1).T / 0.1
        infonce = F.cross_entropy(logits, torch.arange(4,device=dev))
        loss = hole_l1*9.0 + bnd_l1*3.0 + (final-gt).abs().mean() + 0.5*infonce
        for t in toks.values():
            if t.requires_grad: t.retain_grad()
        opt.zero_grad(); loss.backward()
        gn = {k: float(t.grad.norm()) if t.grad is not None else 0.0 for k,t in toks.items()}
        opt.step()
        if step % 50 == 0 or step == 1:
            free,_ = torch.cuda.mem_get_info()
            rec = {"step":step,"loss":float(loss),"hole_l1":float(hole_l1),
                   "bnd_l1":float(bnd_l1),"infonce":float(infonce),
                   "grad_norms":gn,"vram_free_mib":free/1048576, **stats}
            hist.append(rec); print("STEP", json.dumps(rec), flush=True)
            if free < 6*1024*1048576:
                print("GUARD_STOP free<6GiB", flush=True); break
    torch.save(net.state_dict(), os.path.join(args.out,"adapter_final.pt"))

    # --- 평가
    def ssim(x,y):
        k=11; sig=1.5
        ax=torch.arange(k,device=x.device).float()-k//2
        g=torch.exp(-ax**2/(2*sig**2)); g=(g/g.sum())
        ker=(g[:,None]*g[None,:]).expand(3,1,k,k)
        def f(v): return F.conv2d(F.pad(v,(5,5,5,5),mode="reflect"),ker,groups=3)
        mx,my=f(x),f(y); sx=f(x*x)-mx*mx; sy=f(y*y)-my*my; sxy=f(x*y)-mx*my
        return float((((2*mx*my+1e-4)*(2*sxy+9e-4))/((mx*mx+my*my+1e-4)*(sx+sy+9e-4))).mean())
    def evaluate(idxs, drop=(), shuffle=None, prev_only=False):
        ss=[]; hm=[]; finals=[]
        with torch.no_grad():
            for i in idxs:
                src=[shuffle[i]] if (shuffle and not prev_only) else None
                b=batch([i],src); attach_prev(b,[i],drop,shuffle); out,_=net(b,drop); final,_,_,_,_=render(b,out)
                gt=b["gt"].permute(0,3,1,2); hole=b["hole"].float()[:,None]
                ss.append(ssim(final,gt))
                hm.append(float(((final-gt).abs()*hole).sum()/hole.sum().clamp_min(1)/3*255))
                finals.append((final[0].permute(1,2,0).cpu().numpy()*255).astype(np.uint8))
        return {"ssim":float(np.mean(ss)),"hole_mae":float(np.mean(hm))}, finals
    eval_idx=list(range(600,615)); disp_idx=list(range(615,665))
    far_eval={i:(i-600+300)%600 for i in eval_idx+disp_idx}
    arms={}
    for name,drop,sh in [("fusion",(),None),("all_remove",("raw","geometry","semantic","prev_gaussian"),None),
                         ("all_shuffle",(),far_eval),
                         ("remove_raw",("raw",),None),("remove_geometry",("geometry",),None),
                         ("remove_semantic",("semantic",),None),
                         ("remove_prev_gaussian",("prev_gaussian",),None),
                         ("shuffle_prev_gaussian",(),{i:far_eval[i] for i in eval_idx})]:
        arms[name],_=evaluate(eval_idx,drop,sh,prev_only=(name=="shuffle_prev_gaussian"))
    # branch shuffle: src 교체는 전 branch 동시라 all_shuffle로 대표, 개별은 remove로 판정
    arms["disp50_fusion"],disp_finals=evaluate(disp_idx)
    with torch.no_grad():
        inp_ss=[]
        for i in eval_idx:
            b=batch([i]); inp_ss.append(ssim(b["base"].permute(0,3,1,2),b["gt"].permute(0,3,1,2)))
    arms["input"]={"ssim":float(np.mean(inp_ss))}
    summary={"probe":"AE Gaussian occupancy streaming (reduced self-implemented, prev Gaussian state replaces prev-screen shortcut, lifespan-decayed occupancy)",
             "layer_mode":args.layer,"steps":args.steps,"seed":args.seed,
             "license":"UNVERIFIED - audit required before any external code/weights; this probe uses no external code/weights, structure reference only",
             "conditions":{"cache":"pcache 768x432 not native1920","composite":"no_feather/no_harmonic, observed fixed, hole+boundary(dilate9) gen only",
                           "anchors":f"{AW}x{AH} fixed centers; prev_g state color3+occ1+dyn1+lifespan1 from frame i-1 (detached, occ*=lifespan); shuffle_prev_gaussian shuffles prev source only, other branches correct", "cosine_fix":"base RGB in geo + xy0.5 + LayerNorm->centering + far InfoNCE 0.5 (AB/AC geometry cosine 0.99998)",
                           "semantic":"diagnostic branch only, instance/actor-box BLOCKED"},
             "diagnostics":diag,"hist_tail":hist[-5:],"arms_eval15":arms,
             "gate":{"target_ssim":0.6888,"fusion_ge_gate":arms["fusion"]["ssim"]>=0.6888,
                     "fusion_gt_remove":arms["fusion"]["ssim"]>arms["all_remove"]["ssim"],
                     "fusion_gt_shuffle":arms["fusion"]["ssim"]>arms["all_shuffle"]["ssim"],
                     "hole_mae_fusion":arms["fusion"]["hole_mae"]}}
    with open(os.path.join(args.out,"summary.json"),"w") as f: json.dump(summary,f,indent=1)
    print("SUMMARY",json.dumps(summary["arms_eval15"]),json.dumps(summary["gate"]),flush=True)
    # media (non-fatal, summary 먼저 기록됨)
    try:
        from PIL import Image
        media=os.path.join(args.out,"media"); os.makedirs(media,exist_ok=True)
        frames=os.path.join(media,"frames"); os.makedirs(frames,exist_ok=True)
        for j,i in enumerate(disp_idx):
            gt=np.asarray(mm["gt"][i]); fr=disp_finals[j]
            pair=np.concatenate([gt,fr],axis=1)
            Image.fromarray(pair).resize((1024,288)).save(os.path.join(frames,f"{j:03d}.png"))
        subprocess.run(["/usr/bin/ffmpeg","-y","-framerate","10","-i",os.path.join(frames,"%03d.png"),
                        "-c:v","libx264","-pix_fmt","yuv420p","-r","10","-movflags","+faststart",
                        os.path.join(media,"gt_vs_fusion.mp4")],check=True,capture_output=True)
        _,ef=evaluate(eval_idx[:6])
        tiles=[]
        for j,i in enumerate(eval_idx[:6]):
            tiles.append(np.concatenate([np.asarray(mm["gt"][i]),ef[j]],axis=1))
        contact=np.concatenate(tiles,axis=0)
        Image.fromarray(contact).resize((1024,288*3)).save(os.path.join(media,"contact.jpg"),quality=88)
        print("MEDIA_DONE",flush=True)
    except Exception as e:
        print("MEDIA_FAIL",repr(e),flush=True)
    with open(os.path.join(args.out,"report.md"),"w") as f:
        f.write(f"# AE안 probe layer={args.layer}\n\n```json\n{json.dumps(summary,indent=1)}\n```\n")
    return 0

if __name__=="__main__":
    sys.exit(main())
