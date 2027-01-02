import re
s=open('azz_probe.py').read()
def rep(a,b,cnt=1):
    global s
    assert a in s, a[:80]
    s=s.replace(a,b,cnt)
rep('"""AE안 Gaussian occupancy streaming probe (자체 구현, reduced).',
    '"""Azz안 AF hole Gaussian + AB depth-anchor/time + AE prev-Gaussian 결합 (자체 구현 reduced, AE 복사+패치).')
rep('AH, AW = 54, 96          # anchor grid (고정 중심)\nRH, RW = 216, 384        # splat render 해상도',
    'AH, AW = 54, 96          # anchor grid 기본 (args로 축 변경)\nRH, RW = 216, 384        # splat render 해상도')
rep('''    ap.add_argument("--seed", type=int, default=1)''',
    '''    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cap", type=float, default=0.5)
    ap.add_argument("--aw", type=int, default=96); ap.add_argument("--ah", type=int, default=54)
    ap.add_argument("--semantic", type=int, default=0)  # 1=진단 전용 분리 팔
    ap.add_argument("--smoke", type=int, default=0)''')
rep('    args = ap.parse_args()',
    '''    args = ap.parse_args()
    global AH, AW; AH, AW = args.ah, args.aw
    if args.smoke: args.steps = min(args.steps, 30)''')
# batch: time+pose
rep('''        dn = np.stack([np.asarray(dino[i], np.float32) for i in src])  # B,4,8,14,384''',
    '''        dn = np.stack([np.asarray(dino[i], np.float32) for i in src])  # B,4,8,14,384
        b["time"] = torch.tensor([[(i%100)/100.0, 1.0] for i in idxs], device=dev)
        b["pose"] = torch.as_tensor(np.stack([np.asarray(mm["cam_pose"][i]) for i in src]), device=dev).mean(1)  # B,5 rig pose''')
# geometry depth centering (cosine fix)
rep('geo = self.geo(torch.cat([b["depth"], base_s*2-1, hole_s], 1))',
    'dep_c = (b["depth"]-b["depth"].mean(dim=(2,3),keepdim=True))*3\n            geo = self.geo(torch.cat([dep_c, base_s*2-1, hole_s], 1))')
# semantic off in main arms + cap scaling spatial channel
rep('''                if name in drop: t = torch.zeros_like(t)
                toks[name] = t''',
    '''                if name in drop or (name=="semantic" and not args.semantic): t = torch.zeros_like(t)
                toks[name] = t * args.cap  # 공간 채널 injection cap (위치 지도 형태 유지)''')
# Net: time/pose mlp, head 11ch
rep('self.head3 = nn.Conv2d(128,8,3,padding=1)',
    '''self.head3 = nn.Conv2d(128,11,3,padding=1)
            self.time_mlp = nn.Sequential(nn.Linear(7,64), nn.GELU(), nn.Linear(64,256))
            self.last_inj = 0.0''')
rep('''            h = F.gelu(self.head1(fused))
            if self.layer_on:
                g, be = self.film1(fused).chunk(2,1); h = h*(1+0.1*torch.tanh(g)) + 0.1*be
            h = F.gelu(self.head2(h))
            if self.layer_on:
                g, be = self.film2(fused).chunk(2,1); h = h*(1+0.1*torch.tanh(g)) + 0.1*be''',
    '''            h = F.gelu(self.head1(fused))
            if self.layer_on:
                for film in (self.film1, self.film2):
                    g, be = film(fused).chunk(2,1)
                    delta = h*(0.1*torch.tanh(g)) + 0.1*be
                    with torch.no_grad():
                        scale = (args.cap*h.pow(2).mean().sqrt()/delta.pow(2).mean().sqrt().clamp_min(1e-6)).clamp(max=1.0)
                    self.last_inj = float((delta*scale).pow(2).mean().sqrt()/h.pow(2).mean().sqrt().clamp_min(1e-6))
                    h = h + delta*scale
                    if film is self.film1:
                        tg, tb = self.time_mlp(torch.cat([b["time"], b["pose"]],1)).chunk(2,1)
                        h = h*(1+0.1*torch.tanh(tg)[:,:,None,None]) + 0.1*tb[:,:,None,None]
                        h = F.gelu(self.head2(h))''')
# render dxyz warp + lifespan cap
rep('''        dcolor = torch.tanh(out[:, :3])
        color_a = torch.clamp(base_a + dcolor, 0, 1)''',
    '''        dcolor = torch.tanh(out[:, :3])
        color_a = torch.clamp(base_a + dcolor, 0, 1)
        dxyz = torch.tanh(out[:,8:11])*0.05  # AB 깊이 앵커 중심 고정+Δxyz 잔차
        yy,xx = torch.meshgrid(torch.linspace(-1,1,AH,device=out.device),torch.linspace(-1,1,AW,device=out.device),indexing="ij")
        grid = torch.stack([xx[None]+dxyz[:,0], yy[None]+dxyz[:,1]],-1)
        color_a = F.grid_sample(color_a, grid, mode="bilinear", padding_mode="border", align_corners=True)''')
rep('opacity = torch.sigmoid(out[:,5:6])',
    'opacity = torch.sigmoid(out[:,5:6]+dxyz[:,2:3])')
rep('dyn = torch.sigmoid(out[:,6:7]); lifespan = torch.sigmoid(out[:,7:8])',
    'dyn = torch.sigmoid(out[:,6:7]); lifespan = 0.85*torch.sigmoid(out[:,7:8])  # 포화 방지 상한')
rep('''        return final, gen_full, repair, {"dyn_mean": float(dyn.mean()), "lifespan_mean": float(lifespan.mean()),
                                        "occ_mean": float(opacity.mean())}, state''',
    '''        return final, gen_full, repair, {"dyn_mean": float(dyn.mean()), "lifespan_mean": float(lifespan.mean()),
                                        "occ_mean": float(opacity.mean()), "dxyz_abs_mean": float(dxyz.abs().mean()),
                                        "inj_ratio": net.last_inj}, state''')
# ego-motion warp prev state (pose diff approx, rig-relative cache)
rep('''        decay=st[:,5:6]  # lifespan
        st=st.clone(); st[:,3:4]=st[:,3:4]*decay  # occupancy 감쇠''',
    '''        decay=st[:,5:6]  # lifespan (상한 0.85)
        st=st.clone(); st[:,3:4]=st[:,3:4]*decay  # occupancy 감쇠 강제
        # ego-motion warp 근사: cam_pose rig 상대값 차분으로 prev 상태 shift (속도 캐시 없음 라벨)
        cur=np.stack([np.asarray(mm["cam_pose"][i]) for i in idxs]).mean(1)
        prv=np.stack([np.asarray(mm["cam_pose"][max(i-1,0)]) for i in idxs]).mean(1)
        sh=np.clip((cur-prv)[:,:2]*2.0,-0.05,0.05)
        yy,xx=torch.meshgrid(torch.linspace(-1,1,st.shape[2],device=dev),torch.linspace(-1,1,st.shape[3],device=dev),indexing="ij")
        grid=torch.stack([xx[None]+torch.as_tensor(sh[:,0],device=dev,dtype=torch.float32)[:,None,None],
                          yy[None]+torch.as_tensor(sh[:,1],device=dev,dtype=torch.float32)[:,None,None]],-1)
        st=F.grid_sample(st,grid,mode="bilinear",padding_mode="border",align_corners=True)''')
# diag gate abort + grad ratio
rep('''    print("DIAG2", json.dumps({k:v for k,v in diag.items() if "overfit" in k}), flush=True)''',
    '''    print("DIAG2", json.dumps({k:v for k,v in diag.items() if "overfit" in k}), flush=True)
    gate_cos={k:v for k,v in diag.items() if k.endswith("_cosine_far") and not k.startswith("geometry") and not (k.startswith("semantic") and not args.semantic)}
    diag["gate_cosine_max"]=max(gate_cos.values()); diag["geometry_rig_constant_excluded"]=diag.get("geometry_cosine_far")
    diag["far_gap_cosine"]=1.0-diag["gate_cosine_max"]
    print("DIAG_GATE", json.dumps({"gate_cosine_max":diag["gate_cosine_max"],"geometry_cosine":diag["geometry_rig_constant_excluded"],
          "entropy_max":max(v for k,v in diag.items() if k.endswith("_entropy_norm")),"overfit8":diag.get("overfit8_reduction_frac"),
          "far_gap":diag["far_gap_cosine"]}), flush=True)
    if diag["gate_cosine_max"]>=0.99:
        print("DIAG_GATE_ABORT cosine>=0.99 본학습 금지", flush=True); return 5''')
# gate/ssim target + summary labels
s=s.replace('"target_ssim":0.6888','"target_ssim":0.7385')
s=s.replace('arms["fusion"]["ssim"]>=0.6888','arms["fusion"]["ssim"]>=0.7385')
rep('''    summary={"probe":"AE Gaussian occupancy streaming (reduced self-implemented, prev Gaussian state replaces prev-screen shortcut, lifespan-decayed occupancy)",
             "layer_mode":args.layer,"steps":args.steps,"seed":args.seed,''',
    '''    summary={"probe":"Azz AF hole Gaussian + AB depth-anchor dxyz/time/anchor-axis + AE prev-Gaussian state (reduced self-implemented)",
             "layer_mode":args.layer,"steps":args.steps,"seed":args.seed,"cap":args.cap,"anchor":f"{AW}x{AH}",
             "semantic_diag_arm":bool(args.semantic),''')
open('azz_probe.py','w').write(s)
print("PATCH_OK", len(s))
