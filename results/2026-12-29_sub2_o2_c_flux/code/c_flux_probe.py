#!/usr/bin/env python3
"""C FLUX probe: 68ch BEV cond -> CNN tokens appended to text tokens.
FLUX.1-schnell frozen, cond encoder only trained. Flow-matching loss.
Eval cond on/off on eval split (first 15). Probe, not full training.
"""
import json, os, math, random
import numpy as np
from PIL import Image

ROOT = "/mnt/hdd/suhlee/c-flux-sd3-20261229"
DATA = os.path.join(ROOT, "c-flux-data")
OUT = os.path.join(ROOT, "out_c_flux")
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("SSL_CERT_FILE", os.path.join(ROOT, "ca-bundle-lge.pem"))
os.environ.setdefault("REQUESTS_CA_BUNDLE", os.path.join(ROOT, "ca-bundle-lge.pem"))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "hf-cache"))
W, H = 512, 288
STEPS = int(os.environ.get("C_FLUX_STEPS", "800"))

def ssim(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    ma, mb = a.mean(), b.mean(); va, vb = a.var(), b.var()
    cov = ((a - ma) * (b - mb)).mean()
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float((2 * ma * mb + c1) * (2 * cov + c2) / ((ma**2 + mb**2 + c1) * (va + vb + c2)))

def main():
    import torch, torch.nn as nn, torch.nn.functional as F
    from diffusers import FluxPipeline
    dev = "cuda"
    pairs = json.load(open(os.path.join(DATA, "pairs.json")))
    cond = np.load(os.path.join(DATA, "cond68.npy"), mmap_mode="r")
    train = [i for i, p in enumerate(pairs) if p["split"] == "train" and p["gt_ok"]]
    evali = [i for i, p in enumerate(pairs) if p["split"] != "train" and p["gt_ok"]][:15]
    print(f"train={len(train)} eval={len(evali)} cond={cond.shape}", flush=True)

    pipe = FluxPipeline.from_pretrained("unsloth/FLUX.1-schnell",
                                        torch_dtype=torch.bfloat16).to(dev)
    pipe.set_progress_bar_config(disable=True)
    prompt = ("third person view of a car driving on a city street, seen from "
              "behind and above, photorealistic")
    with torch.no_grad():
        text_emb, pooled, _ = pipe.encode_prompt(prompt, prompt_2=prompt,
                                                 max_sequence_length=256)
    # free text encoders
    pipe.text_encoder = None; pipe.text_encoder_2 = None
    torch.cuda.empty_cache()
    tr = pipe.transformer
    tr.requires_grad_(False)
    vae = pipe.vae; vae.requires_grad_(False)

    class CondEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(68, 128, 3, 2, 1), nn.SiLU(),
                nn.Conv2d(128, 256, 3, 2, 1), nn.SiLU(),
                nn.Conv2d(256, 512, 3, 2, 1), nn.SiLU(),
                nn.Conv2d(512, 1024, 3, 2, 1), nn.SiLU())
            self.proj = nn.Linear(1024, 4096)
            nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        def forward(self, x):  # (B,68,72,128) -> (B, 5*8=40, 4096) approx
            h = self.net(x.float())
            h = h.flatten(2).transpose(1, 2)
            return self.proj(h).to(torch.bfloat16)
    enc = CondEnc().to(dev)
    opt = torch.optim.AdamW(enc.parameters(), lr=1e-4, weight_decay=0.0)
    rng = random.Random(0)

    def gt_latent(i):
        im = Image.open(os.path.join(DATA, "gt", pairs[i]["id"] + ".jpg")).convert("RGB").resize((W, H))
        x = torch.from_numpy(np.asarray(im)).to(dev).permute(2, 0, 1)[None].float() / 127.5 - 1
        with torch.no_grad():
            lat = vae.encode(x.to(torch.bfloat16)).latent_dist.mode()
            lat = (lat - vae.config.shift_factor) * vae.config.scaling_factor
        return lat  # (1,16,36,64)

    def pack(lat):  # (B,16,h,w) -> tokens (B,(h/2)*(w/2),64)
        b, c, h, w = lat.shape
        return lat.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, (h // 2) * (w // 2), c * 4)
    def unpack(tok, h, w):
        b = tok.shape[0]
        return tok.view(b, h // 2, w // 2, 16, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(b, 16, h, w)

    img_ids = pipe._prepare_latent_image_ids(1, H // 16, W // 16, dev, torch.bfloat16)
    losses = []
    for step in range(STEPS):
        i = rng.choice(train)
        lat = gt_latent(i)
        noise = torch.randn_like(lat)
        sigma = torch.rand(1, device=dev).item()
        noisy = (1 - sigma) * lat + sigma * noise
        target = pack(noise - lat)
        c = torch.from_numpy(np.asarray(cond[i], dtype=np.float32))[None].to(dev)
        cond_tok = enc(c)
        enc_h = torch.cat([text_emb, cond_tok], dim=1)
        txt_ids = torch.zeros((enc_h.shape[1], 3), device=dev, dtype=torch.bfloat16)
        out = tr(hidden_states=pack(noisy), encoder_hidden_states=enc_h,
                 pooled_projections=pooled, timestep=torch.tensor([sigma], device=dev),
                 img_ids=img_ids, txt_ids=txt_ids, guidance=None,
                 return_dict=False)[0]
        loss = F.mse_loss(out.float(), target.float())
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
        if step % 50 == 0:
            print(f"step {step} loss {np.mean(losses[-50:]):.4f}", flush=True)
    torch.save(enc.state_dict(), os.path.join(OUT, "cond_encoder.pt"))

    def sample(i, use_cond, seed=0):
        g = torch.Generator(dev).manual_seed(seed)
        lat = torch.randn((1, 16, H // 8, W // 8), device=dev,
                          dtype=torch.bfloat16, generator=g)
        if use_cond:
            c = torch.from_numpy(np.asarray(cond[i], dtype=np.float32))[None].to(dev)
            with torch.no_grad():
                enc_h = torch.cat([text_emb, enc(c)], dim=1)
        else:
            enc_h = text_emb
        txt_ids = torch.zeros((enc_h.shape[1], 3), device=dev, dtype=torch.bfloat16)
        sigmas = [1.0, 0.75, 0.5, 0.25, 0.0]
        with torch.no_grad():
            for a, b in zip(sigmas[:-1], sigmas[1:]):
                v = tr(hidden_states=pack(lat), encoder_hidden_states=enc_h,
                       pooled_projections=pooled,
                       timestep=torch.tensor([a], device=dev),
                       img_ids=img_ids, txt_ids=txt_ids, guidance=None,
                       return_dict=False)[0]
                lat = lat + (b - a) * unpack(v, H // 8, W // 8)
            img = vae.decode(lat / vae.config.scaling_factor + vae.config.shift_factor,
                             return_dict=False)[0]
        arr = ((img[0].float().cpu().permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    rows = []
    for i in evali:
        gt = Image.open(os.path.join(DATA, "gt", pairs[i]["id"] + ".jpg")).convert("RGB").resize((W, H))
        on = sample(i, True); off = sample(i, False)
        on.save(os.path.join(OUT, pairs[i]["id"] + "_cond_on.png"))
        off.save(os.path.join(OUT, pairs[i]["id"] + "_cond_off.png"))
        rows.append({"id": pairs[i]["id"],
                     "ssim_on": round(ssim(np.asarray(on), np.asarray(gt)), 4),
                     "ssim_off": round(ssim(np.asarray(off), np.asarray(gt)), 4)})
        print(rows[-1], flush=True)
    summary = {"steps": STEPS, "loss_first50": round(float(np.mean(losses[:50])), 4),
               "loss_last50": round(float(np.mean(losses[-50:])), 4),
               "eval_ssim_on": round(float(np.mean([r["ssim_on"] for r in rows])), 4),
               "eval_ssim_off": round(float(np.mean([r["ssim_off"] for r in rows])), 4),
               "rows": rows}
    json.dump(summary, open(os.path.join(OUT, "summary_c_flux.json"), "w"),
              ensure_ascii=False, indent=1)
    print("C_FLUX_DONE", json.dumps({k: summary[k] for k in summary if k != "rows"}))

if __name__ == "__main__":
    main()
