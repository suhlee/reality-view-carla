import os, subprocess, glob
from PIL import Image, ImageDraw
base = os.path.expanduser("~/carla-work")
out = os.path.join(base, "b-pin-media"); os.makedirs(out, exist_ok=True)
ids = ["town15_clear_frame_000010","town15_clear_frame_000067","town10_rain_frame_000010",
       "town10_rain_frame_000103","town10_clear_frame_000010","town12_cloudy_frame_000298"]
cols = [("GT","b-pin-eval-controlnet","gt"),("BEV윤곽입력","b-pin-eval-controlnet","bev"),
        ("ControlNet 0.4291","b-pin-eval-controlnet","after"),("T2I-Adapter 0.4087","b-pin-eval-adapter","after")]
W,H,L = 384,216,22
sheet = Image.new("RGB",(W*len(cols), (H+L)*len(ids)+L),(20,20,20))
d = ImageDraw.Draw(sheet)
for j,(label,_,_) in enumerate(cols): d.text((j*W+6,4),label,fill=(255,255,0))
for i,pid in enumerate(ids):
    y = L+i*(H+L); d.text((6,y+2),pid,fill=(255,255,255))
    for j,(_,dirn,kind) in enumerate(cols):
        im = Image.open(os.path.join(base,dirn,f"{pid}_{kind}.png")).convert("RGB").resize((W,H))
        sheet.paste(im,(j*W,y+L))
sheet.save(os.path.join(out,"contact_sheet.jpg"),quality=88)
print("sheet",sheet.size)
for arm in ["controlnet","adapter"]:
    frames = sorted(glob.glob(os.path.join(base,f"b-pin-eval-{arm}-disp50/*_after.png")))
    assert len(frames)==50, (arm,len(frames))
    tmp = os.path.join(out,f"frames-{arm}"); os.makedirs(tmp,exist_ok=True)
    for n,f in enumerate(frames):
        gt = f.replace("_after.png","_gt.png")
        a = Image.open(gt).convert("RGB").resize((512,288))
        b = Image.open(f).convert("RGB").resize((512,288))
        c = Image.new("RGB",(1024,288)); c.paste(a,(0,0)); c.paste(b,(512,0))
        dd = ImageDraw.Draw(c); dd.text((8,6),"GT",fill=(255,255,0)); dd.text((520,6),arm,fill=(255,255,0))
        c.save(os.path.join(tmp,f"{n:03d}.jpg"),quality=90)
    subprocess.run(["ffmpeg","-y","-framerate","5","-i",os.path.join(tmp,"%03d.jpg"),
                    "-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",
                    os.path.join(out,f"gt_vs_bpin_{arm}.mp4")],check=True,capture_output=True)
    print(arm,"video done")
print(os.listdir(out))
