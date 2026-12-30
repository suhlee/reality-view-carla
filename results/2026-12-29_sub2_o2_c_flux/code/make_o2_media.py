import os, subprocess, hashlib
from PIL import Image
OUT="/mnt/hdd/suhlee/c-flux-sd3-20261229/out_o2_flux"
rows=["town15_clear_frame_000010","town15_clear_frame_000124","town10_rain_frame_000064","town10_rain_frame_000121","town12_clear_frame_000034","town12_cloudy_frame_000199"]
imgs=[Image.open(os.path.join(OUT,f"pair_{r}_s0.7.png")) for r in rows]
sheet=Image.new("RGB",(1024,288*len(imgs)))
for i,im in enumerate(imgs): sheet.paste(im,(0,288*i))
sheet.save(os.path.join(OUT,"contact_gt_o2flux_s07.jpg"),quality=88)
# strength comparison: GT | s0.7 | s0.85 | s1.0 for 3 scenes, each panel 512x288 -> resize 384x216, total 1536x648
scenes=["town15_clear_frame_000010","town10_rain_frame_000064","town12_clear_frame_000034"]
sheet2=Image.new("RGB",(1536,216*len(scenes)))
for i,r in enumerate(scenes):
    gt=Image.open(os.path.join(OUT,f"pair_{r}_s0.7.png")).crop((0,0,512,288)).resize((384,216))
    sheet2.paste(gt,(0,216*i))
    for j,s in enumerate(["0.7","0.85","1.0"]):
        im=Image.open(os.path.join(OUT,f"pair_{r}_s{s}.png")).crop((512,0,1024,288)).resize((384,216))
        sheet2.paste(im,(384*(j+1),216*i))
sheet2.save(os.path.join(OUT,"contact_gt_o2flux_strengths.jpg"),quality=88)
# video from disp pair frames
frames=sorted([f for f in os.listdir(OUT) if f.startswith("pair_town10_disp_") and f.endswith("_s0.7.png")])
print("disp frames",len(frames),frames[0],frames[-1])
with open("/tmp/o2_frames.txt","w") as f:
    for fr in frames: f.write(f"file '{os.path.join(OUT,fr)}'\nduration 0.1\n")
    f.write(f"file '{os.path.join(OUT,frames[-1])}'\n")
subprocess.run(["ffmpeg","-y","-f","concat","-safe","0","-i","/tmp/o2_frames.txt","-r","10","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",os.path.join(OUT,"gt_vs_o2flux_s07_disp36.mp4")],check=True,capture_output=True)
for name in ["contact_gt_o2flux_s07.jpg","contact_gt_o2flux_strengths.jpg","gt_vs_o2flux_s07_disp36.mp4"]:
    p=os.path.join(OUT,name); data=open(p,"rb").read()
    print(name,len(data),hashlib.sha256(data).hexdigest())
