#!/usr/bin/env python3
"""연속 프레임 동영상 샘플 (2026-12-17, 깜빡임 확인용).

busy13 연속 프레임에서 BEV 조건 | GT를 나란히 붙인 프레임 이미지를
만든다. mp4 인코딩은 ffmpeg가 맡는다. B안 생성 프레임은 장당 약
48초라 전 구간 생성이 비현실적이어서, 이 샘플은 기존 수집
프레임(BEV 조건/GT)의 시간 연속성만 보여준다.
"""
import argparse
import os

from PIL import Image, ImageDraw

from sdxl_prep import build_pair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--rig", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=30)
    ap.add_argument("--end", type=int, default=110)
    ap.add_argument("--step", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    n = 0
    for idx in range(args.start, args.end + 1, args.step):
        frame_dir = os.path.join(args.data_dir, f"frame_{idx:06d}")
        bev, _canny, gt = build_pair(frame_dir, args.rig, size=(640, 360))
        bev = bev.resize((360, 360), Image.LANCZOS)  # BEV는 정사각 복원
        canvas = Image.new("RGB", (1000, 400), (20, 20, 20))
        canvas.paste(bev, (0, 40))
        canvas.paste(gt, (360, 40))
        d = ImageDraw.Draw(canvas)
        d.text((10, 12), f"BEV condition  frame {idx}", fill=(255, 255, 255))
        d.text((370, 12), "GT (Reality View viewpoint)", fill=(255, 255, 255))
        canvas.save(os.path.join(args.out, f"seq_{n:04d}.jpg"), quality=88)
        n += 1
        print(idx, "done", flush=True)
    print(f"frames={n} out={args.out}")


if __name__ == "__main__":
    main()
