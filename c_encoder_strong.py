#!/usr/bin/env python3
"""(깊이센서) C안 인코더 강화: C직접(36x27) 형태에서 인코더만 강화.

배경: C직접 cond0.6 SSIM 0.4183, cond0 0.4111(조건 이득 +0.0072),
B안 0.4283, 게이트 B 대비 +0.01. 조밀 격자 72x54는 기각(0.3986,
조건 이득 소멸). 병목은 커버리지가 아니라 인코더 소비량으로 분리됨.

팔(각각 기존 C직접 대비 단일 변수):
- lr15x: 인코더 lr 5e-4 -> 7.5e-4 (LoRA lr2e-4, 2,424스텝, 크기 동일).
  먼저 시도한 lr 1e-3(2배)은 warmup 직후 step141에서 loss NaN으로
  발산해 중단했다(그 자체가 lr 상한 증거로 기록).
- wide: ResBlock 병목 1/4 -> 1/2 (인코더 약 20.5M -> 약 31M,
  lr/스텝 동일). 스테이지 채널(320/640/1280)과 헤드는 동일.
- steps2x: 2,424 -> 4,848스텝 (쌍당 8회 -> 16회, cosine 일정도
  전체 길이에 맞춰 늘어남이 이 변수의 일부, lr/크기 동일)

공통: prep /mnt/data/c-direct-prep 재사용(68채널, 36x27 직접 추출),
cache c-depth-cache 재사용, train 303쌍, seed0, warmup100,
평가 대표15 cond-scale 0/0.3/0.6/1.0 + 표시50 cond0.6.
시맨틱 GT 입력 없음. train/eval 루프는 c_depth_cond 재사용,
인코더 빌더만 교체한다.
"""
import argparse

import c_depth_cond
from c_cond_encoder import build_encoder as build_base_encoder


def build_wide_encoder(in_ch, div=2):
    """기존 인코더와 같은 구조, ResBlock 병목만 ch/div로 확대."""
    import torch.nn as nn
    import torch.nn.functional as F

    class ResBlock(nn.Module):
        def __init__(self, ch):
            super().__init__()
            mid = ch // div
            self.norm1 = nn.GroupNorm(8, ch)
            self.conv1 = nn.Conv2d(ch, mid, 1)
            self.norm2 = nn.GroupNorm(8, mid)
            self.conv2 = nn.Conv2d(mid, mid, 3, padding=1)
            self.norm3 = nn.GroupNorm(8, mid)
            self.conv3 = nn.Conv2d(mid, ch, 1)

        def forward(self, x):
            h = self.conv1(F.silu(self.norm1(x)))
            h = self.conv2(F.silu(self.norm2(h)))
            h = self.conv3(F.silu(self.norm3(h)))
            return x + h

    def zero_conv(ch):
        m = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(m.weight)
        nn.init.zeros_(m.bias)
        return m

    class CondEncoderWide(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(in_ch, 320, 3, stride=2, padding=1)
            self.s0 = nn.Sequential(ResBlock(320), ResBlock(320))
            self.down1 = nn.Conv2d(320, 640, 3, stride=2, padding=1)
            self.s1 = nn.Sequential(ResBlock(640), ResBlock(640))
            self.down2 = nn.Conv2d(640, 1280, 3, stride=2, padding=1)
            self.s2 = nn.Sequential(ResBlock(1280), ResBlock(1280))
            self.heads0 = nn.ModuleList([zero_conv(320)
                                         for _ in range(3)])
            self.head_d0 = zero_conv(320)
            self.heads1 = nn.ModuleList([zero_conv(640)
                                         for _ in range(2)])
            self.head_d1 = zero_conv(640)
            self.heads2 = nn.ModuleList([zero_conv(1280)
                                         for _ in range(2)])
            self.head_mid = zero_conv(1280)

        def forward(self, x, scale=1.0):
            s0 = self.s0(self.stem(x))
            s1 = self.s1(self.down1(s0))
            s2 = self.s2(self.down2(s1))
            down = [h(s0) for h in self.heads0]
            down.append(self.head_d0(F.avg_pool2d(s0, 2)))
            down += [h(s1) for h in self.heads1]
            down.append(self.head_d1(F.avg_pool2d(s1, 2)))
            down += [h(s2) for h in self.heads2]
            mid = self.head_mid(s2)
            if scale != 1.0:
                down = [d * scale for d in down]
                mid = mid * scale
            return down, mid

    return CondEncoderWide()


def patch_encoder(div):
    if div == 4:
        c_depth_cond.build_encoder = build_base_encoder
    else:
        c_depth_cond.build_encoder = (
            lambda in_ch=68: build_wide_encoder(in_ch, div=div))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--prep", required=True)
    tr.add_argument("--cache", required=True)
    tr.add_argument("--model", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--steps", type=int, default=2424)
    tr.add_argument("--lr-lora", type=float, default=2e-4)
    tr.add_argument("--lr-enc", type=float, default=5e-4)
    tr.add_argument("--warmup", type=int, default=100)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--enc-div", type=int, default=4)
    ev = sub.add_parser("eval")
    ev.add_argument("--dataset", required=True)
    ev.add_argument("--prep", required=True)
    ev.add_argument("--cache", required=True)
    ev.add_argument("--model", required=True)
    ev.add_argument("--train-out", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--pair-ids", default="")
    ev.add_argument("--n-town15", type=int, default=6)
    ev.add_argument("--n-rain", type=int, default=6)
    ev.add_argument("--n-train", type=int, default=3)
    ev.add_argument("--steps", type=int, default=20)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--cond-scale", type=float, default=0.6)
    ev.add_argument("--guidance", type=float, default=7.0)
    ev.add_argument("--enc-div", type=int, default=4)
    args = p.parse_args()
    patch_encoder(args.enc_div)
    if args.cmd == "train":
        c_depth_cond.cmd_train(args)
    else:
        c_depth_cond.cmd_eval(args)


if __name__ == "__main__":
    main()
