#!/usr/bin/env python3
"""Encode an RGBA image to latents and decode it back.

  python scripts/roundtrip.py input.png output.png
"""
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pottoalpha_vae import PottoAlphaVAE


def main():
    src, dst = sys.argv[1], sys.argv[2]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    local = here if any(f.endswith(".safetensors") for f in os.listdir(here)) else "pottokao/pottoalpha-vae-zimage-16ch"
    model = PottoAlphaVAE.from_pretrained(local, torch_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32).to(dev)

    rgba = np.asarray(Image.open(src).convert("RGBA"), np.float32) / 255.0
    h, w = rgba.shape[0] // 16 * 16, rgba.shape[1] // 16 * 16   # sides must be multiples of 16
    rgba = rgba[:h, :w]
    x = torch.from_numpy(rgba.transpose(2, 0, 1).copy())[None].to(dev)
    rgb, alpha = x[:, :3], x[:, 3:4]

    z_main, z_panel = model.encode(rgb, alpha)
    rgb_hat, alpha_hat = model.decode(z_main, z_panel)
    print("z_main", tuple(z_main.shape), "z_panel", tuple(z_panel.shape))

    def comp(f, a, bg):
        return a * f + (1.0 - a) * bg

    for name, bg in (("gray", 128 / 255), ("black", 0.0), ("white", 1.0)):
        mse = (comp(rgb_hat, alpha_hat, bg) - comp(rgb, alpha, bg)).pow(2).mean().clamp_min(1e-10)
        print(f"PSNR on {name}: {float(-10 * torch.log10(mse)):.2f} dB")
    print(f"alpha MAE: {float((alpha_hat - alpha).abs().mean()):.5f}")

    out = torch.cat([rgb_hat, alpha_hat], dim=1)[0].permute(1, 2, 0).cpu().numpy()
    Image.fromarray(np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)).save(dst)


if __name__ == "__main__":
    main()
