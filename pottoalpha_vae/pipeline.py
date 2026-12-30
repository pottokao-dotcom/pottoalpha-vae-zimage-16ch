"""PottoAlpha-VAE: RGBA <-> (main latent, alpha-panel latent) on top of the unmodified Z-Image VAE."""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .model import TransDecoder, TransEncoder
from .reader import read_panel

BASE_VAE_REPO = os.environ.get("POTTOALPHA_BASE_VAE", "Tongyi-MAI/Z-Image-Turbo")


class PottoAlphaVAE(nn.Module):
    def __init__(self, base_vae, config: dict, table: dict):
        super().__init__()
        self.vae = base_vae.eval().requires_grad_(False)
        self.cfg = dict(config)
        self.table = {k: np.asarray(v) for k, v in table.items()}
        self.sf = float(self.vae.config.scaling_factor)
        self.sh = float(self.vae.config.shift_factor)
        c = int(self.vae.config.latent_channels)
        self.trans_enc = TransEncoder(latent_ch=c, max_delta=float(config["max_delta"]))
        self.trans_dec = TransDecoder(latent_ch=c, refiner_ch=int(config["refiner_ch"]))
        self.panel_block = int(config["panel_block"])

    @classmethod
    def from_pretrained(cls, path: str = "pottokao/pottoalpha-vae-zimage-16ch", base_vae=None, torch_dtype=torch.bfloat16):
        """`path`: a local folder, or a Hugging Face repo id, holding config.json, the weights and the reader table."""
        from safetensors.torch import load_file

        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download

            path = snapshot_download(path, allow_patterns=["config.json", "*.safetensors", "*.npz"])
        cfg = json.load(open(os.path.join(path, "config.json"), encoding="utf-8"))
        if base_vae is None:
            from diffusers import AutoencoderKL

            base_vae = AutoencoderKL.from_pretrained(BASE_VAE_REPO, subfolder="vae", torch_dtype=torch_dtype)
        table = dict(np.load(os.path.join(path, cfg["table_file"])))
        model = cls(base_vae, cfg, table)
        sd = load_file(os.path.join(path, cfg["weights_file"]))
        model.trans_enc.load_state_dict({k[10:]: v for k, v in sd.items() if k.startswith("trans_enc.")}, strict=True)
        model.trans_dec.load_state_dict({k[10:]: v for k, v in sd.items() if k.startswith("trans_dec.")}, strict=True)
        return model.eval()

    def _autocast(self, dev):
        return torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda" and self.vae.dtype == torch.bfloat16))

    def _enc(self, img01: torch.Tensor) -> torch.Tensor:
        x = (img01 * 2.0 - 1.0).to(self.vae.dtype)
        return ((self.vae.encode(x).latent_dist.mean - self.sh) * self.sf).float()

    def _dec(self, z: torch.Tensor) -> torch.Tensor:
        return self.vae.decode((z / self.sf + self.sh).to(self.vae.dtype)).sample

    @torch.no_grad()
    def encode(self, rgb01: torch.Tensor, alpha01: torch.Tensor, quantize_bf16: bool = True) -> tuple:
        """rgb01 [1,3,H,W] straight colour, alpha01 [1,1,H,W], both in [0,1]; H and W multiples of 16.
        Returns (z_main [1,16,H/8,W/8], z_panel [1,16,H/(8b),W/(8b)])."""
        H, W = alpha01.shape[-2:]
        if H % 16 or W % 16:
            raise ValueError(f"H and W must be multiples of 16, got {H}x{W}")
        rgb01, alpha01 = rgb01.float(), alpha01.float()
        with self._autocast(rgb01.device):
            i_mid = alpha01 * rgb01 + (1.0 - alpha01) * 0.5
            z_rgb = self._enc(i_mid)
            z_main = z_rgb + self.trans_enc(rgb01, alpha01, i_mid)
            z_panel = self._enc(Fn.avg_pool2d(alpha01, self.panel_block).repeat(1, 3, 1, 1))
        if quantize_bf16:
            z_main, z_panel = z_main.to(torch.bfloat16).float(), z_panel.to(torch.bfloat16).float()
        return z_main.float(), z_panel.float()

    @torch.no_grad()
    def decode(self, z_main: torch.Tensor, z_panel: torch.Tensor = None) -> tuple:
        """Returns (rgb01 straight colour, alpha01). Without z_panel only the main latent is read."""
        feats, hooks = [], []
        for i in range(4):
            hooks.append(self.vae.decoder.up_blocks[i].register_forward_hook(lambda _m, _i, out: feats.append(out)))
        try:
            with self._autocast(z_main.device):
                rgb_base = torch.clamp((self._dec(z_main).float() + 1.0) * 0.5, 0.0, 1.0)
                f0, a0 = self.trans_dec(z_main.float(), [f.float() for f in feats], rgb_base)
        finally:
            for h in hooks:
                h.remove()
        f0, a0 = f0.float(), a0.float()
        if z_panel is None:
            return f0, a0
        with self._autocast(z_main.device):
            a_panel = torch.clamp((self._dec(z_panel).float() + 1.0) * 0.5, 0.0, 1.0).mean(dim=1, keepdim=True)
        c = self.cfg
        return read_panel(f0, a0, rgb_base.float(), a_panel.float(), self.table, panel_block=self.panel_block,
                          gf_r=int(c["gf_r"]), gf_eps=float(c["gf_eps"]), gf_mix=float(c["gf_mix"]),
                          tau=float(c["tau"]), bp_steps=int(c["bp_steps"]))
