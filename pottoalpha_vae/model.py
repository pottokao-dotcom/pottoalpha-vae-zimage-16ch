"""Learned parts of PottoAlpha-VAE (16-ch). The Z-Image base VAE is used unmodified.

TransEncoder: [F*alpha, alpha, gray composite] -> small bounded latent offset.
TransDecoder: latent + frozen-decoder features + decoded RGB -> straight RGB and alpha.
"""
import torch
import torch.nn as nn
import torch.nn.functional as Fn


def _gn(ch: int) -> nn.GroupNorm:
    g = 32 if ch % 32 == 0 else (16 if ch % 16 == 0 else 8)
    return nn.GroupNorm(g, ch, eps=1e-5)


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.n1 = _gn(c_in)
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.n2 = _gn(c_out)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c1(Fn.silu(self.n1(x)))
        h = self.c2(Fn.silu(self.n2(h)))
        return h + self.skip(x)


class TransEncoder(nn.Module):
    """Stride-8 encoder: [F_premultiplied(3), alpha(1), gray composite(3)] -> bounded latent offset."""

    def __init__(self, latent_ch: int = 16, max_delta: float = 1.5):
        super().__init__()
        self.max_delta = float(max_delta)
        self.stem = nn.Conv2d(7, 64, 3, padding=1)
        self.d1 = nn.Sequential(ResBlock(64, 64), nn.Conv2d(64, 128, 3, stride=2, padding=1), ResBlock(128, 128))
        self.d2 = nn.Sequential(nn.Conv2d(128, 192, 3, stride=2, padding=1), ResBlock(192, 192))
        self.d3 = nn.Sequential(nn.Conv2d(192, 256, 3, stride=2, padding=1), ResBlock(256, 256), ResBlock(256, 256))
        self.norm_out = _gn(256)
        self.head = nn.Conv2d(256, latent_ch, 3, padding=1)

    def forward(self, f_straight01: torch.Tensor, alpha01: torch.Tensor, i_midgray01: torch.Tensor) -> torch.Tensor:
        f_pm = f_straight01 * alpha01
        inp = torch.cat([f_pm * 2.0 - 1.0, alpha01 * 2.0 - 1.0, i_midgray01 * 2.0 - 1.0], dim=1)
        h = self.d3(self.d2(self.d1(self.stem(inp))))
        raw = self.head(Fn.silu(self.norm_out(h)))
        return self.max_delta * torch.tanh(raw / self.max_delta)


class TransDecoder(nn.Module):
    """Decoder head reading the latent, four frozen-decoder feature maps and the decoded RGB."""

    def __init__(self, latent_ch: int = 16, refiner_ch: int = 128):
        super().__init__()
        # Frozen AutoencoderKL decoder up_blocks output channels: [512 @ H/4, 512 @ H/2, 256 @ H, 128 @ H]
        self.z_in = nn.Sequential(nn.Conv2d(latent_ch, 192, 3, padding=1), ResBlock(192, 192))
        self.p0 = nn.Conv2d(512, 128, 1)
        self.u1 = ResBlock(192 + 128, 192)
        self.p1 = nn.Conv2d(512, 128, 1)
        self.u2 = ResBlock(192 + 128, 128)
        self.p2 = nn.Conv2d(256, 64, 1)
        self.p3 = nn.Conv2d(128, 64, 1)
        self.u3 = nn.Sequential(nn.Conv2d(128 + 64 + 64 + 3, 96, 3, padding=1), ResBlock(96, 96), ResBlock(96, 64))
        self.norm_out = _gn(64)
        self.head_rgb = nn.Conv2d(64, 3, 3, padding=1)
        self.head_alpha = nn.Conv2d(64, 1, 3, padding=1)
        rc = int(refiner_ch)
        self.refiner = nn.Sequential(
            nn.Conv2d(64 + 3 + 1 + 3, rc, 3, padding=1),
            ResBlock(rc, rc), ResBlock(rc, rc), ResBlock(rc, rc),
            _gn(rc), nn.SiLU(), nn.Conv2d(rc, 4, 3, padding=1),
        )
        # Edge refiner input (144 ch): h(64) + p3(64) + rgb(3) + dx(3) + dy(3) + gmag(1) + a(1) + ax(1) + ay(1) + f(3)
        self.edge_ref = nn.ModuleDict({
            "in_conv": nn.Conv2d(144, 96, 3, padding=1),
            "b1": ResBlock(96, 96),
            "down": nn.Conv2d(96, 128, 3, stride=2, padding=1),
            "b_mid": ResBlock(128, 128),
            "fuse": nn.Conv2d(96 + 128, 96, 1),
            "b2": ResBlock(96, 96),
            "b3": ResBlock(96, 96),
            "out": nn.Sequential(_gn(96), nn.SiLU(), nn.Conv2d(96, 4, 3, padding=1)),
        })

    def forward(self, z: torch.Tensor, dec_feats: list, rgb_base01: torch.Tensor) -> tuple:
        f0, f1, f2, f3 = dec_feats
        h = self.z_in(z)
        h = Fn.interpolate(h, size=f0.shape[-2:], mode="bilinear", align_corners=False)
        h = self.u1(torch.cat([h, self.p0(f0)], dim=1))
        h = Fn.interpolate(h, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        h = self.u2(torch.cat([h, self.p1(f1)], dim=1))
        h = Fn.interpolate(h, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        f2_up = Fn.interpolate(f2, size=f3.shape[-2:], mode="bilinear", align_corners=False) if f2.shape[-2:] != f3.shape[-2:] else f2
        h = self.u3(torch.cat([h, self.p2(f2_up), self.p3(f3), rgb_base01 * 2.0 - 1.0], dim=1))
        h = Fn.silu(self.norm_out(h))
        delta_rgb = self.head_rgb(h)
        alpha_logit = self.head_alpha(h)

        a0 = torch.sigmoid(alpha_logit)
        f_cf = torch.clamp(rgb_base01 + (a0 * (1.0 - a0) / (a0 * a0 + 0.0025)) * (rgb_base01 - 0.5), 0.0, 1.0)
        ref_out = self.refiner(torch.cat([h, rgb_base01 * 2.0 - 1.0, a0 * 2.0 - 1.0, f_cf * 2.0 - 1.0], dim=1))
        delta_rgb = delta_rgb + ref_out[:, :3]
        alpha_logit = alpha_logit + ref_out[:, 3:4]

        dx = Fn.pad(rgb_base01[:, :, :, 2:] - rgb_base01[:, :, :, :-2], (1, 1, 0, 0))
        dy = Fn.pad(rgb_base01[:, :, 2:, :] - rgb_base01[:, :, :-2, :], (0, 0, 1, 1))
        gmag = torch.sqrt(dx.pow(2).mean(dim=1, keepdim=True) + dy.pow(2).mean(dim=1, keepdim=True) + 1e-6) * 2.0
        a1 = torch.sigmoid(alpha_logit)
        ax = Fn.pad(a1[:, :, :, 2:] - a1[:, :, :, :-2], (1, 1, 0, 0))
        ay = Fn.pad(a1[:, :, 2:, :] - a1[:, :, :-2, :], (0, 0, 1, 1))
        f1c = torch.clamp(rgb_base01 + delta_rgb, 0.0, 1.0)
        er_in = torch.cat([h, self.p3(f3), rgb_base01 * 2.0 - 1.0, dx, dy, gmag, a1 * 2.0 - 1.0, ax, ay, f1c * 2.0 - 1.0], dim=1)
        e1 = self.edge_ref["b1"](self.edge_ref["in_conv"](er_in))
        em = self.edge_ref["b_mid"](self.edge_ref["down"](e1))
        em_up = Fn.interpolate(em, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        ef = self.edge_ref["b3"](self.edge_ref["b2"](self.edge_ref["fuse"](torch.cat([e1, em_up], dim=1))))
        bd_gate = (Fn.max_pool2d(a1 * (1.0 - a1), kernel_size=11, stride=1, padding=5) * 8.0 + 0.03).clamp(0.0, 1.0)
        er_out = self.edge_ref["out"](ef) * bd_gate
        delta_rgb = delta_rgb + er_out[:, :3]
        alpha_logit = alpha_logit + er_out[:, 3:4]
        return torch.clamp(rgb_base01 + delta_rgb, 0.0, 1.0), torch.sigmoid(alpha_logit)
