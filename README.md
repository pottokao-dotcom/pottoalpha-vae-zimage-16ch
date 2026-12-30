---
license: other
license_name: pottoalpha-community-license-1.0
license_link: LICENSE
base_model: Tongyi-MAI/Z-Image-Turbo
tags:
- vae
- rgba
- alpha
- transparency
- z-image
---

# PottoAlpha-VAE (Z-Image, 16-ch, 512 panel)

An RGBA autoencoder built on the **100% frozen, original Z-Image VAE**. This repository adds a small encoder and decoder (9.05M parameters) and a reader that recover straight-alpha RGBA.

## The base VAE stays frozen

- **No base weight is modified.** The original Z-Image VAE is loaded as released and used as is. It is not fine-tuned, not retrained and not included in this repository.
- **RGB behaviour is untouched.** Ordinary RGB images encode and decode through the base VAE exactly as before.
- **The existing ecosystem keeps working.** This is the main difference from RGBA autoencoders that retrain the VAE: the latent space is not replaced, so Z-Image checkpoints, LoRAs and pipelines built for it stay valid. Nothing has to be retrained for a new VAE.
- **Transparency lives in the same latent space.** Both latents below are 16-channel Z-Image latents. Decoding `z_main` with the plain Z-Image VAE gives the image composited on mid-gray.
- Other RGBA autoencoders in the table below retrain the VAE. This one does not.

## Latents

An RGBA image of size `H x W` is stored as two latents, both in the Z-Image latent space:

| latent | shape | content |
|---|---|---|
| `z_main` | `16 x H/8 x W/8` | the image |
| `z_panel` | `16 x H/16 x W/16` | a half-resolution alpha panel (+25% tokens) |

## Reconstruction on AIM-500

500 images, evaluated with the protocol used in the Qwen-Image-Layered paper (the AlphaVAE evaluation: composite on 9 background colours, save as JPEG quality 75, average the 7 categories with equal weight). All rows were measured by us with the same script; the two reference models were run from their released weights.

| model | base VAE | PSNR ↑ | SSIM ↑ | LPIPS ↓ | rFID ↓ | alpha MAE ↓ |
|---|---|---:|---:|---:|---:|---:|
| PottoAlpha-VAE 32-ch (weights not released) | FLUX.2 VAE, frozen | **39.60** | **0.9842** | 0.0135 | 3.77 | **0.0029** |
| **PottoAlpha-VAE 16-ch (this repo)** | Z-Image VAE, frozen | 39.12 | 0.9803 | 0.0162 | 3.93 | 0.0031 |
| Qwen-Image-Layered VAE | retrained | 38.73 | 0.9805 | **0.0119** | **3.13** | 0.0035 |
| AlphaVAE (FLUX) | retrained | 38.62 | 0.9803 | 0.0187 | 6.91 | 0.0048 |

PSNR by background colour (dB):

| model | gray | black | white | red | green | blue | yellow | cyan | magenta | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PottoAlpha-VAE 32-ch (weights not released) | **41.11** | **39.38** | **39.39** | **39.60** | **39.56** | **39.12** | **39.19** | **39.54** | **39.53** | **39.60** |
| **PottoAlpha-VAE 16-ch (this repo)** | 40.85 | 38.82 | 38.81 | 39.09 | 39.13 | 38.62 | 38.67 | 39.11 | 39.02 | 39.12 |
| Qwen-Image-Layered VAE | 40.06 | 38.42 | **39.16** | 38.48 | 38.47 | 38.22 | 38.56 | 38.68 | 38.53 | 38.73 |
| AlphaVAE (FLUX) | 40.75 | 38.64 | 38.05 | 38.70 | 38.80 | 37.96 | 38.26 | 38.30 | 38.13 | 38.62 |

The numbers were measured on CUDA with the base VAE in bfloat16 and the latents rounded to bfloat16.

The 32-ch row is the same design on the frozen FLUX.2 VAE. It is listed for reference only: its weights are not part of this release.

## Which base VAE, and what it works with

Each PottoAlpha-VAE is tied to one base VAE. Its latents are latents of that base VAE, so it fits the models that use that VAE and no others.

| PottoAlpha-VAE | built on | latent | models that use this base VAE | status |
|---|---|---|---|---|
| 16-ch (this repo) | Z-Image VAE (`Tongyi-MAI/Z-Image-Turbo`, subfolder `vae`), frozen | 16-ch, 8x | Z-Image; FLUX.1 family | released |
| 32-ch | FLUX.2 VAE, frozen | 32-ch, 8x | FLUX.2 family | scores only, weights not released |

- The Z-Image VAE is the FLUX.1 VAE: we compared the two weight files and every tensor of the Z-Image copy equals the FLUX.1 `ae.safetensors` rounded to bfloat16.
- The scores above for the 16-ch model were measured with the Z-Image copy of the VAE. Other copies of the same VAE have not been scored.
- This table is about the latent space. Models with a different VAE (for example SDXL, SD3 or Qwen-Image) are not supported.

## Example layer sets

![Layer sets: original, RGBA layer, alpha, foreground colour, new background](assets/layer_sets.jpg)

The kind of layered RGBA material this autoencoder is made to store: an original image, its RGBA layer, the alpha, the foreground colour, and the layer placed on a new background. These are example inputs shown for illustration. They are not reconstructions.

The same four sets as layered PSD files (2048 px, 6 layers each):

- arctic white fox: https://huggingface.co/pottokao/pottoalpha-vae-zimage-16ch/resolve/main/examples/arctic_white_fox_layers.psd
- courtyard portrait: https://huggingface.co/pottokao/pottoalpha-vae-zimage-16ch/resolve/main/examples/courtyard_portrait_layers.psd
- crystal cocktail: https://huggingface.co/pottokao/pottoalpha-vae-zimage-16ch/resolve/main/examples/crystal_cocktail_layers.psd
- afghan hound: https://huggingface.co/pottokao/pottoalpha-vae-zimage-16ch/resolve/main/examples/afghan_hound_layers.psd

## Usage

```bash
pip install -r requirements.txt
python scripts/roundtrip.py input.png output.png
```

```python
import torch
from pottoalpha_vae import PottoAlphaVAE

model = PottoAlphaVAE.from_pretrained("pottokao/pottoalpha-vae-zimage-16ch").to("cuda")

# rgb: [1, 3, H, W] straight colour, alpha: [1, 1, H, W], both in [0, 1]; H and W multiples of 16
z_main, z_panel = model.encode(rgb, alpha)
rgb_hat, alpha_hat = model.decode(z_main, z_panel)
```

The base VAE is downloaded from `Tongyi-MAI/Z-Image-Turbo` (subfolder `vae`). To use a local copy, pass it as `base_vae=`.

## Notes

- Image sides must be multiples of 16. The evaluation above was run at 1024 px.
- `decode(z_main)` without the panel also returns RGBA, at lower alpha accuracy.
- This repository contains the autoencoder only: inference code and weights.

## Files

| file | content |
|---|---|
| `pottoalpha_vae_zimage16_p512.safetensors` | encoder and decoder weights |
| `reader_table_p512.npz` | table used by the alpha reader |
| `config.json` | settings |
| `pottoalpha_vae/` | inference code |

The weights are hosted on Hugging Face (https://huggingface.co/pottokao/pottoalpha-vae-zimage-16ch) and are downloaded automatically by `from_pretrained`.

Direct download:

- weights: https://huggingface.co/pottokao/pottoalpha-vae-zimage-16ch/resolve/main/pottoalpha_vae_zimage16_p512.safetensors
- reader table: https://huggingface.co/pottokao/pottoalpha-vae-zimage-16ch/resolve/main/reader_table_p512.npz
- config: https://huggingface.co/pottokao/pottoalpha-vae-zimage-16ch/resolve/main/config.json

 The code is also on GitHub (https://github.com/pottokao-dotcom/pottoalpha-vae-zimage-16ch).

## License

- The code and weights in this repository are released under the **PottoAlpha Community License 1.0** (see `LICENSE`). In short: free for research and personal use, and free for commercial use by individuals and organisations with annual revenue below US$1,000,000. Above that, commercial use needs a separate licence; open a discussion on the model page.
- The Z-Image base VAE is not part of this repository. Get it from its official source and follow its licence (Apache-2.0).
- AIM-500 is used for evaluation only. No image from it is included here.
