"""Reader that merges the decoded alpha panel into the full-resolution alpha.

Steps: two-level table lookup (8-px cells, then panel cells) -> back-projection onto pixels
-> optional colour guided filter (He et al. 2013) -> closed-form foreground colour.
"""
import numpy as np
import torch
import torch.nn.functional as Fn

G_VAL = 128.0 / 255.0
NB = 4


def _pm(x, k):
    h, w = x.shape
    return x.reshape(h // k, k, w // k, k).mean(axis=(1, 3))


def _pmax(x, k):
    h, w = x.shape
    return x.reshape(h // k, k, w // k, k).max(axis=(1, 3))


def _pmin(x, k):
    h, w = x.shape
    return x.reshape(h // k, k, w // k, k).min(axis=(1, 3))


def _up(x, k):
    return np.repeat(np.repeat(x, k, axis=0), k, axis=1)


def _lrange(x):
    p = np.pad(x, 1, mode="edge")
    st = np.stack([p[i:i + x.shape[0], j:j + x.shape[1]] for i in range(3) for j in range(3)])
    return st.max(0) - st.min(0)


def _cell_stats(F_np, A_np, p_np, b):
    q = 8 // b
    con = np.abs(A_np * F_np + (1.0 - A_np) * G_VAL - G_VAL).mean(axis=2)
    A2 = A_np[..., 0]
    B = dict(db=_pm(A2, b), d8=_pm(A2, 8), c8=_pm(con, 8), cb=_pm(con, b),
             mix8=(_pmax(A2, 8) > 0.02) & (_pmin(A2, 8) < 0.98))
    p8 = _pm(p_np, q)
    S = dict(pb=p_np, p8=p8, e8=_lrange(p8), eb=_lrange(p_np))
    S["g8"] = B["mix8"] | (np.abs(B["d8"] - p8) > 0.03)
    S["rd"], S["rp"] = B["db"] - _up(B["d8"], q), p_np - _up(p8, q)
    return B, S


def _lookup(feats, edges, tab):
    return tab[sum(np.digitize(v, edges[k]) * (NB ** k) for k, v in enumerate(feats))]


def _box(x: torch.Tensor, r: int) -> torch.Tensor:
    return Fn.avg_pool2d(Fn.pad(x, (r, r, r, r), mode="reflect"), 2 * r + 1, stride=1)


def guided_filter_rgb(I: torch.Tensor, p: torch.Tensor, r: int, eps: float) -> torch.Tensor:
    """3-channel colour guided filter (He et al. 2013)."""
    Ir, Ig, Ib = I[:, 0:1], I[:, 1:2], I[:, 2:3]
    mr, mg, mb, mp = _box(Ir, r), _box(Ig, r), _box(Ib, r), _box(p, r)
    vrr = _box(Ir * Ir, r) - mr * mr + eps
    vrg = _box(Ir * Ig, r) - mr * mg
    vrb = _box(Ir * Ib, r) - mr * mb
    vgg = _box(Ig * Ig, r) - mg * mg + eps
    vgb = _box(Ig * Ib, r) - mg * mb
    vbb = _box(Ib * Ib, r) - mb * mb + eps
    cr = _box(Ir * p, r) - mr * mp
    cg = _box(Ig * p, r) - mg * mp
    cb = _box(Ib * p, r) - mb * mp
    irr = vgg * vbb - vgb * vgb
    irg = vrb * vgb - vrg * vbb
    irb = vrg * vgb - vrb * vgg
    igg = vrr * vbb - vrb * vrb
    igb = vrb * vrg - vrr * vgb
    ibb = vrr * vgg - vrg * vrg
    det = (vrr * irr + vrg * irg + vrb * irb).clamp_min(1e-12)
    ar = (irr * cr + irg * cg + irb * cb) / det
    ag = (irg * cr + igg * cg + igb * cb) / det
    ab = (irb * cr + igb * cg + ibb * cb) / det
    B = mp - ar * mr - ag * mg - ab * mb
    return (_box(ar, r) * Ir + _box(ag, r) * Ig + _box(ab, r) * Ib + _box(B, r)).clamp(0.0, 1.0)


def read_panel(f0, a0, rgb_base, a_panel, table: dict, panel_block: int = 2,
               gf_r: int = 2, gf_eps: float = 1e-4, gf_mix: float = 0.4, tau: float = 0.05, bp_steps: int = 5):
    """f0 [1,3,H,W], a0 [1,1,H,W], rgb_base [1,3,H,W], a_panel [1,1,H/b,W/b] (float32) -> (F, alpha)."""
    b = int(panel_block)
    q = 8 // b
    dev = a0.device
    F_np = f0[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)
    A_np = a0[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)
    p_np = a_panel[0, 0].cpu().numpy().astype(np.float64)

    B, S = _cell_stats(F_np, A_np, p_np, b)
    k8 = _lookup((B["c8"], S["e8"], np.abs(B["d8"] - S["p8"])), [table["e8_0"], table["e8_1"], table["e8_2"]], table["tab8"])
    kb = _lookup((B["cb"], S["eb"], np.abs(S["rd"] - S["rp"])), [table["eb_0"], table["eb_1"], table["eb_2"]], table["tabb"])
    t8 = B["d8"] + k8 * (S["p8"] - B["d8"])
    tb = np.clip(_up(t8, q) + S["rd"] + kb * (S["rp"] - S["rd"]), 0.0, 1.0)
    gate = _up(S["g8"], q).astype(np.float32)

    tb_t = torch.from_numpy(tb.astype(np.float32))[None, None].to(dev)
    g_t = torch.from_numpy(gate)[None, None].to(dev)
    a = a0.clamp(0.0, 1.0)
    H, W = a.shape[-2:]
    g_px = Fn.interpolate(g_t, size=(H, W), mode="nearest")
    for _ in range(bp_steps):
        u = a * (1.0 - a) + 0.015
        w_px = u / Fn.interpolate(Fn.avg_pool2d(u, b).clamp_min(1e-4), size=(H, W), mode="nearest")
        diff = (tb_t - Fn.avg_pool2d(a, b)) * g_t
        a = torch.where(g_px > 0.5, (a + Fn.interpolate(diff, size=(H, W), mode="nearest") * w_px).clamp(0.0, 1.0), a)

    if gf_mix > 0.0:
        a_gf = guided_filter_rgb(rgb_base, a, r=gf_r, eps=gf_eps)
        a = ((1.0 - gf_mix) * a + gf_mix * a_gf).clamp(0.0, 1.0)
    cg0 = a0 * f0 + G_VAL * (1.0 - a0)
    tau2 = tau * tau
    f = torch.clamp(G_VAL + (a * (cg0 - G_VAL) + tau2 * (f0 - G_VAL)) / (a.pow(2) + tau2), 0.0, 1.0)
    return f, a
