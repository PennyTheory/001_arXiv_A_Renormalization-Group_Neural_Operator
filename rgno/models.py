"""
models.py — the Renormalization-Group Neural Operator (RG-NO) and an FNO baseline.

Key contrast
------------
* FNO SpectralConv keeps modes |k|<m with an INDEPENDENT complex weight per mode
  (k1,k2).  Weights for |k|>m simply do not exist -> the operator is
  scale-DEPENDENT and blind to any octave finer than it saw in training.

* RG-NO SpectralConv ties one complex C x C weight per scale-invariant tile
  (phi-bin, theta-bin), phi = frac(log2|k|) being the *intra-octave* radius.
  The SAME weights act in every octave -> the operator is dilation- (scale-)
  EQUIVARIANT and, being a fixed point of the RG semigroup, it extends unchanged
  to the finer octaves that appear only at higher resolution.  Its parameter
  count is independent of resolution.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from .spectral import octave_tiles


# --------------------------------------------------------------------------- #
#  FNO spectral convolution (scale-dependent baseline)
# --------------------------------------------------------------------------- #
class SpectralConv2d(nn.Module):
    def __init__(self, cin, cout, modes):
        super().__init__()
        self.modes = modes
        s = 1.0 / (cin * cout) ** 0.5
        # two corners of the rfft2 half-spectrum
        self.w1 = nn.Parameter(s * torch.randn(cin, cout, modes, modes, 2))
        self.w2 = nn.Parameter(s * torch.randn(cin, cout, modes, modes, 2))

    def _mul(self, x, w):
        wc = torch.view_as_complex(w.contiguous())
        return torch.einsum("bcxy,coxy->boxy", x, wc)

    def forward(self, x):
        B, C, N, _ = x.shape
        xh = torch.fft.rfft2(x)
        out = torch.zeros(B, self.w1.shape[1], N, N//2+1, dtype=torch.cfloat, device=x.device)
        m = self.modes
        out[:, :, :m, :m] = self._mul(xh[:, :, :m, :m], self.w1)
        out[:, :, -m:, :m] = self._mul(xh[:, :, -m:, :m], self.w2)
        return torch.fft.irfft2(out, s=(N, N))


# --------------------------------------------------------------------------- #
#  RG-NO spectral convolution (scale-equivariant, octave-tied)
# --------------------------------------------------------------------------- #
class RGSpectralConv2d(nn.Module):
    """Octave-tiled spectral conv.  tie_octaves=True -> weights shared across
    octaves (scale-equivariant, the RG fixed point).  tie_octaves=False ->
    independent weights per octave (the ablation: same architecture, NOT
    scale-equivariant)."""
    def __init__(self, cin, cout, n_phi=8, n_theta=8, tie_octaves=True, n_oct=6,
                 spectral_norm=False):
        super().__init__()
        self.cin, self.cout = cin, cout
        self.n_phi, self.n_theta = n_phi, n_theta
        self.tie, self.n_oct = tie_octaves, n_oct
        self.spectral_norm = spectral_norm          # per-tile ||W_tau||_2 <= 1 for the isolated multiplier
        self.T = n_phi * n_theta
        s = 1.0 / (cin * cout) ** 0.5
        ntiles = self.T if tie_octaves else self.T * n_oct
        self.W = nn.Parameter(s * torch.randn(ntiles, cout, cin, 2))
        self._cache = {}

    def _tiles(self, N, device):
        key = (N, str(device))
        if key not in self._cache:
            tile, keep, kmag, octave = octave_tiles(N, kmax_modes=N//2, n_phi=self.n_phi,
                                                    n_theta=self.n_theta, device=device)
            tk = tile[keep]
            if not self.tie:
                oc = octave[keep].clamp(max=self.n_oct-1)
                tk = oc * self.T + tk
            self._cache[key] = (keep, tk)
        return self._cache[key]

    def _weights(self):
        """Complex tile weights, optionally normalized to operator 2-norm <= 1.

        This makes the isolated octave-tied multiplier non-expansive at every octave;
        it does not certify the surrounding nonlinear residual block.
        """
        Wc = torch.view_as_complex(self.W.contiguous())          # (ntiles, cout, cin)
        if self.spectral_norm:
            sn = torch.linalg.matrix_norm(Wc, ord=2)             # per-tile spectral norm
            Wc = Wc / sn.clamp_min(1.0).view(-1, 1, 1)           # scale down only if >1 (non-expansive)
        return Wc

    def forward(self, x):
        B, C, N, _ = x.shape
        xh = torch.fft.rfft2(x)
        Wc = self._weights()
        keep, tile_kept = self._tiles(N, x.device)
        x_modes = xh[:, :, keep]                                 # (B, cin, n_kept)
        Wm = Wc[tile_kept]                                       # (n_kept, cout, cin)
        out_modes = torch.einsum("noc,bcn->bon", Wm, x_modes)
        out = torch.zeros(B, self.cout, N, N//2+1, dtype=torch.cfloat, device=x.device)
        out[:, :, keep] = out_modes
        return torch.fft.irfft2(out, s=(N, N))


# --------------------------------------------------------------------------- #
#  Operator wrapper (shared lifting/projection + residual spectral layers)
# --------------------------------------------------------------------------- #
class NeuralOperator(nn.Module):
    """kind in {'rgno' (tied, scale-equivariant), 'rgno_untied' (ablation),
    'fno' (mode-capped baseline)}."""
    def __init__(self, kind="rgno", width=32, depth=4, modes=20, n_phi=8, n_theta=8,
                 spectral_norm=False):
        super().__init__()
        self.kind = kind
        self.lift = nn.Conv2d(1, width, 1)
        self.spec = nn.ModuleList()
        self.point = nn.ModuleList()
        for _ in range(depth):
            if kind.startswith("rgno"):
                self.spec.append(RGSpectralConv2d(width, width, n_phi, n_theta,
                                                  tie_octaves=(kind == "rgno"),
                                                  spectral_norm=spectral_norm))
            else:
                self.spec.append(SpectralConv2d(width, width, modes))
            self.point.append(nn.Conv2d(width, width, 1))
        self.proj = nn.Sequential(nn.Conv2d(width, 128, 1), nn.GELU(), nn.Conv2d(128, 1, 1))

    def forward(self, x):                                        # x: (B,1,N,N)
        h = self.lift(x)
        for sp, pt in zip(self.spec, self.point):
            h = h + torch.nn.functional.gelu(sp(h) + pt(h))      # residual, discretization-agnostic
        return self.proj(h)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class UNet(nn.Module):
    """Physical-space convolutional baseline (encoder-decoder)."""
    def __init__(self, width=32):
        super().__init__()
        C = width
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GELU(),
                                            nn.Conv2d(o, o, 3, padding=1), nn.GELU())
        self.e1 = blk(1, C); self.e2 = blk(C, 2*C); self.e3 = blk(2*C, 4*C)
        self.pool = nn.AvgPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.d2 = blk(4*C+2*C, 2*C); self.d1 = blk(2*C+C, C)
        self.out = nn.Conv2d(C, 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
        d2 = self.d2(torch.cat([self.up(e3), e2], 1))
        d1 = self.d1(torch.cat([self.up(d2), e1], 1))
        return self.out(d1)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
#  3D operators (isotropic radial octaves)
# --------------------------------------------------------------------------- #
from .spectral import octave_tiles3d


class SpectralConv3d(nn.Module):
    def __init__(self, cin, cout, modes):
        super().__init__()
        self.m = modes; s = 1.0/(cin*cout)**0.5
        # 4 corner blocks of the rfftn half-spectrum
        self.w = nn.Parameter(s*torch.randn(4, cin, cout, modes, modes, modes, 2))

    def _mul(self, x, w):
        return torch.einsum("bcxyz,coxyz->boxyz", x, torch.view_as_complex(w.contiguous()))

    def forward(self, x):
        B, C, N = x.shape[0], x.shape[1], x.shape[-1]
        xh = torch.fft.rfftn(x, dim=(2, 3, 4)); m = self.m
        out = torch.zeros(B, self.w.shape[2], N, N, N//2+1, dtype=torch.cfloat, device=x.device)
        out[:, :, :m, :m, :m] = self._mul(xh[:, :, :m, :m, :m], self.w[0])
        out[:, :, -m:, :m, :m] = self._mul(xh[:, :, -m:, :m, :m], self.w[1])
        out[:, :, :m, -m:, :m] = self._mul(xh[:, :, :m, -m:, :m], self.w[2])
        out[:, :, -m:, -m:, :m] = self._mul(xh[:, :, -m:, -m:, :m], self.w[3])
        return torch.fft.irfftn(out, s=(N, N, N), dim=(2, 3, 4))


class RGSpectralConv3d(nn.Module):
    def __init__(self, cin, cout, n_phi=8, tie_octaves=True, n_oct=6):
        super().__init__()
        self.cin, self.cout, self.n_phi = cin, cout, n_phi
        self.tie, self.n_oct = tie_octaves, n_oct
        s = 1.0/(cin*cout)**0.5
        nt = n_phi if tie_octaves else n_phi*n_oct
        self.W = nn.Parameter(s*torch.randn(nt, cout, cin, 2)); self._c = {}

    def _tiles(self, N, dev):
        key = (N, str(dev))
        if key not in self._c:
            tile, keep, kmag, octv = octave_tiles3d(N, self.n_phi, dev)
            tk = tile[keep]
            if not self.tie:
                tk = octv[keep].clamp(max=self.n_oct-1)*self.n_phi + tk
            self._c[key] = (keep, tk)
        return self._c[key]

    def forward(self, x):
        B, C, N = x.shape[0], x.shape[1], x.shape[-1]
        xh = torch.fft.rfftn(x, dim=(2, 3, 4))
        Wc = torch.view_as_complex(self.W.contiguous())
        keep, tk = self._tiles(N, x.device)
        xm = xh[:, :, keep]
        out_m = torch.einsum("noc,bcn->bon", Wc[tk], xm)
        out = torch.zeros(B, self.cout, N, N, N//2+1, dtype=torch.cfloat, device=x.device)
        out[:, :, keep] = out_m
        return torch.fft.irfftn(out, s=(N, N, N), dim=(2, 3, 4))


class NeuralOperator3d(nn.Module):
    def __init__(self, kind="rgno", cin=3, width=24, depth=4, modes=12, n_phi=8):
        super().__init__()
        self.kind = kind
        self.lift = nn.Conv3d(cin, width, 1)
        self.spec = nn.ModuleList(); self.point = nn.ModuleList()
        for _ in range(depth):
            if kind.startswith("rgno"):
                self.spec.append(RGSpectralConv3d(width, width, n_phi, tie_octaves=(kind == "rgno")))
            else:
                self.spec.append(SpectralConv3d(width, width, modes))
            self.point.append(nn.Conv3d(width, width, 1))
        self.proj = nn.Sequential(nn.Conv3d(width, 64, 1), nn.GELU(), nn.Conv3d(64, cin, 1))

    def forward(self, x):
        h = self.lift(x)
        for sp, pt in zip(self.spec, self.point):
            h = h + torch.nn.functional.gelu(sp(h) + pt(h))
        return self.proj(h)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
#  RG-consistent sweeping closure (2D)
# --------------------------------------------------------------------------- #
def coarse_velocity_2d(omega, kcut_frac=0.25):
    """Large-scale velocity from vorticity via Biot-Savart, low-passed.
    omega:(B,N,N) -> u,v:(B,N,N).  This is the sweeping velocity (Galilean)."""
    B, N, _ = omega.shape
    oh = torch.fft.fft2(omega)
    k1 = torch.fft.fftfreq(N, d=1.0/N).to(omega.device)
    KX, KY = torch.meshgrid(k1, k1, indexing="ij")
    k2 = KX**2 + KY**2; k2inv = torch.where(k2 == 0, torch.zeros_like(k2), 1.0/k2)
    lp = (torch.sqrt(k2) <= kcut_frac*N/2).float()                 # keep large scales
    psih = oh * k2inv * lp
    u = torch.fft.ifft2(1j*KY*psih).real
    v = torch.fft.ifft2(-1j*KX*psih).real
    return u, v


def semi_lagrangian_advect(field, u, v, dt):
    """Backward semi-Lagrangian advection of `field` by (u,v) over dt, periodic.
    Norm-quasi-preserving -> adds sweeping WITHOUT injecting energy (stable)."""
    B, C, N, _ = field.shape
    lin = torch.linspace(-1, 1, N, device=field.device)
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")               # base grid in [-1,1]
    # departure points (grid units): shift by velocity; 2/N converts index->[-1,1]
    dx = (u * dt) * (2.0/N); dy = (v * dt) * (2.0/N)
    sx = (gx[None] - dx); sy = (gy[None] - dy)
    # wrap to [-1,1] for periodicity
    sx = (sx + 1) % 2 - 1; sy = (sy + 1) % 2 - 1
    grid = torch.stack([sx, sy], -1)                               # (B,N,N,2)
    return torch.nn.functional.grid_sample(field, grid, mode="bilinear",
                                           padding_mode="border", align_corners=True)


class SweepingRGNO(nn.Module):
    """omega_{t+1} = SemiLagrangian_advect(omega_t, coarse-velocity) + RG-NO residual.
    The advection captures turbulent sweeping (the dominant, norm-preserving motion);
    the octave-tied RG-NO learns the intrinsic residual (stretching/dissipation)."""
    def __init__(self, width=32, depth=4, n_phi=8, n_theta=8):
        super().__init__()
        self.core = NeuralOperator("rgno", width=width, depth=depth, n_phi=n_phi, n_theta=n_theta)
        self.log_dt = nn.Parameter(torch.tensor(0.0))              # learnable effective sweep time

    def forward(self, x):                                          # x:(B,1,N,N) vorticity
        omega = x[:, 0]
        u, v = coarse_velocity_2d(omega)
        adv = semi_lagrangian_advect(x, u, v, self.log_dt.exp())
        return adv + self.core(x)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
