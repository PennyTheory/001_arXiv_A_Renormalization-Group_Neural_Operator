"""
sweep.py — sweeping-aware RG-NO.

Turbulent *sweeping* (advection of small scales by the large-scale flow) is a
non-local inter-scale coupling that a purely octave-diagonal operator cannot
represent, causing over-dissipation (2D) / collapse (3D).  We add it back as an
explicit, physics-based transport:

    field_{t+1} = SL_advect(field_t, coarse-velocity)  +  RG-NO_residual(field_t)

The semi-Lagrangian advection uses true-periodic bilinear/trilinear interpolation.
As a convex average it is non-expansive in the pointwise maximum norm, but that fact
alone is not an L2-energy bound and a free additive residual can still destabilize a
rollout. The bounded controls below explicitly renormalize the advected field in L2
before applying their contractive cores.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from .models import NeuralOperator, NeuralOperator3d


def _phi1(z: torch.Tensor) -> torch.Tensor:
    """Stable phi_1(z)=(exp(z)-1)/z for exponential forcing quadrature."""
    small = z.abs() < 1e-5
    series = 1.0 + z / 2.0 + z.square() / 6.0 + z.square() * z / 24.0
    safe_z = torch.where(small, torch.ones_like(z), z)
    direct = torch.expm1(z) / safe_z
    return torch.where(small, series, direct)


# --------------------------------------------------------------------------- #
#  Periodic semi-Lagrangian advection (convex and L-infinity non-expansive)
# --------------------------------------------------------------------------- #
def periodic_advect_2d(field, dispx, dispy):
    """field:(B,C,N,N); disp in grid cells along dims (-1,-2). Backward SL, periodic."""
    B, C, N, _ = field.shape
    ii, jj = torch.meshgrid(torch.arange(N, device=field.device),
                            torch.arange(N, device=field.device), indexing="ij")
    si = (ii[None] - dispy) % N; sj = (jj[None] - dispx) % N
    i0 = si.floor().long() % N; j0 = sj.floor().long() % N
    i1 = (i0+1) % N; j1 = (j0+1) % N
    fi = (si - si.floor()).unsqueeze(1); fj = (sj - sj.floor()).unsqueeze(1)
    flat = field.reshape(B, C, -1)
    def g(iy, ix):
        return torch.gather(flat, 2, (iy*N+ix).view(B, 1, -1).expand(B, C, -1)).view(B, C, N, N)
    return (g(i0, j0)*(1-fi)*(1-fj) + g(i0, j1)*(1-fi)*fj
            + g(i1, j0)*fi*(1-fj) + g(i1, j1)*fi*fj)


def periodic_advect_3d(field, dx, dy, dz):
    """field:(B,C,N,N,N); disp in cells along dims (-3,-2,-1). Trilinear, periodic."""
    B, C, N = field.shape[0], field.shape[1], field.shape[-1]
    ax = torch.arange(N, device=field.device)
    I, J, K = torch.meshgrid(ax, ax, ax, indexing="ij")
    sI = (I[None]-dx) % N; sJ = (J[None]-dy) % N; sK = (K[None]-dz) % N
    i0 = sI.floor().long() % N; j0 = sJ.floor().long() % N; k0 = sK.floor().long() % N
    i1 = (i0+1) % N; j1 = (j0+1) % N; k1 = (k0+1) % N
    ti = (sI-sI.floor()).unsqueeze(1); tj = (sJ-sJ.floor()).unsqueeze(1); tk = (sK-sK.floor()).unsqueeze(1)
    flat = field.reshape(B, C, -1)
    def g(a, b, c):
        return torch.gather(flat, 2, ((a*N+b)*N+c).view(B, 1, -1).expand(B, C, -1)).view(B, C, N, N, N)
    return (g(i0, j0, k0)*(1-ti)*(1-tj)*(1-tk) + g(i0, j0, k1)*(1-ti)*(1-tj)*tk
            + g(i0, j1, k0)*(1-ti)*tj*(1-tk) + g(i0, j1, k1)*(1-ti)*tj*tk
            + g(i1, j0, k0)*ti*(1-tj)*(1-tk) + g(i1, j0, k1)*ti*(1-tj)*tk
            + g(i1, j1, k0)*ti*tj*(1-tk) + g(i1, j1, k1)*ti*tj*tk)


def coarse_velocity_2d(omega, kcut_frac=0.3):
    """Large-scale sweeping velocity from vorticity (Biot-Savart, low-passed)."""
    B, N, _ = omega.shape
    oh = torch.fft.fft2(omega)
    k1 = torch.fft.fftfreq(N, d=1.0/N).to(omega.device)
    KX, KY = torch.meshgrid(k1, k1, indexing="ij")
    k2 = KX**2 + KY**2; k2i = torch.where(k2 == 0, torch.zeros_like(k2), 1.0/k2)
    lp = (torch.sqrt(k2) <= kcut_frac*N/2).float()
    psih = oh*k2i*lp
    u = torch.fft.ifft2(1j*KY*psih).real      # dim -2 (x-like) velocity
    v = torch.fft.ifft2(-1j*KX*psih).real     # dim -1 (y-like) velocity
    return u, v


def lowpass3d(u, kcut_frac=0.3):
    """Low-pass a 3D velocity field (B,3,N,N,N) -> coarse sweeping velocity."""
    N = u.shape[-1]
    uh = torch.fft.fftn(u, dim=(2, 3, 4))
    k1 = torch.fft.fftfreq(N, d=1.0/N).to(u.device)
    KX, KY, KZ = torch.meshgrid(k1, k1, k1, indexing="ij")
    lp = (torch.sqrt(KX**2+KY**2+KZ**2) <= kcut_frac*N/2).float()
    return torch.fft.ifftn(uh*lp[None, None], dim=(2, 3, 4)).real


# --------------------------------------------------------------------------- #
#  Sweeping-aware operators
# --------------------------------------------------------------------------- #
def _shrink_last(module, factor=0.05):
    """Scale the final projection so the residual starts near zero (model ~ advection)."""
    last = list(module.proj.children())[-1]
    with torch.no_grad():
        last.weight.mul_(factor)
        if last.bias is not None:
            last.bias.mul_(0.0)


class SweepRGNO2d(nn.Module):
    def __init__(self, width=32, depth=4, n_phi=8, n_theta=8, disp0=1.0):
        super().__init__()
        self.core = NeuralOperator("rgno", width=width, depth=depth, n_phi=n_phi, n_theta=n_theta)
        _shrink_last(self.core)
        self.log_a = nn.Parameter(torch.log(torch.tensor(float(disp0))))   # sweep strength (cells per unit vel)

    def forward(self, x):                        # x:(B,1,N,N) vorticity
        u, v = coarse_velocity_2d(x[:, 0])
        a = self.log_a.exp()
        swept = periodic_advect_2d(x, v*a, u*a)  # dispx<->dim-1 uses v, dispy<->dim-2 uses u
        return swept + self.core(x)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class SweepRGNO3d(nn.Module):
    def __init__(self, cin=3, width=48, depth=4, n_phi=16, disp0=1.0):
        super().__init__()
        self.core = NeuralOperator3d("rgno", cin=cin, width=width, depth=depth, n_phi=n_phi)
        _shrink_last(self.core)
        self.log_a = nn.Parameter(torch.log(torch.tensor(float(disp0))))

    def forward(self, x):                        # x:(B,3,N,N,N) velocity
        uc = lowpass3d(x)                        # coarse sweeping velocity (B,3,N,N,N)
        a = self.log_a.exp()
        swept = periodic_advect_3d(x, uc[:, 0]*a, uc[:, 1]*a, uc[:, 2]*a)
        return swept + self.core(x)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
#  Structure-preserving RG-NO: provably-stable energy-consistent operator
#    omega_{t+1} = Force_lowk  +  Dissip_octave-tied( non-expansive Advect(omega_t) )
#  * Advect: semi-Lagrangian transport, L2-renormalized (non-expansive with safeguard)
#  * Dissip: octave-tied (scale-equivariant) multiplier in (0,1)  -> contractive
#  * Force : learned field supported on low-k only  -> bounded injection at large scales
#  Then ||omega_{t+1}|| <= rho ||omega_t|| + ||Force|| with rho<1; high-k has no
#  forcing and strict contraction prevents pile-up.
# --------------------------------------------------------------------------- #
class SPRGNO2d(nn.Module):
    def __init__(self, N=64, n_phi=12, kforce=6, disp0=1.0, extra_visc=2e-3):
        super().__init__()
        self.n_phi = n_phi; self.kforce = kforce; self.extra_visc = extra_visc
        self.diss = nn.Parameter(torch.full((n_phi,), 2.0))       # sigmoid -> ~0.88 init
        self.log_a = nn.Parameter(torch.log(torch.tensor(float(disp0))))
        self.force = nn.Parameter(torch.zeros(2, N, N//2+1) * 0.0) # learned low-k forcing (re,im)
        self._cache = {}

    def _geom(self, N, dev):
        if (N, str(dev)) not in self._cache:
            kx = torch.fft.fftfreq(N, d=1.0/N).to(dev); kz = torch.fft.rfftfreq(N, d=1.0/N).to(dev)
            KX, KY = torch.meshgrid(kx, kz, indexing="ij")
            kmag = torch.sqrt(KX**2+KY**2)
            phi = (torch.log2(kmag.clamp_min(1e-6)) % 1.0)
            tile = (phi*self.n_phi).long().clamp(0, self.n_phi-1)
            fmask = (kmag <= self.kforce) & (kmag >= 1.0)
            self._cache[(N, str(dev))] = (tile, kmag, fmask.float())
        return self._cache[(N, str(dev))]

    def forward(self, x):                                         # x:(B,1,N,N) vorticity
        B, _, N, _ = x.shape
        omega = x[:, 0]
        u, v = coarse_velocity_2d(omega)
        a = self.log_a.exp()
        adv = periodic_advect_2d(x, v*a, u*a)
        # L2-non-expansive renormalization; equality holds when the denominator safeguard is zero.
        adv = adv * (x.flatten(1).norm(dim=1)/(adv.flatten(1).norm(dim=1)+1e-8)).view(-1, 1, 1, 1)
        tile, kmag, fmask = self._geom(N, x.device)
        M = torch.sigmoid(self.diss)[tile] * torch.exp(-self.extra_visc*kmag**2)  # contractive, <1
        oh = torch.fft.rfft2(adv[:, 0]) * M[None]
        out = torch.fft.irfft2(oh, s=(N, N)).unsqueeze(1)
        F = torch.view_as_complex(self.force.permute(1, 2, 0).contiguous())[None] * fmask[None]
        out = out + torch.fft.irfft2(F, s=(N, N)).unsqueeze(1)
        return out

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
#  Contractive octave-tied operator (spectral-normalized -> non-expansive)
# --------------------------------------------------------------------------- #
from .spectral import octave_tiles


class ContractiveSpectral2d(nn.Module):
    """Octave-tied spectral conv with per-tile operator norm at most one."""
    def __init__(self, C, n_phi=8, n_theta=8):
        super().__init__()
        self.C, self.n_phi, self.n_theta, self.T = C, n_phi, n_theta, n_phi*n_theta
        s = 1.0/C
        self.W = nn.Parameter(s*torch.randn(self.T, C, C, 2))
        self._c = {}

    def _tiles(self, N, dev):
        k = (N, str(dev))
        if k not in self._c:
            tile, keep, kmag, _ = octave_tiles(N, N//2, self.n_phi, self.n_theta, dev)
            self._c[k] = (keep, tile[keep])
        return self._c[k]

    def forward(self, x):
        B, C, N, _ = x.shape
        Wc = torch.view_as_complex(self.W.contiguous())            # (T,C,C)
        sn = torch.linalg.matrix_norm(Wc, ord=2).clamp_min(1e-6)   # spectral norm per tile
        Wc = Wc / sn.clamp_min(1.0).view(-1, 1, 1)                 # ||W_tile|| <= 1  -> non-expansive
        xh = torch.fft.rfft2(x); keep, tk = self._tiles(N, x.device)
        xm = xh[:, :, keep]
        out = torch.zeros(B, C, N, N//2+1, dtype=torch.cfloat, device=x.device)
        out[:, :, keep] = torch.einsum("noc,bcn->bon", Wc[tk], xm)
        return torch.fft.irfft2(out, s=(N, N))


class SPRGNO2dV2(nn.Module):
    """Constructively bounded operator:
        omega_{t+1} = Force_lowk + gamma * Contractive( L2RenormalizedAdvect(omega_t) )
    Contractive = lift o [tanh o spectral-normalized octave conv]^L o proj. The linear
    maps have norm <=1 and no bias; tanh is 1-Lipschitz, fixes zero, and is norm
    non-increasing; advection is explicitly renormalized to be L2 non-expansive
    (norm-preserving in the zero-safeguard limit).
    With gamma=sigmoid(.)<1, ||next|| <= gamma||state||+||Force||, giving a discrete
    absorbing bound for every finite parameter value."""
    def __init__(self, N=64, C=24, depth=3, n_phi=8, n_theta=8, kforce=6, disp0=1.0):
        super().__init__()
        self.lift = nn.Conv2d(1, C, 1, bias=False)
        self.proj = nn.Conv2d(C, 1, 1, bias=False)
        self.layers = nn.ModuleList([ContractiveSpectral2d(C, n_phi, n_theta) for _ in range(depth)])
        self.gamma = nn.Parameter(torch.tensor(2.0))               # sigmoid -> ~0.88
        self.log_a = nn.Parameter(torch.log(torch.tensor(float(disp0))))
        self.kforce = kforce
        self.force = nn.Parameter(torch.zeros(2, N, N//2+1))
        self._c = {}

    def _fmask(self, N, dev):
        if (N, str(dev)) not in self._c:
            kx = torch.fft.fftfreq(N, d=1.0/N).to(dev); kz = torch.fft.rfftfreq(N, d=1.0/N).to(dev)
            KX, KY = torch.meshgrid(kx, kz, indexing="ij"); km = torch.sqrt(KX**2+KY**2)
            self._c[(N, str(dev))] = ((km <= self.kforce) & (km >= 1.0)).float()
        return self._c[(N, str(dev))]

    def _sn_conv(self, conv, x):                                  # spectral-normalized 1x1 conv
        w = conv.weight.view(conv.weight.shape[0], -1)
        sn = torch.linalg.matrix_norm(w, ord=2).clamp_min(1.0)
        return torch.nn.functional.conv2d(x, conv.weight/sn, conv.bias)

    def forward(self, x):
        B, _, N, _ = x.shape
        u, v = coarse_velocity_2d(x[:, 0]); a = self.log_a.exp()
        adv = periodic_advect_2d(x, v*a, u*a)
        adv = adv * (x.flatten(1).norm(dim=1)/(adv.flatten(1).norm(dim=1)+1e-8)).view(-1, 1, 1, 1)
        h = self._sn_conv(self.lift, adv)
        for L in self.layers:
            h = torch.tanh(L(h))
        corr = self._sn_conv(self.proj, h)
        out = torch.sigmoid(self.gamma) * corr
        F = torch.view_as_complex(self.force.permute(1, 2, 0).contiguous())[None] * self._fmask(N, x.device)[None]
        return out + torch.fft.irfft2(F, s=(N, N)).unsqueeze(1)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
#  Unitary (energy-conserving / Hamiltonian) octave-tied operator
#    U_tile = exp(G - G^H)  is unitary  -> preserves the channel norm per mode
#    omega_{t+1} = HyperVisc(k) * ProjUnitaryLift(omega) + Force_lowk
#  Unitary core carries conservative dynamics (can be identity); fixed high-k
#  viscosity strictly damps small scales; forcing injects at low-k only -> stable,
#  and unlike a pure contraction it need not collapse.
# --------------------------------------------------------------------------- #
class UnitarySpectral2d(nn.Module):
    def __init__(self, C, n_phi=8, n_theta=8):
        super().__init__()
        self.C, self.n_phi, self.n_theta, self.T = C, n_phi, n_theta, n_phi*n_theta
        self.G = nn.Parameter(0.05*torch.randn(self.T, C, C, 2))
        self._c = {}

    def _tiles(self, N, dev):
        k = (N, str(dev))
        if k not in self._c:
            tile, keep, kmag, _ = octave_tiles(N, N//2, self.n_phi, self.n_theta, dev)
            self._c[k] = (keep, tile[keep])
        return self._c[k]

    def forward(self, x):
        B, C, N, _ = x.shape
        G = torch.view_as_complex(self.G.contiguous())
        S = G - G.conj().transpose(-1, -2)                        # skew-Hermitian
        U = torch.linalg.matrix_exp(S)                            # unitary per tile
        xh = torch.fft.rfft2(x); keep, tk = self._tiles(N, x.device)
        xm = xh[:, :, keep]
        out = torch.zeros(B, C, N, N//2+1, dtype=torch.cfloat, device=x.device)
        out[:, :, keep] = torch.einsum("noc,bcn->bon", U[tk], xm)
        return torch.fft.irfft2(out, s=(N, N))


class HamiltonianRGNO2d(nn.Module):
    def __init__(self, N=64, C=24, depth=2, n_phi=8, n_theta=8, kforce=6, visc=3e-3):
        super().__init__()
        self.lift = nn.Conv2d(1, C, 1); self.proj = nn.Conv2d(C, 1, 1)
        self.layers = nn.ModuleList([UnitarySpectral2d(C, n_phi, n_theta) for _ in range(depth)])
        self.kforce, self.visc = kforce, visc
        self.force = nn.Parameter(torch.zeros(2, N, N//2+1))
        self._c = {}

    def _geom(self, N, dev):
        if (N, str(dev)) not in self._c:
            kx = torch.fft.fftfreq(N, d=1.0/N).to(dev); kz = torch.fft.rfftfreq(N, d=1.0/N).to(dev)
            KX, KY = torch.meshgrid(kx, kz, indexing="ij"); km = torch.sqrt(KX**2+KY**2)
            self._c[(N, str(dev))] = (torch.exp(-self.visc*km**2), ((km <= self.kforce) & (km >= 1.0)).float())
        return self._c[(N, str(dev))]

    def _sn(self, conv, x):
        w = conv.weight.view(conv.weight.shape[0], -1)
        return torch.nn.functional.conv2d(x, conv.weight/torch.linalg.matrix_norm(w, 2).clamp_min(1.0), conv.bias)

    def forward(self, x):
        B, _, N, _ = x.shape
        h = self._sn(self.lift, x)
        for L in self.layers:
            h = L(h)                                              # unitary (no nonlinearity -> exact norm)
        corr = self._sn(self.proj, h)
        visc, fmask = self._geom(N, x.device)
        out = torch.fft.irfft2(torch.fft.rfft2(corr[:, 0])*visc, s=(N, N)).unsqueeze(1)
        F = torch.view_as_complex(self.force.permute(1, 2, 0).contiguous())[None]*fmask[None]
        return out + torch.fft.irfft2(F, s=(N, N)).unsqueeze(1)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
#  Nonlinear port-Hamiltonian RG-NO (2D)
#    d omega/dt = -{psi, omega}          conservative (enstrophy-conserving, nonlinear)
#                 - d_theta(k) omega       dissipative bracket (d>=0 -> contractive)
#                 + F_lowk                 bounded low-k input
#    psi = g_theta * Laplacian^{-1} omega   (g_theta octave-tied = RG-renormalized H)
#  Integrated with a structure-preserving integrating-factor RK2, `nsub` substeps,
#  learnable step. Enstrophy is conserved by the bracket and removed by dissipation;
#  the continuous system is bounded, while non-collapse is an empirical property.
# --------------------------------------------------------------------------- #
class PortHamiltonianRGNO2d(nn.Module):
    def __init__(self, N=64, n_phi=12, nsub=4, kforce=6, visc_fix=1e-4, dt0=0.02,
                 residual_dissipation=True):
        super().__init__()
        self.N, self.n_phi, self.nsub, self.kforce, self.visc_fix = N, n_phi, nsub, kforce, visc_fix
        self.residual_dissipation = residual_dissipation
        self.g = nn.Parameter(torch.zeros(n_phi))                  # exp -> octave-tied H-renormalization (~1)
        self.dloss = nn.Parameter(torch.full((n_phi,), -4.0))      # softplus -> octave-tied dissipation >=0
        self.force = nn.Parameter(torch.zeros(2, N, N))            # learned low-k forcing (re,im)
        self.log_dt = nn.Parameter(torch.log(torch.tensor(float(dt0))))
        self._c = {}

    def _geom(self, N, dev):
        if (N, str(dev)) not in self._c:
            k1 = torch.fft.fftfreq(N, d=1.0/N).to(dev)
            KX, KY = torch.meshgrid(k1, k1, indexing="ij")
            k2 = KX**2 + KY**2
            k2i = torch.where(k2 == 0, torch.zeros_like(k2), 1.0/k2)
            kmag = torch.sqrt(k2)
            phi = (torch.log2(kmag.clamp_min(1e-6)) % 1.0)
            tile = (phi*self.n_phi).long().clamp(0, self.n_phi-1)
            dealias = ((KX.abs() <= N/3) & (KY.abs() <= N/3)).float()
            fmask = ((kmag <= self.kforce) & (kmag >= 1.0)).float()
            self._c[(N, str(dev))] = (KX, KY, k2i, kmag, tile, dealias, fmask)
        return self._c[(N, str(dev))]

    def _jac(self, wh, KX, KY, k2i, g_k, dealias):
        psih = g_k * k2i * wh                                      # streamfunction (renormalized H)
        u = torch.fft.ifft2(1j*KY*psih).real
        v = torch.fft.ifft2(-1j*KX*psih).real
        wx = torch.fft.ifft2(1j*KX*wh).real
        wy = torch.fft.ifft2(1j*KY*wh).real
        return torch.fft.fft2(u*wx + v*wy) * dealias              # {psi,omega} (dealiased)

    def forward(self, x):
        B, _, N, _ = x.shape
        KX, KY, k2i, kmag, tile, dealias, fmask = self._geom(N, x.device)
        g_k = torch.exp(self.g)[tile]
        d_res = (torch.nn.functional.softplus(self.dloss)[tile]
                 if self.residual_dissipation else torch.zeros_like(kmag))
        d_k = d_res + self.visc_fix*kmag**2
        Fraw = torch.view_as_complex(self.force.permute(1, 2, 0).contiguous())[None]*fmask[None]
        Fh = torch.fft.fft2(torch.fft.ifft2(Fraw).real)       # Hermitian projection: real forcing
        h = self.log_dt.exp() / self.nsub
        E = torch.exp(-d_k*h); E2 = torch.exp(-d_k*h/2)
        QF = h * _phi1(-d_k*h)
        QF2 = 0.5*h * _phi1(-d_k*h/2)
        wh = torch.fft.fft2(x[:, 0])
        for _ in range(self.nsub):                                # IF-RK2 substeps
            k1 = -self._jac(wh, KX, KY, k2i, g_k, dealias)
            wm = E2*(wh + 0.5*h*k1) + QF2*Fh
            k2 = -self._jac(wm, KX, KY, k2i, g_k, dealias)
            wh = E*wh + h*E2*k2 + QF*Fh
        return torch.fft.ifft2(wh).real.unsqueeze(1)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
#  Nonlinear port-Hamiltonian RG-NO (3D velocity, energy-conserving Euler bracket)
#    du/dt = P[u x omega]  (conservative, energy-conserving)  - d_theta(k) u  + F_lowk
#  P = Leray projection; d_theta octave-tied radial >=0 (+ fixed visc cutoff).
# --------------------------------------------------------------------------- #
class PortHamiltonianRGNO3d(nn.Module):
    def __init__(self, N=48, n_phi=12, nsub=4, kforce=3, visc_fix=2e-3, dt0=0.025):
        super().__init__()
        self.N, self.n_phi, self.nsub, self.kforce, self.visc_fix = N, n_phi, nsub, kforce, visc_fix
        self.dloss = nn.Parameter(torch.full((n_phi,), -4.0))
        self.gain = nn.Parameter(torch.zeros(n_phi))               # exp -> octave-tied bracket renormalization
        self.force = nn.Parameter(torch.zeros(3, N, N, N//2+1, 2))
        self.log_dt = nn.Parameter(torch.log(torch.tensor(float(dt0))))
        self._c = {}

    def _geom(self, N, dev):
        if (N, str(dev)) not in self._c:
            k = torch.fft.fftfreq(N, d=1.0/N).to(dev); kr = torch.fft.rfftfreq(N, d=1.0/N).to(dev)
            KX, KY, KZ = torch.meshgrid(k, k, kr, indexing="ij")
            K = torch.stack([KX, KY, KZ]); k2 = (K**2).sum(0)
            k2i = torch.where(k2 == 0, torch.zeros_like(k2), 1.0/k2)
            kmag = torch.sqrt(k2)
            phi = (torch.log2(kmag.clamp_min(1e-6)) % 1.0)
            tile = (phi*self.n_phi).long().clamp(0, self.n_phi-1)
            dealias = ((KX.abs() <= N/3) & (KY.abs() <= N/3) & (KZ.abs() <= N/3)).float()
            fmask = ((kmag <= self.kforce) & (kmag >= 1.0)).float()
            self._c[(N, str(dev))] = (K, k2i, kmag, tile, dealias, fmask)
        return self._c[(N, str(dev))]

    def _proj(self, vh, K, k2i):
        return vh - K*((K*vh).sum(0)*k2i)[None]

    def _bracket(self, uh, K, k2i, dealias, gain):
        wh = 1j*torch.stack([K[1]*uh[2]-K[2]*uh[1], K[2]*uh[0]-K[0]*uh[2], K[0]*uh[1]-K[1]*uh[0]])
        u = torch.fft.irfftn(uh, s=(self.N,)*3, dim=(1, 2, 3))
        w = torch.fft.irfftn(wh, s=(self.N,)*3, dim=(1, 2, 3))
        uxw = torch.stack([u[1]*w[2]-u[2]*w[1], u[2]*w[0]-u[0]*w[2], u[0]*w[1]-u[1]*w[0]])
        nl = torch.fft.rfftn(uxw, dim=(1, 2, 3))*dealias*gain
        return self._proj(nl, K, k2i)

    def forward(self, x):                                          # x:(B,3,N,N,N) velocity
        B = x.shape[0]; N = self.N
        K, k2i, kmag, tile, dealias, fmask = self._geom(N, x.device)
        d_k = (torch.nn.functional.softplus(self.dloss)[tile] + self.visc_fix*kmag**2)[None]
        gain = torch.exp(self.gain)[tile][None]
        Fraw = torch.view_as_complex(self.force.contiguous())[None]*fmask[None]
        Fh = torch.fft.rfftn(
            torch.fft.irfftn(Fraw, s=(N,)*3, dim=(2, 3, 4)), dim=(2, 3, 4)
        )                                                     # valid spectrum of a real forcing
        h = self.log_dt.exp()/self.nsub
        E = torch.exp(-d_k*h); E2 = torch.exp(-d_k*h/2)
        QF = h * _phi1(-d_k*h)
        QF2 = 0.5*h * _phi1(-d_k*h/2)
        uh = torch.fft.rfftn(x, dim=(2, 3, 4))
        for _ in range(self.nsub):                                # IF-RK2 substeps, per-sample bracket
            outs = []
            for b in range(B):
                ub = uh[b]
                k1 = self._bracket(ub, K, k2i, dealias, gain)
                um = E2[0]*(ub + 0.5*h*k1) + QF2[0]*Fh[0]
                k2 = self._bracket(um, K, k2i, dealias, gain)
                outs.append(E[0]*ub + h*E2[0]*k2 + QF[0]*Fh[0])
            uh = torch.stack(outs)
        return torch.fft.irfftn(uh, s=(N,)*3, dim=(2, 3, 4))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
#  Port-Hamiltonian RG-NO 3D with SELF-REGULATING (constant-energy-input) forcing.
#  Instead of a fixed additive forcing, reinject exactly the energy removed by
#  dissipation each substep by rescaling the low-k band -> total energy is held at
#  a learnable set-point E* by construction (standard negative-damping DNS forcing).
#  This makes energy-conservation STRUCTURAL rather than an optimization balance.
# --------------------------------------------------------------------------- #
class PortHamiltonianRGNO3dReg(nn.Module):
    def __init__(self, N=48, n_phi=12, nsub=4, kforce=3, visc_fix=8e-4, dt0=0.025, Estar=1.0):
        super().__init__()
        self.N, self.n_phi, self.nsub, self.kforce, self.visc_fix = N, n_phi, nsub, kforce, visc_fix
        self.dloss = nn.Parameter(torch.full((n_phi,), -4.0))
        self.gain = nn.Parameter(torch.zeros(n_phi))
        self.register_buffer("log_dt_b", torch.log(torch.tensor(float(dt0))))     # FIXED timestep (physical)
        self.register_buffer("log_Estar_b", torch.log(torch.tensor(float(Estar)))) # FIXED energy set-point (physical)
        self._c = {}

    def _geom(self, N, dev):
        if (N, str(dev)) not in self._c:
            k = torch.fft.fftfreq(N, d=1.0/N).to(dev); kr = torch.fft.rfftfreq(N, d=1.0/N).to(dev)
            KX, KY, KZ = torch.meshgrid(k, k, kr, indexing="ij")
            K = torch.stack([KX, KY, KZ]); k2 = (K**2).sum(0)
            k2i = torch.where(k2 == 0, torch.zeros_like(k2), 1.0/k2)
            kmag = torch.sqrt(k2)
            phi = (torch.log2(kmag.clamp_min(1e-6)) % 1.0)
            tile = (phi*self.n_phi).long().clamp(0, self.n_phi-1)
            dealias = ((KX.abs() <= N/3) & (KY.abs() <= N/3) & (KZ.abs() <= N/3)).float()
            lowk = ((kmag <= self.kforce) & (kmag >= 1.0)).float()
            self._c[(N, str(dev))] = (K, k2i, kmag, tile, dealias, lowk)
        return self._c[(N, str(dev))]

    def _proj(self, vh, K, k2i):
        return vh - K*((K*vh).sum(0)*k2i)[None]

    def _bracket(self, uh, K, k2i, dealias, gain):
        wh = 1j*torch.stack([K[1]*uh[2]-K[2]*uh[1], K[2]*uh[0]-K[0]*uh[2], K[0]*uh[1]-K[1]*uh[0]])
        u = torch.fft.irfftn(uh, s=(self.N,)*3, dim=(1, 2, 3))
        w = torch.fft.irfftn(wh, s=(self.N,)*3, dim=(1, 2, 3))
        uxw = torch.stack([u[1]*w[2]-u[2]*w[1], u[2]*w[0]-u[0]*w[2], u[0]*w[1]-u[1]*w[0]])
        nl = torch.fft.rfftn(uxw, dim=(1, 2, 3))*dealias*gain
        return self._proj(nl, K, k2i)

    def _energy(self, uh):
        # The model's spectral quadratic invariant on the rFFT half-spectrum
        # E = (1/N^3) sum_{rfft} |u_hat|^2.  This is a positive-definite quadratic
        # form; it equals the full physical kinetic energy up to the rFFT
        # conjugate-mode multiplicity (interior kz-planes count once here instead of
        # twice).  Theorem 5 pins THIS quantity exactly, which suffices for
        # boundedness (and bounds the physical energy).  uh is rfftn(u).
        return (uh.abs()**2).sum() / (self.N**3)

    def forward(self, x):                                     # x:(B,3,N,N,N)
        B = x.shape[0]; N = self.N
        K, k2i, kmag, tile, dealias, lowk = self._geom(N, x.device)
        d_k = (torch.nn.functional.softplus(self.dloss)[tile] + self.visc_fix*kmag**2)[None]
        gain = torch.exp(self.gain)[tile][None]
        h = self.log_dt_b.exp()/self.nsub
        E = torch.exp(-d_k*h); E2 = torch.exp(-d_k*h/2)
        Estar = self.log_Estar_b.exp()
        outs = []
        for b in range(B):
            uh = torch.fft.rfftn(x[b], dim=(1, 2, 3))
            for _ in range(self.nsub):
                k1 = self._bracket(uh, K, k2i, dealias, gain[0])
                um = E2[0]*(uh + 0.5*h*k1)
                k2 = self._bracket(um, K, k2i, dealias, gain[0])
                uh = E[0]*uh + h*E2[0]*k2
                # self-regulating forcing: rescale low-k band to restore the energy set-point
                e_now = self._energy(uh)
                e_low = self._energy(uh*lowk)
                deficit = (Estar - (e_now - e_low)).clamp_min(1e-6)   # energy needed in low-k band
                scale = torch.sqrt(deficit / e_low.clamp_min(1e-8))
                uh = uh*(1 - lowk) + uh*lowk*scale
            outs.append(uh)
        return torch.fft.irfftn(torch.stack(outs), s=(N,)*3, dim=(2, 3, 4))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
#  Port-Hamiltonian RG-NO 3D with a DYNAMIC SPECTRAL EDDY VISCOSITY (Chollet-Lesieur).
#  Dissipation nu_e(k) = nu0 * [1 + Ccusp*exp(-3.03*kc/k)] * sqrt(E(kc)/kc), applied as
#  exp(-nu_e(k) k^2 h): a flat plateau + a CUSP concentrated at the cutoff kc, and a
#  sqrt(E(kc)) feedback that adapts to the instantaneous spectrum (closed-loop).  This
#  places dissipation at the grid scale and leaves the inertial range intact, unlike a
#  broadband floor.  nu0, Ccusp are learnable (init to classic CL values); a small
#  per-octave residual dissipation (softplus>=0) and self-regulating forcing complete it.
# --------------------------------------------------------------------------- #
class PortHamiltonianRGNO3dEddy(nn.Module):
    def __init__(self, N=48, n_phi=12, nsub=4, kforce=3, kc=16.0, dt0=0.05, Estar=1.0,
                 nu0=None, Ccusp=34.5):
        super().__init__()
        self.N, self.n_phi, self.nsub, self.kforce, self.kc = N, n_phi, nsub, kforce, kc
        CK = 1.4
        nu0_init = 0.267 * CK**(-1.5) if nu0 is None else nu0            # classic Chollet-Lesieur plateau
        self.log_nu0 = nn.Parameter(torch.log(torch.tensor(float(nu0_init))))
        self.log_Ccusp = nn.Parameter(torch.log(torch.tensor(float(Ccusp))))
        self.dloss = nn.Parameter(torch.full((n_phi,), -6.0))           # small learnable residual dissipation
        self.gain = nn.Parameter(torch.zeros(n_phi))
        self.register_buffer("log_dt_b", torch.log(torch.tensor(float(dt0))))
        self.register_buffer("log_Estar_b", torch.log(torch.tensor(float(Estar))))
        self._c = {}

    def _geom(self, N, dev):
        if (N, str(dev)) not in self._c:
            k = torch.fft.fftfreq(N, d=1.0/N).to(dev); kr = torch.fft.rfftfreq(N, d=1.0/N).to(dev)
            KX, KY, KZ = torch.meshgrid(k, k, kr, indexing="ij")
            K = torch.stack([KX, KY, KZ]); k2 = (K**2).sum(0)
            k2i = torch.where(k2 == 0, torch.zeros_like(k2), 1.0/k2)
            kmag = torch.sqrt(k2)
            phi = (torch.log2(kmag.clamp_min(1e-6)) % 1.0)
            tile = (phi*self.n_phi).long().clamp(0, self.n_phi-1)
            dealias = ((KX.abs() <= N/3) & (KY.abs() <= N/3) & (KZ.abs() <= N/3)).float()
            lowk = ((kmag <= self.kforce) & (kmag >= 1.0)).float()
            kcs = (kmag.round().long() == int(round(self.kc)))           # shell at the cutoff
            self._c[(N, str(dev))] = (K, k2i, kmag, tile, dealias, lowk, kcs)
        return self._c[(N, str(dev))]

    def _proj(self, vh, K, k2i):
        return vh - K*((K*vh).sum(0)*k2i)[None]

    def _bracket(self, uh, K, k2i, dealias, gain):
        wh = 1j*torch.stack([K[1]*uh[2]-K[2]*uh[1], K[2]*uh[0]-K[0]*uh[2], K[0]*uh[1]-K[1]*uh[0]])
        u = torch.fft.irfftn(uh, s=(self.N,)*3, dim=(1, 2, 3))
        w = torch.fft.irfftn(wh, s=(self.N,)*3, dim=(1, 2, 3))
        uxw = torch.stack([u[1]*w[2]-u[2]*w[1], u[2]*w[0]-u[0]*w[2], u[0]*w[1]-u[1]*w[0]])
        nl = torch.fft.rfftn(uxw, dim=(1, 2, 3))*dealias*gain
        return self._proj(nl, K, k2i)

    def _energy(self, uh):
        # Model's spectral quadratic invariant on the rFFT half-spectrum (see note on
        # the other _energy): positive-definite; equals the physical kinetic energy up
        # to rFFT conjugate-mode multiplicity; Theorem 5 pins this quantity exactly.
        return (uh.abs()**2).sum() / (self.N**3)

    def _nu_e(self, uh, kmag, kcs):
        """Chollet-Lesieur spectral eddy viscosity from the instantaneous field."""
        Ekc = (0.5*(uh.abs()**2).sum(0)[kcs].sum()) / (self.N**3)        # energy at the cutoff shell
        nu0 = self.log_nu0.exp(); Ccusp = self.log_Ccusp.exp()
        cusp = 1.0 + Ccusp*torch.exp(-3.03*self.kc/kmag.clamp_min(1e-6))
        return nu0 * cusp * torch.sqrt((Ekc/self.kc).clamp_min(1e-12))   # nu_e(k)

    def forward(self, x, return_diagnostics=False):
        B = x.shape[0]; N = self.N
        K, k2i, kmag, tile, dealias, lowk, kcs = self._geom(N, x.device)
        gain = torch.exp(self.gain)[tile][None]
        h = self.log_dt_b.exp()/self.nsub
        Estar = self.log_Estar_b.exp()
        d_res = torch.nn.functional.softplus(self.dloss)[tile]           # small residual dissipation
        outs = []
        max_high_fraction = 0.0
        numerator_clamp_activations = 0
        denominator_clamp_activations = 0
        for b in range(B):
            uh = torch.fft.rfftn(x[b], dim=(1, 2, 3))
            for _ in range(self.nsub):
                nu_e = self._nu_e(uh, kmag, kcs)                          # adaptive (recomputed each substep)
                d_k = (d_res + nu_e*kmag**2)
                E = torch.exp(-d_k*h); E2 = torch.exp(-d_k*h/2)
                k1 = self._bracket(uh, K, k2i, dealias, gain[0])
                um = E2*(uh + 0.5*h*k1)
                k2 = self._bracket(um, K, k2i, dealias, gain[0])
                uh = E*uh + h*E2*k2
                e_now = self._energy(uh); e_low = self._energy(uh*lowk)
                raw_deficit = Estar - (e_now - e_low)
                if return_diagnostics:
                    max_high_fraction = max(
                        max_high_fraction,
                        float(((e_now-e_low)/Estar).detach().item()),
                    )
                    numerator_clamp_activations += int(raw_deficit.detach().item() < 1e-6)
                    denominator_clamp_activations += int(e_low.detach().item() < 1e-8)
                deficit = raw_deficit.clamp_min(1e-6)
                scale = torch.sqrt(deficit/e_low.clamp_min(1e-8))
                uh = uh*(1 - lowk) + uh*lowk*scale
            outs.append(uh)
        out = torch.fft.irfftn(torch.stack(outs), s=(N,)*3, dim=(2, 3, 4))
        if return_diagnostics:
            return out, {
                "max_high_fraction": max_high_fraction,
                "numerator_clamp_activations": numerator_clamp_activations,
                "denominator_clamp_activations": denominator_clamp_activations,
                "clamp_activations": (numerator_clamp_activations
                                      + denominator_clamp_activations),
                "n_internal_substeps": B*self.nsub,
            }
        return out

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class BoundedLearnedEddyCorrection3d(PortHamiltonianRGNO3dEddy):
    """Energy-controlled CL closure with a bounded learned spectral correction.

    The classical CL term remains a positive dissipative prior.  A small neural
    controller reads resolution-normalized shell-energy fractions and modulates
    that prior over normalized wavenumber bands.  The exponential multiplier is
    bounded, so learning cannot reverse dissipation or drive the closure arbitrarily
    far from the calibrated stable operating point.
    """

    def __init__(self, *args, correction_bins=8, hidden=24, max_log_correction=0.7,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.correction_bins = int(correction_bins)
        self.max_log_correction = float(max_log_correction)
        self.controller = nn.Sequential(
            nn.Linear(6, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, self.correction_bins),
        )
        # The exact classical closure is the initial model.
        nn.init.zeros_(self.controller[-1].weight)
        nn.init.zeros_(self.controller[-1].bias)

    def _state_features(self, uh, kmag):
        power = uh.abs().square().sum(0)
        total = power.sum().clamp_min(1e-12)
        q = kmag / float(self.kc)
        edges = (0.125, 0.25, 0.5, 0.75, 1.0)
        fractions = []
        lower = 0.0
        for upper in edges:
            mask = (q > lower) & (q <= upper)
            fractions.append(power[mask].sum() / total)
            lower = upper
        # The last feature distinguishes grids/flows whose retained tail extends
        # beyond the nominal cutoff.  Fractions are bounded and unit-invariant.
        fractions.append(power[q > 1.0].sum() / total)
        return torch.stack(fractions)

    def _correction(self, uh, kmag):
        features = self._state_features(uh, kmag)
        coefficients = self.controller(features)
        q = (kmag / float(self.kc)).clamp(0.0, 1.0 - 1e-7)
        bins = torch.floor(q * self.correction_bins).long()
        log_multiplier = self.max_log_correction * torch.tanh(coefficients[bins])
        return torch.exp(log_multiplier)

    def forward(self, x, return_diagnostics=False):
        B = x.shape[0]
        N = self.N
        K, k2i, kmag, tile, dealias, lowk, kcs = self._geom(N, x.device)
        gain = torch.exp(self.gain)[tile][None]
        h = self.log_dt_b.exp() / self.nsub
        Estar = self.log_Estar_b.exp()
        d_res = torch.nn.functional.softplus(self.dloss)[tile]
        outs = []
        max_high_fraction = 0.0
        numerator_clamp_activations = 0
        denominator_clamp_activations = 0
        correction_min = float("inf")
        correction_max = 0.0
        correction_sum = 0.0
        correction_count = 0
        for b in range(B):
            uh = torch.fft.rfftn(x[b], dim=(1, 2, 3))
            for _ in range(self.nsub):
                correction = self._correction(uh, kmag)
                nu_e = self._nu_e(uh, kmag, kcs) * correction
                d_k = d_res + nu_e * kmag**2
                E = torch.exp(-d_k * h)
                E2 = torch.exp(-d_k * h / 2)
                k1 = self._bracket(uh, K, k2i, dealias, gain[0])
                um = E2 * (uh + 0.5 * h * k1)
                k2 = self._bracket(um, K, k2i, dealias, gain[0])
                uh = E * uh + h * E2 * k2
                e_now = self._energy(uh)
                e_low = self._energy(uh * lowk)
                raw_deficit = Estar - (e_now - e_low)
                if return_diagnostics:
                    max_high_fraction = max(
                        max_high_fraction,
                        float(((e_now - e_low) / Estar).detach().item()),
                    )
                    numerator_clamp_activations += int(raw_deficit.detach().item() < 1e-6)
                    denominator_clamp_activations += int(e_low.detach().item() < 1e-8)
                    correction_min = min(correction_min, float(correction.min().detach()))
                    correction_max = max(correction_max, float(correction.max().detach()))
                    correction_sum += float(correction.mean().detach())
                    correction_count += 1
                deficit = raw_deficit.clamp_min(1e-6)
                scale = torch.sqrt(deficit / e_low.clamp_min(1e-8))
                uh = uh * (1 - lowk) + uh * lowk * scale
            outs.append(uh)
        out = torch.fft.irfftn(torch.stack(outs), s=(N,) * 3, dim=(2, 3, 4))
        if return_diagnostics:
            return out, {
                "max_high_fraction": max_high_fraction,
                "numerator_clamp_activations": numerator_clamp_activations,
                "denominator_clamp_activations": denominator_clamp_activations,
                "clamp_activations": (numerator_clamp_activations
                                      + denominator_clamp_activations),
                "n_internal_substeps": B * self.nsub,
                "correction_min": correction_min,
                "correction_max": correction_max,
                "correction_mean": correction_sum / max(correction_count, 1),
            }
        return out
