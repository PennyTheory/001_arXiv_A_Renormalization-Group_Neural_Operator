"""
dns.py — GPU pseudospectral 2D Navier-Stokes DNS (vorticity form).

Forced-dissipative 2D turbulence with:
  * low-wavenumber ring forcing (energy/enstrophy injection at k_f)
  * large-scale linear drag  mu   (removes inverse-cascade energy, no condensate)
  * small-scale hyperviscosity nu*(k^2)^p  (confines dissipation, widens the
    enstrophy-cascade inertial range)
Integrated with an integrating-factor RK4 (exact on the linear part), 2/3
dealiasing.  Produces a statistically steady state with a genuine power-law
inertial range (k^-3 enstrophy cascade) — the physical substrate the
renormalization-group neural operator needs.
"""
from __future__ import annotations
import torch

class NS2D:
    def __init__(self, N=256, L=2*torch.pi, nu=1e-14, p=2, mu=0.1,
                 kf=4.0, dkf=1.0, f_amp=1.0, device="cuda", dtype=torch.float64):
        self.N, self.device, self.dtype = N, device, dtype
        self.mu, self.f_amp = mu, f_amp
        k1 = torch.fft.fftfreq(N, d=L/(2*torch.pi*N)).to(device, dtype)   # integer wavenumbers
        kx = k1.view(N, 1).expand(N, N)
        ky = k1.view(1, N).expand(N, N)
        self.kx, self.ky = kx, ky
        k2 = kx**2 + ky**2
        self.k2 = k2
        self.k2_inv = torch.where(k2 == 0, torch.zeros_like(k2), 1.0/k2)
        self.kmag = torch.sqrt(k2)
        # linear operator L(k) = -(nu*(k^2)^p + mu)  (mu not applied to k=0 mean)
        self.Lin = -(nu * k2**p + mu)
        self.Lin[0, 0] = 0.0
        # 2/3 dealiasing mask
        kmaxd = (N//3)
        self.dealias = ((kx.abs() <= kmaxd) & (ky.abs() <= kmaxd)).to(dtype)
        # forcing ring mask + STEADY fixed-phase forcing field (continuous injection)
        self.ring = ((self.kmag >= kf-dkf) & (self.kmag <= kf+dkf)).to(dtype)
        self.nring = int(self.ring.sum().item())
        g0 = torch.Generator(device=device).manual_seed(12345)
        phase = torch.exp(2j*torch.pi*torch.rand(N, N, generator=g0, device=device, dtype=dtype))
        F = self.ring.to(torch.complex128) * phase
        # hermitian-symmetrize so the forcing is real in physical space
        F = 0.5*(F + torch.conj(torch.roll(torch.flip(F, dims=[0, 1]), (1, 1), (0, 1))))
        self.F_hat = f_amp * (N*N) * F        # scale to physical units (fft2 is unnormalized)

    def _rhs_nonlinear(self, w_hat, gen=None):
        """Nonlinear advection -J(psi,w) + steady ring forcing, spectral."""
        psi_hat = w_hat * self.k2_inv
        u = torch.fft.ifft2(1j*self.ky*psi_hat).real
        v = torch.fft.ifft2(-1j*self.kx*psi_hat).real
        wx = torch.fft.ifft2(1j*self.kx*w_hat).real
        wy = torch.fft.ifft2(1j*self.ky*w_hat).real
        adv = u*wx + v*wy                                   # u.grad w
        adv_hat = torch.fft.fft2(adv) * self.dealias
        return -adv_hat + self.F_hat

    def step(self, w_hat, dt, gen):
        E = torch.exp(self.Lin*dt); E2 = torch.exp(self.Lin*dt/2)
        k1 = dt*self._rhs_nonlinear(w_hat, gen)
        k2 = dt*self._rhs_nonlinear(E2*(w_hat + k1/2), gen)
        k3 = dt*self._rhs_nonlinear(E2*w_hat + k2/2, gen)
        k4 = dt*self._rhs_nonlinear(E*w_hat + E2*k3, gen)
        return E*w_hat + (E*k1 + 2*E2*(k2+k3) + k4)/6.0

    def energy_spectrum(self, w_hat):
        """Radially-averaged energy spectrum E(k)=|u_hat|^2/2 = |w_hat|^2/(2k^2)."""
        Ek_dens = (w_hat.abs()**2) * self.k2_inv / 2.0
        kint = self.kmag.round().long()
        kmax = self.N//2
        E = torch.zeros(kmax, device=self.device, dtype=self.dtype)
        for k in range(1, kmax):
            m = kint == k
            if m.any():
                E[k] = Ek_dens[m].sum()
        return E

    def run(self, steps, dt, seed=0, spinup=0, save_every=0, verbose=False):
        gen = torch.Generator(device=self.device).manual_seed(seed)
        w_hat = torch.fft.fft2(torch.randn(self.N, self.N, generator=gen,
                     device=self.device, dtype=self.dtype)) * self.ring
        snaps = []
        for it in range(steps):
            w_hat = self.step(w_hat, dt, gen)
            if verbose and it % max(1, steps//10) == 0:
                w = torch.fft.ifft2(w_hat).real
                print(f"  step {it:6d}  enstrophy={0.5*(w**2).mean().item():.4e}  "
                      f"max|w|={w.abs().max().item():.3f}")
            if save_every and it >= spinup and (it-spinup) % save_every == 0:
                snaps.append(torch.fft.ifft2(w_hat).real.to(torch.float32).cpu())
        return w_hat, snaps


if __name__ == "__main__":
    import time
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sim = NS2D(N=256, nu=2e-15, p=2, mu=0.08, kf=4.0, f_amp=0.6, device=dev)
    t0 = time.time()
    w_hat, _ = sim.run(steps=6000, dt=2e-3, seed=1, verbose=True)
    E = sim.energy_spectrum(w_hat).cpu().numpy()
    import numpy as np
    for (a, b) in [(6, 40), (8, 60), (10, 80)]:
        kk = np.arange(a, b)
        sl = np.polyfit(np.log(kk), np.log(E[a:b]+1e-30), 1)[0]
        print(f"energy spectrum slope k in [{a},{b}]: {sl:+.2f}  (2D enstrophy cascade ~ -3)")
    print(f"frac enstrophy k>32: {(E[32:]*np.arange(32,len(E))**2).sum()/(E[1:]*np.arange(1,len(E))**2).sum():.3f}")
    print(f"[{time.time()-t0:.1f}s]")
