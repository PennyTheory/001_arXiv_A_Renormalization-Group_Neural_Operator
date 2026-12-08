"""
dns3d.py — GPU pseudospectral 3D Navier-Stokes DNS (velocity form).

Incompressible NS in the rotational form
    du/dt = P[ u x omega ] - nu k^2 u + f ,     omega = curl u ,
with P the projection onto divergence-free fields (removes pressure),
2/3 dealiasing, and integrating-factor RK4 for the viscous part.  Low-wavenumber
forcing sustains a statistically steady state whose energy spectrum develops the
Kolmogorov  E(k) ~ k^{-5/3}  inertial range — the 3D substrate for the RG-NO.
"""
from __future__ import annotations
import torch


class NS3D:
    def __init__(self, N=64, nu=6e-3, kf=2.5, dkf=1.0, f_amp=0.6,
                 device="cuda", dtype=torch.float64):
        self.N, self.device, self.dtype = N, device, dtype
        k = torch.fft.fftfreq(N, d=1.0/N).to(device, dtype)
        kr = torch.fft.rfftfreq(N, d=1.0/N).to(device, dtype)
        KX, KY, KZ = torch.meshgrid(k, k, kr, indexing="ij")
        self.K = torch.stack([KX, KY, KZ])                    # (3, N, N, N//2+1)
        k2 = (self.K**2).sum(0)
        self.k2 = k2
        self.k2inv = torch.where(k2 == 0, torch.zeros_like(k2), 1.0/k2)
        self.kmag = torch.sqrt(k2)
        self.Lin = -nu * k2
        kmaxd = N/3.0
        self.dealias = ((KX.abs() <= kmaxd) & (KY.abs() <= kmaxd) & (KZ.abs() <= kmaxd)).to(dtype)
        self.ring = ((self.kmag >= kf-dkf) & (self.kmag <= kf+dkf))
        # steady divergence-free forcing on the low-k ring (fixed random phases),
        # normalized so the physical forcing has RMS ~ f_amp (Parseval-consistent).
        # Generate the forcing in PHYSICAL space first, then transform: rfftn of a real
        # field is Hermitian by construction, so the low-k/Nyquist boundary planes satisfy
        # the 2-D Hermitian symmetry (the earlier "random complex half-spectrum" build left
        # those planes non-Hermitian, i.e. inconsistent with the real field irfftn produces).
        # The ring mask and the Leray projection are even in k and hence preserve the
        # Hermitian symmetry, so self.F stays a valid rfft of a real, divergence-free field.
        g = torch.Generator(device=device).manual_seed(7)
        f0 = torch.randn(3, N, N, N, generator=g, device=device, dtype=dtype)    # real physical field
        F = torch.fft.rfftn(f0, dim=(1, 2, 3))                                   # Hermitian by construction
        F = self._project(F * self.ring)
        f_phys = torch.fft.irfftn(F, s=(N,)*3, dim=(1, 2, 3))    # normalize to physical RMS = f_amp
        self.F = F * (f_amp / (f_phys.std() + 1e-12))

    def _project(self, vhat):
        kdotv = (self.K * vhat).sum(0)                        # (N,N,Nr)
        return vhat - self.K * (kdotv * self.k2inv)[None]

    def _curl(self, uhat):
        K = self.K
        return 1j*torch.stack([K[1]*uhat[2]-K[2]*uhat[1],
                               K[2]*uhat[0]-K[0]*uhat[2],
                               K[0]*uhat[1]-K[1]*uhat[0]])

    def _rhs(self, uhat):
        wh = self._curl(uhat)
        u = torch.fft.irfftn(uhat, s=(self.N,)*3, dim=(1, 2, 3))
        w = torch.fft.irfftn(wh, s=(self.N,)*3, dim=(1, 2, 3))
        # u x omega  (physical)
        uxw = torch.stack([u[1]*w[2]-u[2]*w[1],
                           u[2]*w[0]-u[0]*w[2],
                           u[0]*w[1]-u[1]*w[0]])
        nl = torch.fft.rfftn(uxw, dim=(1, 2, 3)) * self.dealias
        return self._project(nl) + self.F

    def step(self, uhat, dt):
        E = torch.exp(self.Lin*dt); E2 = torch.exp(self.Lin*dt/2)
        k1 = dt*self._rhs(uhat)
        k2 = dt*self._rhs(E2*(uhat + k1/2))
        k3 = dt*self._rhs(E2*uhat + k2/2)
        k4 = dt*self._rhs(E*uhat + E2*k3)
        return E*uhat + (E*k1 + 2*E2*(k2+k3) + k4)/6.0

    def energy_spectrum(self, uhat):
        Ek = 0.5*(uhat.abs()**2).sum(0) / (self.N**6)
        kint = self.kmag.round().long()
        E = torch.zeros(self.N//2, device=self.device, dtype=self.dtype)
        for k in range(1, self.N//2):
            m = kint == k
            if m.any():
                E[k] = Ek[m].sum()
        return E

    def run(self, steps, dt, seed=0, spinup=0, save_every=0, comp=0):
        g = torch.Generator(device=self.device).manual_seed(seed)
        uhat = self._project(torch.fft.rfftn(
            torch.randn(3, self.N, self.N, self.N, generator=g, device=self.device, dtype=self.dtype),
            dim=(1, 2, 3)) * self.ring)
        snaps = []
        for it in range(steps):
            uhat = self.step(uhat, dt)
            if save_every and it >= spinup and (it-spinup) % save_every == 0:
                w = self._curl(uhat)
                field = torch.fft.irfftn(w[comp], s=(self.N,)*3, dim=(0, 1, 2))  # a vorticity comp
                snaps.append(field.to(torch.float32).cpu().numpy())
        return uhat, snaps


if __name__ == "__main__":
    import time, numpy as np
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sim = NS3D(N=64, nu=6e-3, kf=2.5, f_amp=0.6, device=dev)
    uhat, _ = sim.run(4000, 4e-3, seed=1)
    E = sim.energy_spectrum(uhat).cpu().numpy()
    for (a, b) in [(3, 12), (2, 16), (4, 20)]:
        kk = np.arange(a, b)
        sl = np.polyfit(np.log(kk), np.log(E[a:b]+1e-30), 1)[0]
        print(f"3D energy spectrum slope k in [{a},{b}]: {sl:+.2f}  (Kolmogorov -5/3=-1.67)")
    u = torch.fft.irfftn(uhat, s=(64,)*3, dim=(1, 2, 3))
    print("KE =", 0.5*(u**2).sum(0).mean().item())
