"""Generate 3D turbulence dataset: run 96^3 DNS (Kolmogorov k^-5/3), save
velocity snapshots coarse-grained to 48^3 for operator learning."""
import os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from rgno.dns3d import NS3D
from rgno.spectral import coarse_grain3d

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, "results", "data"))
OUT_FILE = "turb3d_hermitian.npy"
NF, NC = 96, 48
CFG = dict(nu=0.003, kf=2.0, dkf=0.8, f_amp=1.0)
DT, STRIDE, SPINUP, PER_SEED, SEEDS = 2.5e-3, 20, 4000, 260, [1, 2]


def target_grid_projection(u):
    """Remove target-grid Nyquist ambiguity and reapply the Leray projection."""
    uh = torch.fft.rfftn(u, dim=(1, 2, 3))
    k = torch.fft.fftfreq(NC, d=1.0 / NC).to(u.device, u.dtype)
    kr = torch.fft.rfftfreq(NC, d=1.0 / NC).to(u.device, u.dtype)
    KX, KY, KZ = torch.meshgrid(k, k, kr, indexing="ij")
    K = torch.stack([KX, KY, KZ])
    k2 = (K * K).sum(0)
    k2i = torch.where(k2 == 0, torch.zeros_like(k2), 1.0 / k2)
    nyquist = ((KX.abs() == NC / 2) | (KY.abs() == NC / 2)
                | (KZ.abs() == NC / 2))
    uh = uh.masked_fill(nyquist.unsqueeze(0), 0)
    uh = uh - K * ((K * uh).sum(0) * k2i).unsqueeze(0)
    return torch.fft.irfftn(uh, s=(NC,) * 3, dim=(1, 2, 3))


def gen():
    dev = "cuda"; alls = []; t0 = time.time()
    for seed in SEEDS:
        sim = NS3D(N=NF, device=dev, **CFG)
        g = torch.Generator(device=dev).manual_seed(seed)
        uhat = sim._project(torch.fft.rfftn(torch.randn(3, NF, NF, NF, generator=g,
                    device=dev, dtype=torch.float64), dim=(1, 2, 3)) * sim.ring)
        for _ in range(SPINUP): uhat = sim.step(uhat, DT)
        snaps = []
        for j in range(PER_SEED):
            for _ in range(STRIDE): uhat = sim.step(uhat, DT)
            u = torch.fft.irfftn(uhat, s=(NF,)*3, dim=(1, 2, 3))      # (3,96,96,96)
            uc = target_grid_projection(coarse_grain3d(u, NC))         # (3,48,48,48)
            snaps.append(uc.to(torch.float32).cpu().numpy())
        alls.append(np.stack(snaps))
        print(f"  seed {seed}: {len(snaps)} snaps ({time.time()-t0:.0f}s)")
    data = np.stack(alls)                                             # (nseed,PER,3,48,48,48)
    np.save(os.path.join(OUT, OUT_FILE), data)
    print(f"saved {OUT_FILE} {data.shape} ({data.nbytes/1e6:.0f}MB) [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    gen()
