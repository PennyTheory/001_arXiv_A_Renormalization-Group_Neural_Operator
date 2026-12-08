"""
Generate the multi-resolution forced-2D-turbulence dataset.

Runs the locked DNS config at 256^2, discards spin-up, then stores decorrelated
vorticity snapshots at a fixed stride.  Solution-operator pairs (omega_t,
omega_{t+dt}) are formed from consecutive snapshots.  Cross-resolution splits are
obtained later by spectral truncation (rgno.spectral.truncate).
"""
import os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from rgno.dns import NS2D

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, "results", "data"))
CFG = dict(N=256, nu=1e-14, p=2, mu=0.1, kf=4, dkf=1.0, f_amp=0.5)
DT = 1e-3
STRIDE = 25          # steps between stored snapshots (~half eddy-turnover)
SPINUP = 6000
PER_SEED = 700       # snapshots per seed
SEEDS = [1, 2, 3, 4, 5]


def gen():
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    all_snaps = []
    t0 = time.time()
    for si, seed in enumerate(SEEDS):
        sim = NS2D(device=dev, **CFG)
        gen = torch.Generator(device=dev).manual_seed(seed)
        w_hat = torch.fft.fft2(torch.randn(CFG["N"], CFG["N"], generator=gen,
                    device=dev, dtype=torch.float64)) * sim.ring
        for it in range(SPINUP):
            w_hat = sim.step(w_hat, DT, gen)
        snaps = []
        for j in range(PER_SEED):
            for _ in range(STRIDE):
                w_hat = sim.step(w_hat, DT, gen)
            snaps.append(torch.fft.ifft2(w_hat).real.to(torch.float32).cpu().numpy())
        all_snaps.append(np.stack(snaps))
        print(f"  seed {seed}: {len(snaps)} snaps  ({time.time()-t0:.0f}s)")
    data = np.stack(all_snaps)                        # (n_seed, PER_SEED, 256, 256)
    np.save(os.path.join(OUT, "turb256.npy"), data)
    print(f"saved turb256.npy {data.shape} ({data.nbytes/1e6:.0f} MB)  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    gen()
