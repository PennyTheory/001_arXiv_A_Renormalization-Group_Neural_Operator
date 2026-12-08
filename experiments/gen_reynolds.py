"""Generate forced-2D-turbulence DNS at three Reynolds numbers (via hyperviscosity),
all sharing the k^-3 enstrophy-cascade fixed point but with different dissipation
scales diagnosed after generation. Used for the cross-Re robustness experiment."""
import os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from rgno.dns import NS2D

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, "results", "data"))
RE = {"lo": 3e-6, "med": 3e-7, "hi": 3e-8}      # diagnosed k_d ~ 27 / 44 / 87
DT, STRIDE, SPINUP, PER_SEED, SEEDS = 1e-3, 25, 8000, 500, [1, 2, 3]


def gen():
    dev = "cuda"
    for tag, nu in RE.items():
        t0 = time.time(); alls = []
        for seed in SEEDS:
            sim = NS2D(N=256, nu=nu, p=2, mu=0.1, kf=4, dkf=1.0, f_amp=0.5, device=dev)
            g = torch.Generator(device=dev).manual_seed(seed)
            w = torch.fft.fft2(torch.randn(256, 256, generator=g, device=dev, dtype=torch.float64))*sim.ring
            for _ in range(SPINUP): w = sim.step(w, DT, g)
            snaps = []
            for j in range(PER_SEED):
                for _ in range(STRIDE): w = sim.step(w, DT, g)
                snaps.append(torch.fft.ifft2(w).real.to(torch.float32).cpu().numpy())
            alls.append(np.stack(snaps))
        data = np.stack(alls)
        np.save(os.path.join(OUT, f"turbRe_{tag}.npy"), data)
        print(f"Re[{tag}] nu={nu:.0e}: {data.shape} ({data.nbytes/1e6:.0f}MB) [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    gen()
