"""
Step 3a — generate 128^3 forced-3D-turbulence DNS (verified Kolmogorov k^-5/3).

Config verified 2026-07: nu=0.0016, kf=2, f_amp=1.0, dt=1.5e-3 -> genuine -5/3 over
k in [4,30] (slope -1.64), no thermalization. Wider/cleaner inertial range than 48^3.

Saves velocity snapshots at FULL 128^3 (the point is more inertial range) and prints
the measured spectrum slope so the physics can be confirmed before the operator run.

Runtime ~6-10 min, ~0.8 GB GPU, ~7.5 GB disk.  ->  results/data/turb3d_128_hermitian.npy
"""
import os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from rgno.dns3d import NS3D

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, "results", "data"))
OUT_FILE = "turb3d_128_hermitian.npy"
N = 128
CFG = dict(nu=0.0016, kf=2.0, dkf=0.8, f_amp=1.0)
DT, STRIDE, SPINUP, PER_SEED, SEEDS = 1.5e-3, 15, 4000, 150, [1, 2]


def spec3d(uhat):
    Ek = 0.5*(uhat.abs()**2).sum(0)/(N**6)
    k = torch.fft.fftfreq(N, d=1.0/N).to(uhat.device); kr = torch.fft.rfftfreq(N, d=1.0/N).to(uhat.device)
    KX, KY, KZ = torch.meshgrid(k, k, kr, indexing="ij")
    kint = torch.sqrt(KX**2+KY**2+KZ**2).round().long()
    E = torch.zeros(N//2, device=uhat.device)
    for kk in range(1, N//2):
        m = kint == kk
        if m.any(): E[kk] = Ek[m].sum()
    return E.cpu().numpy()


def gen():
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda"; alls = []; t0 = time.time()
    for si, seed in enumerate(SEEDS):
        sim = NS3D(N=N, device=dev, **CFG)
        g = torch.Generator(device=dev).manual_seed(seed)
        uhat = sim._project(torch.fft.rfftn(torch.randn(3, N, N, N, generator=g,
                    device=dev, dtype=torch.float64), dim=(1, 2, 3)) * sim.ring)
        for it in range(SPINUP):
            uhat = sim.step(uhat, DT)
            if not torch.isfinite(uhat).all():
                print(f"!! DNS blew up at spin-up step {it} (seed {seed}) — reduce dt or nu"); return
        if si == 0:                                  # verify inertial range after spin-up
            E = spec3d(uhat)
            sl = np.polyfit(np.log(np.arange(4, 30)), np.log(E[4:30]+1e-30), 1)[0]
            print(f"[VERIFY] 128^3 spectrum slope k in [4,30] = {sl:+.2f}  (Kolmogorov -1.67)", flush=True)
        snaps = []
        for j in range(PER_SEED):
            for _ in range(STRIDE):
                uhat = sim.step(uhat, DT)
            u = torch.fft.irfftn(uhat, s=(N,)*3, dim=(1, 2, 3))
            snaps.append(u.to(torch.float32).cpu().numpy())
        alls.append(np.stack(snaps))
        print(f"  seed {seed}: {len(snaps)} snaps ({time.time()-t0:.0f}s)", flush=True)
    data = np.stack(alls)                             # (2, 150, 3, 128,128,128)
    np.save(os.path.join(OUT, OUT_FILE), data)
    print(f"SAVED {OUT_FILE} {data.shape} ({data.nbytes/1e9:.1f} GB) [{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    gen()
