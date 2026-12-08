"""
Background job — the nonlinear port-Hamiltonian RG-NO (2D + 3D).

Structure-preserving operator: conservative (energy/enstrophy-conserving) nonlinear
bracket + octave-tied dissipative bracket (>=0) + low-k forcing.  Trained with
pushforward AND a spectral (energy) matching loss so the forcing<->dissipation
balance is learned (fixing the steady decay of short-horizon training). The continuous
dynamics is energy-bounded; non-collapse is evaluated empirically. Evaluates long-rollout stability +
spectral fidelity.  Detached / not time-limited.  Writes results/porthamiltonian.json.
"""
import os, sys, json, time
import numpy as np, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from rgno.sweep import PortHamiltonianRGNO2d, PortHamiltonianRGNO3d
from rgno.spectral import coarse_grain, energy_spectrum, kinetic_energy_spectrum3d

DEV = "cuda"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


# -- differentiable radial spectrum via a precomputed bin matrix ------------- #
def bin_matrix(N, dev, dim=2):
    k1 = torch.fft.fftfreq(N, d=1.0/N).to(dev)
    if dim == 2:
        KX, KY = torch.meshgrid(k1, k1, indexing="ij"); kmag = torch.sqrt(KX**2+KY**2)
    else:
        KX, KY, KZ = torch.meshgrid(k1, k1, k1, indexing="ij"); kmag = torch.sqrt(KX**2+KY**2+KZ**2)
    kint = kmag.round().long().flatten(); nb = N//2
    M = torch.zeros(nb, kint.numel(), device=dev)
    for k in range(1, nb):
        M[k] = (kint == k).float()
    return M, kmag.flatten()


def spec_loss(pred, targ, M, k2i, dim=2):
    if dim == 2:
        Pp = (torch.fft.fft2(pred).abs()**2).flatten(1); Pt = (torch.fft.fft2(targ).abs()**2).flatten(1)
    else:
        # pred/targ are three-component velocity fields. Sum component energies
        # before shell binning; unlike 2-D vorticity, velocity energy has no k^-2 factor.
        Pp = (torch.fft.fftn(pred, dim=(-3, -2, -1)).abs()**2).sum(1).flatten(1)
        Pt = (torch.fft.fftn(targ, dim=(-3, -2, -1)).abs()**2).sum(1).flatten(1)
    Ep = torch.log((Pp*k2i) @ M.T + 1e-8); Et = torch.log((Pt*k2i) @ M.T + 1e-8)
    return torch.nn.functional.mse_loss(Ep[:, 2:], Et[:, 2:])


# ============================ 2D ============================ #
def run_2d(epochs=90):
    torch.manual_seed(0)
    d = np.load(os.path.join(ROOT, "results", "data", "turb256.npy"))
    # Match the leakage-free Appendix-A rerun: normalization is estimated inside its
    # early training window, one-step evaluation uses the true test block, and long
    # rollouts use the same five tail ICs.
    SCALE = float(torch.tensor(d[:, :60]).std())
    def cg(a): return coarse_grain(torch.tensor(a).cuda(), 64)
    # Contiguous temporal blocks: train starts are restricted so the complete K-step
    # pushforward target remains below frame 480; test is [570,640), after validation.
    # Rollout ICs come from the held-out tail t>=650. No temporal shuffling/leakage.
    TR_END, TE_BEG, TE_END = 480, 570, 640
    K = 3
    tr = np.array([(s, t) for s in range(5) for t in range(0, TR_END-K)])
    te = np.array([(s, t) for s in range(5) for t in range(TE_BEG, TE_END)])
    ref = cg(d[:, 650:].reshape(-1, 256, 256)); _, Er = energy_spectrum(ref); Er = Er.cpu().numpy(); kref = np.arange(6, 28)
    M, kmag = bin_matrix(64, DEV, 2); k2i = torch.where(kmag == 0, torch.zeros_like(kmag), 1.0/kmag**2)
    net = PortHamiltonianRGNO2d(N=64, nsub=6, visc_fix=1e-4, n_phi=14).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    tg = [cg(d[tr[:, 0], tr[:, 1]+k]).cpu()/SCALE for k in range(K+1)]
    for ep in range(epochs):
        p = torch.randperm(len(tr), device=DEV)
        for i in range(0, len(tr), 24):
            j = p[i:i+24].cpu(); opt.zero_grad(); h = tg[0][j].cuda().unsqueeze(1); loss = 0.0
            for k in range(1, K+1):
                h = net(h); yk = tg[k][j].cuda().unsqueeze(1)
                loss = loss + torch.nn.functional.mse_loss(h, yk) + 0.3*spec_loss(h[:, 0], yk[:, 0], M, k2i, 2)
            if not torch.isfinite(loss): continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        sch.step()
    # eval
    T0 = cg(d[te[:, 0], te[:, 1]]).cpu(); T1 = cg(d[te[:, 0], te[:, 1]+1]).cpu()
    with torch.no_grad():
        P = torch.cat([net((T0[i:i+64].cuda()/SCALE).unsqueeze(1)).squeeze(1)*SCALE for i in range(0, len(T0), 64)])
        acc = (torch.linalg.vector_norm((P-T1.cuda()).flatten(1), dim=1)/torch.linalg.vector_norm(T1.cuda().flatten(1), dim=1)).mean().item()
        ars, ses = [], []
        for (s, t) in [(0, 650), (1, 660), (2, 670), (3, 680), (4, 690)]:   # #13 held-out-tail ICs
            w = cg(d[s, t:t+1])[0].clone(); a0 = w.abs().max().item(); sp = []; ok = True
            for it in range(1000):
                w = net((w/SCALE).unsqueeze(0).unsqueeze(0)).squeeze()*SCALE
                if not torch.isfinite(w).all(): ars.append(np.inf); ses.append(np.nan); ok = False; break
                if it > 500 and it % 25 == 0: _, E = energy_spectrum(w.unsqueeze(0)); sp.append(E.cpu().numpy())
            if ok:
                Em = np.mean(sp, 0); ars.append(w.abs().max().item()/a0)
                ses.append(float(np.linalg.norm(np.log(Em[kref]+1e-30)-np.log(Er[kref]+1e-30))/np.linalg.norm(np.log(Er[kref]+1e-30))))
    torch.save(net.state_dict(), os.path.join(ROOT, "results", "ckpt_ph2d.pt"))
    return dict(params=net.n_params(), onestep=acc, amp_ratio=float(np.median(ars)),
                blowup=float(np.mean([a == np.inf for a in ars])), specerr=float(np.nanmean(ses)),
                dt=float(net.log_dt.exp().item()))


# ============================ 3D ============================ #
def run_3d(epochs=60):
    torch.manual_seed(0)
    D = np.load(os.path.join(ROOT, "results", "data", "turb3d_hermitian.npy"))
    # Trajectory 1 is held out for testing; normalization uses trajectory 0 only.
    SCALE = float(torch.tensor(D[0, :40]).std())
    def spec(u): _, E = kinetic_energy_spectrum3d(u); return E.cpu().numpy()
    refE = np.mean([
        spec(torch.tensor(D[1, t], dtype=torch.float32, device=DEV))
        for t in range(0, D.shape[1], 20)
    ], axis=0)
    kref = np.arange(3, 16)
    M, kmag = bin_matrix(48, DEV, 3)
    spectral_weight = torch.ones_like(kmag)
    # Strict trajectory split: trajectory 0 supplies training pairs; trajectory 1 is
    # untouched until one-step evaluation and long-rollout reporting.
    tr = np.array([(0, t) for t in range(D.shape[1]-2)])
    te = np.array([(1, t) for t in range(60)])
    def get(ix, off): return torch.tensor(D[ix[:, 0], ix[:, 1]+off], dtype=torch.float32)
    net = PortHamiltonianRGNO3d(N=48, nsub=4, visc_fix=2e-3, n_phi=12).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    K = 2; tg = [get(tr, k)/SCALE for k in range(K+1)]
    for ep in range(epochs):
        p = torch.randperm(len(tr))
        for i in range(0, len(tr), 4):
            j = p[i:i+4]; opt.zero_grad(); h = tg[0][j].to(DEV); loss = 0.0
            for k in range(1, K+1):
                h = net(h); yk = tg[k][j].to(DEV)
                loss = loss + torch.nn.functional.mse_loss(h, yk) + 0.3*spec_loss(
                    h, yk, M, spectral_weight, 3
                )
            if not torch.isfinite(loss): continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        sch.step()
    with torch.no_grad():
        Xte, Yte = get(te, 0), get(te, 1)
        P = torch.cat([net(Xte[i:i+8].to(DEV)/SCALE)*SCALE for i in range(0, len(Xte), 8)])
        acc = (torch.linalg.vector_norm((P-Yte.to(DEV)).flatten(1), dim=1)/torch.linalg.vector_norm(Yte.to(DEV).flatten(1), dim=1)).mean().item()
        ars, ses = [], []
        for (s, t) in [(1, 20), (1, 70), (1, 120), (1, 170), (1, 220)]:
            u = torch.tensor(D[s, t]).cuda(); a0 = u.abs().max().item(); sp = []; ok = True
            for it in range(600):
                u = net((u/SCALE).unsqueeze(0)).squeeze(0)*SCALE
                if not torch.isfinite(u).all(): ars.append(np.inf); ses.append(np.nan); ok = False; break
                if it > 300 and it % 20 == 0: sp.append(spec(u))
            if ok:
                Em = np.mean(sp, 0); ars.append(u.abs().max().item()/a0)
                ses.append(float(np.linalg.norm(np.log(Em[kref]+1e-30)-np.log(refE[kref]+1e-30))/np.linalg.norm(np.log(refE[kref]+1e-30))))
    torch.save(net.state_dict(), os.path.join(ROOT, "results", "ckpt_ph3d.pt"))
    return dict(params=net.n_params(), onestep=acc, amp_ratio=float(np.median(ars)),
                blowup=float(np.mean([a == np.inf for a in ars])), specerr=float(np.nanmean(ses)),
                learned_internal_dt=float(net.log_dt.exp().detach()),
                ref_slope=float(np.polyfit(np.log(np.arange(3, 16)), np.log(refE[3:16]+1e-30), 1)[0]),
                protocol=dict(data="turb3d_hermitian.npy",
                              normalization="trajectory 0 frames 0:40 only",
                              training_trajectory=0, test_trajectory=1,
                              test_ics=[[1, 20], [1, 70], [1, 120], [1, 170], [1, 220]],
                              rollout_steps=600,
                              data_operator_step=0.05,
                              physical_horizon=30.0,
                              spectrum="full three-component kinetic energy"))


def main():
    path = os.path.join(ROOT, "results", "porthamiltonian.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    run2d = "--3d-only" not in sys.argv
    run3d = "--2d-only" not in sys.argv
    if run2d:
        t0 = time.time(); out["ph2d"] = run_2d()
        print("PH-2D:", out["ph2d"], f"[{time.time()-t0:.0f}s]", flush=True)
        json.dump(out, open(path, "w"), indent=2)
    if run3d:
        t1 = time.time(); out["ph3d"] = run_3d()
        print("PH-3D:", out["ph3d"], f"[{time.time()-t1:.0f}s]", flush=True)
        json.dump(out, open(path, "w"), indent=2)
    print("DONE -> results/porthamiltonian.json", flush=True)


if __name__ == "__main__":
    main()
