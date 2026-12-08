"""
run_ph_capacity.py — CLOSE THE LOOP: does the port-Hamiltonian operator stay stable as
its capacity grows, unlike the base RG-NO?  (manuscript §VI-C/§VI-D centerpiece.)

The base RG-NO's stability is capacity-conditional: sweeping angular capacity n_theta =
4,8,16,32 improves one-step accuracy but drives blow-up 0 -> 36/60, and spectral
normalization does not fix it (run_capacity_stability.py).  Theorem 4 predicts the
port-Hamiltonian operator is DIFFERENT: its stability comes from the conservative-bracket
STRUCTURE, not the learned weights, so it should stay bounded at every capacity.

We test this directly by sweeping the port-Hamiltonian capacity n_phi in {4,8,16,32}
(the octave-tied Hamiltonian/dissipation resolution — the direct analogue of the base
operator's n_theta) under a clean temporal-split protocol (no leakage), training with the
same pushforward + spectral-matching loss as train_porthamiltonian.py, then measuring
blow-up over 5 seeds x 12 held-out-tail ICs x 800-step rollouts (identical to Table 1).

  -> results/ph_capacity.json
"""
import os, sys, json, time
import numpy as np, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
from rgno.sweep import PortHamiltonianRGNO2d
from rgno.spectral import coarse_grain, energy_spectrum

DEV = "cuda"
d = np.load(os.path.join(ROOT, "results", "data", "turb256.npy"))
S, T = d.shape[:2]
SCALE = float(torch.tensor(d[:, :60]).std())

# ---- clean temporal split (same blocks/ICs as run_all.py; NO random shuffle) ----
GAP = 10; TR_END = 480; TE_BEG = 570; TE_END = 640; IC_BEG = 650
ROLL = 800; BLOWUP = 3.0; NSEED = 5
ICS = [(0, 650), (1, 660), (2, 670), (3, 680), (4, 690), (0, 680),
       (1, 690), (2, 650), (3, 660), (4, 670), (0, 695), (2, 685)]
NPHIS = [4, 8, 16, 32]
kref = np.arange(6, 28)
K = 3   # pushforward horizon


def cg(a): return coarse_grain(torch.tensor(a).to(DEV), 64)

_Eref = None
def ref_spec():
    global _Eref
    if _Eref is None:
        ref = cg(d[:, IC_BEG::10].reshape(-1, 256, 256)); _, E = energy_spectrum(ref); _Eref = E.cpu().numpy()
    return _Eref


def bin_matrix(N):
    k1 = torch.fft.fftfreq(N, d=1.0/N).to(DEV)
    KX, KY = torch.meshgrid(k1, k1, indexing="ij"); kmag = torch.sqrt(KX**2+KY**2)
    kint = kmag.round().long().flatten(); nb = N//2
    M = torch.zeros(nb, kint.numel(), device=DEV)
    for k in range(1, nb):
        M[k] = (kint == k).float()
    k2i = torch.where(kmag.flatten() == 0, torch.zeros_like(kmag.flatten()), 1.0/kmag.flatten()**2)
    return M, k2i


def spec_loss(pred, targ, M, k2i):
    Pp = (torch.fft.fft2(pred).abs()**2).flatten(1); Pt = (torch.fft.fft2(targ).abs()**2).flatten(1)
    Ep = torch.log((Pp*k2i) @ M.T + 1e-8); Et = torch.log((Pt*k2i) @ M.T + 1e-8)
    return torch.nn.functional.mse_loss(Ep[:, 2:], Et[:, 2:])


def train(n_phi, seed, epochs=90):
    torch.manual_seed(seed)
    M, k2i = bin_matrix(64)
    net = PortHamiltonianRGNO2d(N=64, nsub=6, visc_fix=1e-4, n_phi=n_phi).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    # training pairs from the temporal TRAIN block only (t in [0,TR_END)), pushforward K
    ix = np.array([(s, t) for s in range(S) for t in range(0, TR_END-K)])
    tg = [cg(d[ix[:, 0], ix[:, 1]+k]).cpu()/SCALE for k in range(K+1)]
    n = len(ix)
    for ep in range(epochs):
        p = torch.randperm(n)
        for i in range(0, n, 24):
            j = p[i:i+24]; opt.zero_grad(); h = tg[0][j].to(DEV).unsqueeze(1); loss = 0.0
            for k in range(1, K+1):
                h = net(h); yk = tg[k][j].to(DEV).unsqueeze(1)
                loss = loss + torch.nn.functional.mse_loss(h, yk) + 0.3*spec_loss(h[:, 0], yk[:, 0], M, k2i)
            if not torch.isfinite(loss): continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        sch.step()
    return net


def onestep_err(net):
    ix = np.array([(s, t) for s in range(S) for t in range(TE_BEG, TE_END)])
    X = cg(d[ix[:, 0], ix[:, 1]]).cpu(); Y = cg(d[ix[:, 0], ix[:, 1]+1]).cpu()
    with torch.no_grad():
        P = torch.cat([net((X[i:i+64].to(DEV)/SCALE).unsqueeze(1)).squeeze(1)*SCALE for i in range(0, len(X), 64)])
    return (torch.linalg.vector_norm((P-Y.to(DEV)).flatten(1), dim=1) /
            torch.linalg.vector_norm(Y.to(DEV).flatten(1), dim=1)).mean().item()


def rollout(net, ic):
    w = ic.clone(); a0 = w.abs().max().item(); amax = a0; blow = False; sp = []
    max_rms_normalized = float(torch.sqrt(torch.mean((w/SCALE)**2)).item())
    with torch.no_grad():
        for it in range(ROLL):
            w = net((w/SCALE).unsqueeze(0).unsqueeze(0)).squeeze()*SCALE
            a = w.abs().max().item(); amax = max(amax, a)
            max_rms_normalized = max(
                max_rms_normalized, float(torch.sqrt(torch.mean((w/SCALE)**2)).item())
            )
            if not np.isfinite(a) or a >= BLOWUP*a0:
                blow = True; break
            if it > ROLL//2 and it % 25 == 0:
                _, E = energy_spectrum(w.unsqueeze(0)); sp.append(E.cpu().numpy())
    if blow or not sp:
        return dict(blow=blow, amp=amax/a0, specerr=np.nan,
                    max_rms_normalized=max_rms_normalized)
    Em = np.mean(sp, 0); Er = ref_spec()
    se = float(np.linalg.norm(np.log(Em[kref]+1e-30)-np.log(Er[kref]+1e-30))/np.linalg.norm(np.log(Er[kref]+1e-30)))
    return dict(blow=False, amp=w.abs().max().item()/a0, specerr=se,
                max_rms_normalized=max_rms_normalized)


@torch.no_grad()
def model_diagnostics(net, probe_ics):
    KX, KY, k2i, kmag, tile, dealias, fmask = net._geom(64, DEV)
    d_k = torch.nn.functional.softplus(net.dloss)[tile] + net.visc_fix*kmag**2
    Fraw = torch.view_as_complex(net.force.permute(1, 2, 0).contiguous())[None]*fmask[None]
    Fh = torch.fft.fft2(torch.fft.ifft2(Fraw).real)
    phi_rms = float(torch.sqrt(torch.mean(torch.fft.ifft2(Fh).real**2)).item())
    dmin = float(d_k.min().item())
    latent = float(net.log_dt.exp().item())

    # Step doubling: one latent step versus two half latent steps on held-out states.
    original = net.log_dt.detach().clone()
    defects = []
    for ic in probe_ics:
        x = (ic/SCALE).unsqueeze(0).unsqueeze(0)
        net.log_dt.data.copy_(original)
        y_full = net(x)
        net.log_dt.data.copy_(original - np.log(2.0))
        y_half = net(net(x))
        defects.append(float(
            torch.linalg.vector_norm((y_full-y_half).flatten()) /
            torch.linalg.vector_norm(y_half.flatten()).clamp_min(1e-12)
        ))
    net.log_dt.data.copy_(original)
    return dict(
        latent_step=latent,
        substep=latent/net.nsub,
        d_min=dmin,
        forcing_rms=phi_rms,
        continuous_absorbing_radius_rms=(phi_rms/dmin if dmin > 0 else None),
        step_doubling_rel_max=max(defects),
        step_doubling_rel_mean=float(np.mean(defects)),
    )


def run_config(n_phi):
    blow = 0; nroll = 0; amps = []; ses = []; os1 = []; params = None
    seed_metrics = []; per_seed_failures = []
    ckpt_dir = os.path.join(ROOT, "results", "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    probes = [cg(d[s, fr:fr+1])[0] for (s, fr) in ICS[:3]]
    for sd in range(NSEED):
        net = train(n_phi, sd); params = net.n_params()
        os_seed = onestep_err(net); os1.append(os_seed)
        diag = model_diagnostics(net, probes)
        seed_blow = 0; seed_radii = []
        for (s_ic, fr) in ICS:
            ic = cg(d[s_ic, fr:fr+1])[0]
            r = rollout(net, ic); nroll += 1
            seed_radii.append(r["max_rms_normalized"])
            if r["blow"]: blow += 1; seed_blow += 1
            else: amps.append(r["amp"]); ses.append(r["specerr"])
        diag.update(seed=sd, onestep=os_seed, failures=seed_blow,
                    realized_max_rms=max(seed_radii))
        seed_metrics.append(diag); per_seed_failures.append(seed_blow)
        torch.save(net.state_dict(), os.path.join(
            ckpt_dir, f"ph_capacity_nphi{n_phi}_seed{sd}.pt"
        ))
    return dict(n_phi=n_phi, params=params, onestep_mean=float(np.mean(os1)),
                onestep_std=float(np.std(os1)), blowup=blow, nroll=nroll,
                per_seed_failures=per_seed_failures, seed_metrics=seed_metrics,
                amp_med=(float(np.median(amps)) if amps else None),
                specerr_mean=(float(np.nanmean(ses)) if ses else None))


def main():
    out = []
    for np_ in NPHIS:
        t0 = time.time(); r = run_config(np_); out.append(r)
        print(f"n_phi={np_:2d} | p={r['params']:>7,} 1step={r['onestep_mean']:.4f}±{r['onestep_std']:.4f} "
              f"blow={r['blowup']}/{r['nroll']} amp={r['amp_med']} specErr={r['specerr_mean']} "
              f"[{time.time()-t0:.0f}s]", flush=True)
        json.dump(out, open(os.path.join(ROOT, "results", "ph_capacity.json"), "w"), indent=2)
    print("saved results/ph_capacity.json")


if __name__ == "__main__":
    main()
