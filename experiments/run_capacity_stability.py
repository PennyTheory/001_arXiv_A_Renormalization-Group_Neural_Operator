"""
run_capacity_stability.py — the capacity-stability trade-off in scale-equivariant
operators (manuscript §VI-C-bis, Fig. capacity).

Scientific question raised by the octave-tied design: octave-tying replicates each
tile's spectral response across ALL octaves, so the base RG-NO is stable iff every
trained tile is contractive (Theorem 2's hypothesis).  Adding angular capacity
(n_theta = 4,8,16,32) improves one-step accuracy but raises the chance that some
trained tile becomes expansive -> the *global* accuracy-stability trade-off reappears
as a *per-tile* one.  We also test whether per-tile spectral normalization
(||W_tau||<=1 on the spectral conv) removes it.  Result (reported honestly): it does
NOT by itself, because the residual block's pointwise conv and skip connection are not
constrained -> only the FULL structure-preserving (port-Hamiltonian) operator decouples
stability from capacity.  This experiment is the motivation for §V-B/§VI-C.

Same protocol as run_all.py (temporal split, 5 seeds x 12 held-out-tail ICs x 800-step
rollouts, per-step blow-up), so numbers are directly comparable to Table 1.

  -> results/capacity_stability.json
"""
import os, sys, json, time
import numpy as np, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
from rgno.models import NeuralOperator
from rgno.spectral import coarse_grain, energy_spectrum

DEV = "cuda"
d = np.load(os.path.join(ROOT, "results", "data", "turb256.npy"))
S, T = d.shape[:2]
SCALE = float(torch.tensor(d[:, :60]).std())
GAP = 10; TR_END = 480; TE_BEG = 570; TE_END = 640
IC_BEG = 650
ROLL = 800; BLOWUP = 3.0
NSEED = 5
# 12 held-out-tail ICs (identical to run_all.py)
ICS = [(0, 650), (1, 660), (2, 670), (3, 680), (4, 690), (0, 680),
       (1, 690), (2, 650), (3, 660), (4, 670), (0, 695), (2, 685)]
NTHETAS = [4, 8, 16, 32]
kref = np.arange(6, 28)

_Eref = None
def ref_spec():
    global _Eref
    if _Eref is None:
        ref = coarse_grain(torch.tensor(d[:, IC_BEG::10].reshape(-1, 256, 256)).to(DEV), 64)
        _, E = energy_spectrum(ref); _Eref = E.cpu().numpy()
    return _Eref


def block(res, t0, t1):
    ix = np.array([(s, t) for s in range(S) for t in range(t0, t1)])
    X = torch.tensor(d[ix[:, 0], ix[:, 1]], dtype=torch.float32)
    Y = torch.tensor(d[ix[:, 0], ix[:, 1]+1], dtype=torch.float32)
    return coarse_grain(X.to(DEV), res).cpu(), coarse_grain(Y.to(DEV), res).cpu()


def rel_l2(p, t):
    return (torch.linalg.vector_norm((p-t).flatten(1), dim=1) /
            torch.linalg.vector_norm(t.flatten(1), dim=1)).mean().item()


def train(net, X, Y, epochs=60, bs=32, lr=1e-3):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xs, Ys = (X/SCALE).to(DEV), (Y/SCALE).to(DEV)
    n = len(Xs)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(net(Xs[idx].unsqueeze(1))[:, 0], Ys[idx])
            loss.backward(); opt.step()
        sched.step()
    return net


def rollout(net, ic, steps=ROLL):
    u = (ic/SCALE).to(DEV)
    a0 = u.abs().max().item(); amax = a0; blow = False; fp = None; specs = []
    with torch.no_grad():
        for it in range(steps):
            u = net(u.unsqueeze(0).unsqueeze(0))[0, 0]
            a = u.abs().max().item(); amax = max(amax, a)
            if not np.isfinite(a) or a >= BLOWUP*a0:
                blow = True; fp = it; break
            if it > steps//2 and it % 10 == 0:
                _, E = energy_spectrum((u*SCALE).unsqueeze(0)); specs.append(E.cpu().numpy())
    if blow or not specs:
        return dict(blow=blow, first_passage=fp, amp=(amax/a0), specerr=np.nan, slope=np.nan)
    Em = np.mean(specs, 0); Eref = ref_spec()
    se = float(np.linalg.norm(np.log(Em[kref]+1e-30)-np.log(Eref[kref]+1e-30))/np.linalg.norm(np.log(Eref[kref]+1e-30)))
    sl = float(np.polyfit(np.log(kref), np.log(Em[kref]+1e-30), 1)[0])
    return dict(blow=False, first_passage=None, amp=(u.abs().max().item()/a0), specerr=se, slope=sl)


def _ms(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return (float(np.mean(x)), float(np.std(x)), len(x)) if x else (None, None, 0)


def run_config(n_theta, spectral_norm):
    Xtr, Ytr = block(64, 0, TR_END); Xte, Yte = block(64, TE_BEG, TE_END)
    blow = 0; nroll = 0; amps = []; ses = []; sls = []; os1 = []; params = None
    for sd in range(NSEED):
        torch.manual_seed(sd)
        net = NeuralOperator(kind="rgno", width=32, depth=4, n_theta=n_theta,
                             spectral_norm=spectral_norm).to(DEV)
        net = train(net, Xtr, Ytr, epochs=60); params = net.n_params()
        with torch.no_grad():
            os1.append(rel_l2(net((Xte/SCALE).to(DEV).unsqueeze(1))[:, 0].cpu(), (Yte/SCALE)))
        for (s_ic, fr) in ICS:
            ic = coarse_grain(torch.tensor(d[s_ic, fr]).unsqueeze(0).to(DEV), 64)[0]
            r = rollout(net, ic); nroll += 1
            if r["blow"]: blow += 1
            else:
                amps.append(r["amp"]); ses.append(r["specerr"]); sls.append(r["slope"])
    om, ostd, _ = _ms(os1); sem, sestd, sen = _ms(ses); slm, slstd, sln = _ms(sls)
    ub95 = (1.0 - 0.05**(1.0/nroll)) if blow == 0 else None
    return dict(n_theta=n_theta, spectral_norm=spectral_norm, params=params,
                onestep_mean=om, onestep_std=ostd,
                blowup=blow, nroll=nroll, blowup_upper95=ub95,
                amp_med=(float(np.median(amps)) if amps else None),
                specerr_mean=sem, specerr_std=sestd, specerr_n=sen,
                slope_mean=slm, slope_std=slstd, slope_n=sln)


def main():
    out = []
    for sn in [False, True]:
        for nt in NTHETAS:
            t0 = time.time(); r = run_config(nt, sn); out.append(r)
            print(f"n_theta={nt:2d} specnorm={int(sn)} | p={r['params']:>9,} "
                  f"1step={r['onestep_mean']:.4f}±{r['onestep_std']:.4f} "
                  f"blow={r['blowup']}/{r['nroll']} amp={r['amp_med']} "
                  f"specErr={r['specerr_mean']} slope={r['slope_mean']} [{time.time()-t0:.0f}s]", flush=True)
            json.dump(out, open(os.path.join(ROOT, "results", "capacity_stability.json"), "w"), indent=2)
    print("saved results/capacity_stability.json")


if __name__ == "__main__":
    main()
