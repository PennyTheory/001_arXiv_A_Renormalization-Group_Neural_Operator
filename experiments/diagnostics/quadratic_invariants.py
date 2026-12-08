"""Compute 2-D quadratic-invariant diagnostics for the port-Hamiltonian model.

The manuscript's amplitude ratio is the final-to-initial ratio of max|omega|. It is a
useful blow-up indicator, but it is not the quadratic invariant bounded by Theorem 4.
This diagnostic therefore reports the 2-D enstrophy ratio and kinetic-energy ratio,
while retaining max|omega| only as a blow-up indicator.

This script RE-RUNS the 2-D rollouts (it does not read a cached amplitude ratio) and, at
every rollout step, records three quantities on the full field:

    max|omega|                         (blow-up indicator, the old "amplitude ratio")
    enstrophy   Z = 1/2 * mean(omega^2) (the quadratic invariant of Theorem 4)
    kinetic energy  E = sum_k E(k)      (from the radially-binned energy spectrum)

and reports, over all 5 seeds x 12 held-out-tail ICs = 60 rollouts, the final/initial
ratios (median and mean +- s.d. over the surviving rollouts) for:

    * the port-Hamiltonian RG-NO (n_phi=4) — the operator whose "amplitude ratio 0.75"
      is quoted in Table 3/4 and Fig. 8;
    * the base RG-NO (the Table 1 operator).

Protocol is identical to run_all.py / run_ph_capacity.py (same temporal split, same 12
ICs, same 800-step horizon, same 3x-amplitude blow-up criterion). The port-Hamiltonian
training recipe (pushforward K=3 + spectral-matching loss, 90 epochs, lr 5e-3) mirrors
experiments/run_ph_capacity.py; the base RG-NO recipe mirrors experiments/run_all.py.

Output: results/diagnostics/quadratic_invariants.json
Run:    python experiments/diagnostics/quadratic_invariants.py [--quick]
"""
import os, sys, json, time
import numpy as np, torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
sys.path.insert(0, ROOT)
from rgno.sweep import PortHamiltonianRGNO2d
from rgno.models import NeuralOperator
from rgno.spectral import coarse_grain, energy_spectrum

DEV = "cuda"
d = np.load(os.path.join(ROOT, "results", "data", "turb256.npy"))     # (5,700,256,256)
S, T = d.shape[:2]
SCALE = float(torch.tensor(d[:, :60]).std())

GAP = 10; TR_END = 480; TE_BEG = 570; TE_END = 640; IC_BEG = 650
ROLL = 800; BLOWUP = 3.0; NSEED = 5; K = 3
ICS = [(0, 650), (1, 660), (2, 670), (3, 680), (4, 690), (0, 680),
       (1, 690), (2, 650), (3, 660), (4, 670), (0, 695), (2, 685)]
kref = np.arange(6, 28)


def cg(a):
    return coarse_grain(torch.tensor(a).to(DEV), 64)


def enstrophy(w):
    """Z = 1/2 <omega^2> — the quadratic invariant of Theorem 4."""
    return 0.5 * float((w**2).mean().item())


def kinetic_energy(w):
    """E = sum_k E(k) from the radially-binned energy spectrum E(k)=|w_hat|^2/(2k^2)."""
    _, E = energy_spectrum(w.unsqueeze(0))
    return float(E.sum().item())


# ----------------------------- training recipes -----------------------------
def bin_matrix(N):
    k1 = torch.fft.fftfreq(N, d=1.0/N).to(DEV)
    KX, KY = torch.meshgrid(k1, k1, indexing="ij"); kmag = torch.sqrt(KX**2+KY**2)
    kint = kmag.round().long().flatten(); nb = N//2
    M = torch.zeros(nb, kint.numel(), device=DEV)
    for k in range(1, nb):
        M[k] = (kint == k).float()
    k2i = torch.where(kmag.flatten() == 0, torch.zeros_like(kmag.flatten()),
                      1.0/kmag.flatten()**2)
    return M, k2i


def spec_loss(pred, targ, M, k2i):
    Pp = (torch.fft.fft2(pred).abs()**2).flatten(1)
    Pt = (torch.fft.fft2(targ).abs()**2).flatten(1)
    Ep = torch.log((Pp*k2i) @ M.T + 1e-8); Et = torch.log((Pt*k2i) @ M.T + 1e-8)
    return torch.nn.functional.mse_loss(Ep[:, 2:], Et[:, 2:])


def train_ph(seed, epochs):
    torch.manual_seed(seed)
    M, k2i = bin_matrix(64)
    net = PortHamiltonianRGNO2d(N=64, nsub=6, visc_fix=1e-4, n_phi=4).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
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
            if not torch.isfinite(loss):
                continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        sch.step()
    return net


def load_ph(seed, epochs=None):
    net = PortHamiltonianRGNO2d(N=64, nsub=6, visc_fix=1e-4, n_phi=4).to(DEV)
    path = os.path.join(ROOT, "results", "checkpoints", f"ph_capacity_nphi4_seed{seed}.pt")
    net.load_state_dict(torch.load(path, map_location=DEV, weights_only=True))
    return net


def train_base(seed, epochs):
    torch.manual_seed(seed)
    net = NeuralOperator(kind="rgno", width=32, depth=4, modes=20, n_theta=4).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    ix = np.array([(s, t) for s in range(S) for t in range(0, TR_END)])
    X = cg(d[ix[:, 0], ix[:, 1]]).cpu()/SCALE
    Y = cg(d[ix[:, 0], ix[:, 1]+1]).cpu()/SCALE
    n = len(X)
    for ep in range(epochs):
        p = torch.randperm(n)
        for i in range(0, n, 32):
            j = p[i:i+32]; opt.zero_grad()
            loss = torch.nn.functional.mse_loss(net(X[j].to(DEV).unsqueeze(1)),
                                                Y[j].to(DEV).unsqueeze(1))
            loss.backward(); opt.step()
        sch.step()
    return net


@torch.no_grad()
def rollout_invariants(net, ic):
    """Roll out 800 steps; track max|omega|, enstrophy, KE; return final/initial ratios."""
    w = ic.clone()
    a0 = w.abs().max().item(); z0 = enstrophy(w); e0 = kinetic_energy(w)
    amax = a0; blow = False
    last = w
    for it in range(ROLL):
        w = net((w/SCALE).unsqueeze(0).unsqueeze(0)).squeeze()*SCALE
        a = w.abs().max().item(); amax = max(amax, a)
        if (not np.isfinite(a)) or a >= BLOWUP*a0:
            blow = True; break
        last = w
    if blow:
        return dict(blow=True, amp=np.inf, enstrophy_ratio=np.nan, ke_ratio=np.nan)
    return dict(blow=False,
                amp=last.abs().max().item()/a0,
                enstrophy_ratio=enstrophy(last)/z0,
                ke_ratio=kinetic_energy(last)/e0)


def summarize(rows, key):
    vals = [r[key] for r in rows if (not r["blow"]) and np.isfinite(r[key])]
    if not vals:
        return dict(median=None, mean=None, std=None, n=0)
    return dict(median=float(np.median(vals)), mean=float(np.mean(vals)),
                std=float(np.std(vals)), n=len(vals))


def run_operator(name, trainer, epochs, nseed, ics):
    rows = []
    for sd in range(nseed):
        t0 = time.time()
        net = trainer(sd, epochs)
        for (s_ic, fr) in ics:
            ic = cg(d[s_ic, fr:fr+1])[0]
            rows.append(rollout_invariants(net, ic))
        print(f"  {name} seed {sd}: {time.time()-t0:.0f}s "
              f"(blow so far {sum(r['blow'] for r in rows)}/{len(rows)})", flush=True)
    return dict(
        n_rollouts=len(rows),
        blowup_count=int(sum(r["blow"] for r in rows)),
        amp_ratio=summarize(rows, "amp"),
        enstrophy_ratio=summarize(rows, "enstrophy_ratio"),
        ke_ratio=summarize(rows, "ke_ratio"),
    )


def main(quick=False):
    epochs_ph = 8 if quick else 90
    epochs_base = 6 if quick else 60
    nseed = 2 if quick else NSEED
    ics = ICS[:3] if quick else ICS
    print(f"scale={SCALE:.3f} seeds={nseed} ics={len(ics)} "
          f"(ph epochs {epochs_ph}, base epochs {epochs_base})", flush=True)

    dst = os.path.join(ROOT, "results", "diagnostics", "quadratic_invariants.json")
    ph_only = "--ph-only" in sys.argv
    if ph_only and os.path.exists(dst):
        out = json.load(open(dst))
    else:
        out = {}
    out.update({"note": "genuine quadratic invariants (enstrophy Z=1/2<w^2>, KE=sum_k E(k)) "
                   "vs the max|omega| amplitude ratio, over 5 seeds x 12 ICs = 60 "
                   "rollouts, 800 steps, 3x blow-up criterion (comment 2.6).",
           "definitions": {"enstrophy": "0.5 * mean(omega^2)",
                           "kinetic_energy": "sum_k E(k), E(k)=|w_hat|^2/(2 k^2)",
                           "amp": "final/initial max|omega| (blow-up indicator only)"}})

    print("port-Hamiltonian RG-NO (n_phi=4):", flush=True)
    out["port_hamiltonian"] = run_operator("PH", load_ph, epochs_ph, nseed, ics)
    if not ph_only:
        print("base RG-NO:", flush=True)
        out["base_rgno"] = run_operator("base", train_base, epochs_base, nseed, ics)

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(out, open(dst, "w"), indent=2)
    print("\nsaved", os.path.relpath(dst, ROOT))
    for op in ("port_hamiltonian", "base_rgno"):
        r = out[op]
        print(f"{op}: blow {r['blowup_count']}/{r['n_rollouts']}  "
              f"amp(med)={r['amp_ratio']['median']}  "
              f"enstrophy(med)={r['enstrophy_ratio']['median']}  "
              f"KE(med)={r['ke_ratio']['median']}")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
