"""
Appendix A — the accuracy/stability study of energy-consistent operators.

Trains five operators on the 2D vorticity solution operator (64^2, pushforward
K=3) and evaluates one-step accuracy and long-rollout (1000-step, 5 ICs) stability
+ spectral fidelity.  Documents the accuracy-stability frontier: soft octave-tying
(plain RG-NO) attains both; the free sweeping term blows up; hard-constrained
(contractive / unitary) operators are stable but rigid.

    python experiments/run_stability_study.py   # writes results/stability_study.json
"""
import os, sys, json, time
import numpy as np, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from rgno.models import NeuralOperator
from rgno.sweep import (SweepRGNO2d, SPRGNO2d, SPRGNO2dV2, HamiltonianRGNO2d,
                        periodic_advect_2d)
from rgno.spectral import coarse_grain, energy_spectrum

DEV = "cuda"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
d = np.load(os.path.join(ROOT, "results", "data", "turb256.npy"))
SCALE = float(torch.tensor(d[:, :60]).std())
KREF = np.arange(6, 28)
K = 3


def cg(a): return coarse_grain(torch.tensor(a).cuda(), 64)


# --- leakage-free contiguous temporal blocks (match Table 1 / run_all.py) ---
# turb256.npy is (5 seeds, 700 frames). No random shuffling across time: complete
# pushforward targets remain in [0,480), validation is [490,560), test is [570,640),
# and rollout ICs come from the held-out tail.
TR_END = 480
GAP = 10
VAL_BEG, VAL_END = TR_END + GAP, TR_END + GAP + 70   # [490, 560)
TE_BEG, TE_END = VAL_END + GAP, VAL_END + GAP + 70   # [570, 640)
IC_BEG = 650                                          # rollout ICs from t >= 650 (held out)
# rollout ICs from the held-out tail (disjoint from training), 5 seeds x 1 IC each
ROLL_ICS = [(0, 650), (1, 660), (2, 670), (3, 680), (4, 690)]


def prep(k=K):
    """Contiguous train/test blocks with every k-step target inside training."""
    tr = np.array([(s, t) for s in range(5) for t in range(0, TR_END-k)])
    te = np.array([(s, t) for s in range(5) for t in range(TE_BEG, TE_END)])
    return tr, te


def train_pf(net, tr, K=K, ep=55, bs=24, lr=2e-3):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ep)
    tg = [cg(d[tr[:, 0], tr[:, 1]+k]).cpu()/SCALE for k in range(K+1)]
    for e in range(ep):
        p = torch.randperm(len(tr), device=DEV)
        for i in range(0, len(tr), bs):
            j = p[i:i+bs].cpu(); opt.zero_grad()
            h = tg[0][j].cuda().unsqueeze(1); loss = 0.0
            for k in range(1, K+1):
                h = net(h); loss = loss + torch.nn.functional.mse_loss(h, tg[k][j].cuda().unsqueeze(1))
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        sch.step()
    return net


@torch.no_grad()
def evaluate(net, te):
    T0 = cg(d[te[:, 0], te[:, 1]]).cpu(); T1 = cg(d[te[:, 0], te[:, 1]+1]).cpu()
    P = torch.cat([net((T0[i:i+64].cuda()/SCALE).unsqueeze(1)).squeeze(1)*SCALE for i in range(0, len(T0), 64)])
    Y = T1.cuda()
    return (torch.linalg.vector_norm((P-Y).flatten(1), dim=1)/torch.linalg.vector_norm(Y.flatten(1), dim=1)).mean().item()


@torch.no_grad()
def rollout(net, Er, steps=1000):
    ars, ses = [], []
    for (s, t) in ROLL_ICS:                       # #13 held-out-tail ICs (t >= 650)
        w = cg(d[s, t:t+1])[0].clone(); a0 = w.abs().max().item(); sp = []
        ok = True
        for i in range(steps):
            w = net((w/SCALE).unsqueeze(0).unsqueeze(0)).squeeze()*SCALE
            if not torch.isfinite(w).all(): ars.append(np.inf); ses.append(np.nan); ok = False; break
            if i > steps//2 and i % 25 == 0:
                _, E = energy_spectrum(w.unsqueeze(0)); sp.append(E.cpu().numpy())
        if ok:
            Em = np.mean(sp, 0); ars.append(w.abs().max().item()/a0)
            ses.append(float(np.linalg.norm(np.log(Em[KREF]+1e-30)-np.log(Er[KREF]+1e-30))/np.linalg.norm(np.log(Er[KREF]+1e-30))))
    return float(np.median(ars)), float(np.nanmean(ses)), float(np.mean([a == np.inf for a in ars]))


def run_variant(name, ctor, k, Er, epochs=55):
    """Train and evaluate one architecture/horizon under the common strict protocol."""
    tr, te = prep(k)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    t0 = time.time()
    net = train_pf(ctor(), tr, K=k, ep=epochs)
    acc = evaluate(net, te)
    ar, se, bl = rollout(net, Er)
    result = dict(
        params=net.n_params(), onestep=acc, amp_ratio=ar, blowup=bl,
        specerr=(se if np.isfinite(se) else None),
        pushforward_horizon=k, epochs=epochs, seed=0,
    )
    print(
        f"{name:18s} K={k} p={net.n_params():>8,} 1step={acc:.4f} "
        f"ampRatio={ar:.2f} blowup={bl:.0%} specErr={se:.3f} "
        f"[{time.time()-t0:.0f}s]",
        flush=True,
    )
    return result


@torch.no_grad()
def verify_advection_primitive():
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 64, device=DEV, dtype=torch.float64)
    dx = torch.full((1, 64, 64), 3.0, device=DEV, dtype=torch.float64)
    dy = torch.full((1, 64, 64), -2.0, device=DEV, dtype=torch.float64)
    shifted = periodic_advect_2d(x, dx, dy)
    expected = torch.roll(x, shifts=(-2, 3), dims=(-2, -1))
    shift_error = float((shifted - expected).abs().max())

    period = torch.full((1, 64, 64), 64.0, device=DEV, dtype=torch.float64)
    periodic_error = float((periodic_advect_2d(x, period, period) - x).abs().max())

    random_dx = 4.0 * torch.rand(1, 64, 64, device=DEV, dtype=torch.float64) - 2.0
    random_dy = 4.0 * torch.rand(1, 64, 64, device=DEV, dtype=torch.float64) - 2.0
    advected = periodic_advect_2d(x, random_dx, random_dy)
    linf_ratio = float(advected.abs().max() / x.abs().max())
    result = {
        "integer_shift_max_error": shift_error,
        "period_N_identity_max_error": periodic_error,
        "linf_ratio": linf_ratio,
        "linf_nonexpansive": linf_ratio <= 1.0 + 1e-12,
    }
    if shift_error > 1e-12 or periodic_error > 1e-12 or not result["linf_nonexpansive"]:
        raise AssertionError(result)
    print("advection primitive", result, flush=True)
    return result


def main():
    ref = cg(d[:, IC_BEG:].reshape(-1, 256, 256)); _, Er = energy_spectrum(ref); Er = Er.cpu().numpy()
    variants = {
        "plain_rgno":  lambda: NeuralOperator("rgno").cuda(),
        "sweep_rgno":  lambda: SweepRGNO2d(disp0=1.0).cuda(),
        "sp_diag":     lambda: SPRGNO2d(N=64).cuda(),
        "sp_contract": lambda: SPRGNO2dV2(N=64).cuda(),
        "hamiltonian": lambda: HamiltonianRGNO2d(N=64).cuda(),
    }
    path = os.path.join(ROOT, "results", "stability_study.json")
    if "--verify-advection-only" in sys.argv:
        out = json.load(open(path)) if os.path.exists(path) else {}
        out["advection_verification"] = verify_advection_primitive()
        json.dump(out, open(path, "w"), indent=2)
        print("updated advection verification in results/stability_study.json")
        return
    if "--sp-contract-only" in sys.argv:
        if not os.path.exists(path):
            raise FileNotFoundError("Run the full stability study before the row-only update")
        out = json.load(open(path))
        out["sp_contract"] = run_variant("sp_contract", variants["sp_contract"], K, Er)
        json.dump(out, open(path, "w"), indent=2)
        print("updated sp_contract in results/stability_study.json")
        return
    controls_only = "--controls-only" in sys.argv
    out = json.load(open(path)) if controls_only and os.path.exists(path) else {}
    if not controls_only:
        for name, ctor in variants.items():
            out[name] = run_variant(name, ctor, K, Er)
            json.dump(out, open(path, "w"), indent=2)

    # Matched evidence for the two Appendix-A claims. K=1 is ordinary one-step
    # training; K=3 is the paper's pushforward setting. The sweep controls vary only
    # the pushforward horizon and retain the strict split, seed, epochs and evaluation.
    controls = out.setdefault("matched_controls", {})
    controls["plain_rgno_K1"] = run_variant(
        "plain_rgno_K1", variants["plain_rgno"], 1, Er
    )
    if "plain_rgno" in out and out["plain_rgno"].get("pushforward_horizon", K) == K:
        controls["plain_rgno_K3"] = dict(out["plain_rgno"])
        controls["plain_rgno_K3"]["pushforward_horizon"] = K
        controls["plain_rgno_K3"].setdefault("epochs", 55)
        controls["plain_rgno_K3"].setdefault("seed", 0)
    else:
        controls["plain_rgno_K3"] = run_variant(
            "plain_rgno_K3", variants["plain_rgno"], 3, Er
        )
    for k in (2, 3, 4, 6):
        key = f"sweep_rgno_K{k}"
        if k == K and "sweep_rgno" in out and out["sweep_rgno"].get("pushforward_horizon", K) == K:
            controls[key] = dict(out["sweep_rgno"])
            controls[key]["pushforward_horizon"] = K
            controls[key].setdefault("epochs", 55)
            controls[key].setdefault("seed", 0)
        else:
            controls[key] = run_variant(key, variants["sweep_rgno"], k, Er)
        json.dump(out, open(path, "w"), indent=2)
    out["protocol"] = {
        "split": {"train_end": TR_END, "validation": [VAL_BEG, VAL_END],
                  "test": [TE_BEG, TE_END], "rollout_ic_from": IC_BEG},
        "rollout_steps": 1000,
        "rollout_ics": [list(x) for x in ROLL_ICS],
        "training_seed": 0,
        "epochs": 55,
        "comparison": "all K controls differ only in pushforward horizon",
    }
    out["advection_verification"] = verify_advection_primitive()
    json.dump(out, open(path, "w"), indent=2)
    print("saved results/stability_study.json")


if __name__ == "__main__":
    main()
