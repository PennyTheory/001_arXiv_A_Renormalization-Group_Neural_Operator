"""Phase A — Reynolds-number robustness (leakage-free transfer protocol).

Train the one-step operator at a single Reynolds number (med) and deploy it
ZERO-SHOT (autoregressive rollout) at lower and higher Re.  Because the
The RG fixed-point motivation suggests that a scale-equivariant RG-NO may transfer
across these effective-Re settings; an FNO, whose
per-mode weights are tuned to the training-Re dissipation scale, should degrade
off-training-Re (especially at higher Re, where finer octaves become active).

Leakage controls:
  (a) normalization SCALE is computed from the med-Re TRAINING time block ONLY
      (was: pooled over lo+med+hi, i.e. used the test-domain statistics).
  (b) train / val / rollout-IC use CONTIGUOUS TIME BLOCKS with a gap; the rollout
      ICs at every Re come from the held-out tail (t >= IC_BEG), disjoint from the
      med-Re training block (was: pairs drawn at random over all times, so an IC
      could coincide with a training frame).
  (c) blow-up is tested at EVERY rollout step with a first-passage criterion
      (>=3x initial max|w| or non-finite), matching Table 1 (was: checked only at
      the final step).
"""
import os, sys, json, time
import numpy as np, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from rgno.models import NeuralOperator
from rgno.spectral import coarse_grain, energy_spectrum

DEV = "cuda"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
RES = ["lo", "med", "hi"]
DATA = {r: np.load(os.path.join(ROOT, "results", "data", f"turbRe_{r}.npy"),
                   mmap_mode="r") for r in RES}

# --- contiguous time blocks (per trajectory), matching the Table-1 philosophy ---
# turbRe_* are (3 seeds, 500 frames, 256, 256)
TR_END = 300                 # med-Re training pairs use starting indices t in [0, 300)
GAP = 10
VAL_BEG, VAL_END = TR_END + GAP, TR_END + GAP + 70    # [310, 380)
IC_BEG = 400                 # rollout ICs (all Re) from the held-out tail t >= 400
ROLL, KREF = 500, np.arange(6, 26)
BLOWUP_FACTOR = 3.0

# (a) normalization from the med-Re TRAINING block only (no test-domain leakage)
SCALE = float(torch.tensor(DATA["med"][:, :TR_END]).std())


def _block(dat, t0, t1, res=64):
    """Contiguous one-step pairs for t in [t0, t1) over all trajectories of one Re."""
    S = dat.shape[0]
    ix = np.array([(s, t) for s in range(S) for t in range(t0, t1)])
    X = torch.tensor(dat[ix[:, 0], ix[:, 1]],   dtype=torch.float32)
    Y = torch.tensor(dat[ix[:, 0], ix[:, 1] + 1], dtype=torch.float32)
    return coarse_grain(X.to(DEV), res).cpu(), coarse_grain(Y.to(DEV), res).cpu()


def train(kind, X, Y, epochs=55, bs=32):
    torch.manual_seed(0)
    net = NeuralOperator(kind=kind, width=32, depth=4, modes=20, n_theta=4).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    X, Y = X.to(DEV) / SCALE, Y.to(DEV) / SCALE
    for ep in range(epochs):
        p = torch.randperm(len(X), device=DEV)
        for i in range(0, len(X), bs):
            j = p[i:i + bs]; opt.zero_grad()
            torch.nn.functional.mse_loss(net(X[j].unsqueeze(1)), Y[j].unsqueeze(1)).backward()
            opt.step()
        sch.step()
    return net


@torch.no_grad()
def rollout_stats(net, ic, ref_E):
    """(c) first-passage blow-up tested at EVERY step (matches Table 1)."""
    w = ic.to(DEV).clone(); a0 = w.abs().max().item(); specs = []
    blow, first_passage = False, None
    for s in range(1, ROLL + 1):
        w = net((w / SCALE).unsqueeze(0).unsqueeze(0)).squeeze() * SCALE
        a = w.abs().max().item()
        if (not np.isfinite(a)) or (a >= BLOWUP_FACTOR * a0):
            blow, first_passage = True, s
            break
        if s > ROLL // 2 and s % 20 == 0:
            _, E = energy_spectrum(w.unsqueeze(0)); specs.append(E.cpu().numpy())
    if blow or not specs:
        return dict(blow=1, specerr=np.nan, first_passage=first_passage)
    Em = np.mean(specs, 0)
    specerr = float(np.linalg.norm(np.log(Em[KREF] + 1e-30) - np.log(ref_E[KREF] + 1e-30)) /
                    np.linalg.norm(np.log(ref_E[KREF] + 1e-30)))
    return dict(blow=0, specerr=specerr, first_passage=None)


def tail_ics(dat, res=64, n=5):
    """Rollout ICs from the held-out tail t >= IC_BEG (disjoint from training)."""
    S, T = dat.shape[:2]
    frames = list(range(IC_BEG, T, max((T - IC_BEG) // n, 1)))[:n]
    return [coarse_grain(torch.tensor(dat[s % S, f]).unsqueeze(0).to(DEV), res)[0]
            for s, f in zip(range(n), frames)]


def dissipation_knees():
    """Fixed-threshold knee of the time/trajectory-averaged compensated spectrum."""
    n = 256
    k = np.fft.fftfreq(n, d=1.0 / n)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    k2 = kx**2 + ky**2
    k2inv = np.divide(1.0, k2, out=np.zeros_like(k2), where=k2 > 0)
    shell = np.rint(np.sqrt(k2)).astype(int)
    out = {}
    for tag in RES:
        samples = DATA[tag][:, ::25]
        spectrum = np.zeros(n // 2)
        flat_samples = samples.reshape(-1, n, n)
        for field in flat_samples:
            wh = np.fft.fft2(field) / n**2
            modal = np.abs(wh)**2 * k2inv / 2.0
            spectrum += np.bincount(
                shell.ravel(), weights=modal.ravel(), minlength=n // 2
            )[:n // 2]
        spectrum /= len(flat_samples)
        compensated = np.arange(n // 2)**3 * spectrum
        plateau = float(np.median(compensated[8:16]))
        candidates = np.where(compensated[16:] < 0.2 * plateau)[0]
        knee = int(candidates[0] + 16) if len(candidates) else None
        out[tag] = {
            "k_d": knee,
            "inertial_decades_from_kf4": float(np.log10(knee / 4.0)),
            "compensated_plateau_k8_15": plateau,
        }
    return {
        "definition": (
            "first k>=16 where trajectory/time-averaged k^3 E(k) falls below "
            "20% of its median over k=8..15; 60 fields per setting"
        ),
        "settings": out,
    }


def main():
    path = os.path.join(ROOT, "results", "reynolds.json")
    if "--knee-only" in sys.argv:
        out = json.load(open(path))
        out["dissipation_knee"] = dissipation_knees()
        json.dump(out, open(path, "w"), indent=2)
        print("updated dissipation-knee diagnostics in results/reynolds.json")
        return
    # DNS reference spectra per Re (at 64^2), from the held-out tail (not training frames)
    refE = {}
    for r in RES:
        ref = coarse_grain(torch.tensor(DATA[r][0, IC_BEG:]).to(DEV), 64)
        _, E = energy_spectrum(ref); refE[r] = E.cpu().numpy()
    # TRAIN ONLY AT med Re, on the contiguous training block
    Xtr, Ytr = _block(DATA["med"], 0, TR_END)
    print(f"scale(med train block)={SCALE:.3f}  train pairs={len(Xtr)}  "
          f"blocks: train[0,{TR_END}) IC>={IC_BEG}", flush=True)
    out = {"meta": dict(scale=SCALE, train_block=[0, TR_END], ic_from=IC_BEG,
                        roll=ROLL, blowup_factor=BLOWUP_FACTOR,
                        note="leakage-free: med-only norm, contiguous blocks, "
                             "tail ICs, per-step first-passage blow-up")}
    for kind in ["rgno", "fno"]:
        net = train(kind, Xtr, Ytr)
        row = {}
        for r in RES:                              # deploy zero-shot at every Re
            ics = tail_ics(DATA[r], n=5)
            st = [rollout_stats(net, ic, refE[r]) for ic in ics]
            row[r] = dict(blowup=float(np.mean([x["blow"] for x in st])),
                          specerr=float(np.nanmean([x["specerr"] for x in st])),
                          n_ic=len(ics))
        out[kind] = row
        print(f"{kind.upper()} (trained @med):")
        for r in RES:
            print(f"   deploy@{r}: blowup={row[r]['blowup']:.0%} specErr={row[r]['specerr']:.3f}")
    out["dissipation_knee"] = dissipation_knees()
    json.dump(out, open(path, "w"), indent=2)
    print("saved results/reynolds.json")


if __name__ == "__main__":
    main()
