"""
Definitive RG-NO experiment suite.

Models
  rgno         octave-tied spectral operator (scale-equivariant; the RG fixed point)
  rgno_untied  same architecture, per-octave weights (ablation: NOT equivariant)
  fno          mode-capped Fourier neural operator (baseline)
  fno_diss     FNO + fixed high-k spectral dissipation at rollout (stabilized control)
  unet         physical-space encoder-decoder baseline

Protocol guarantees:
  * rel_l2 uses dim=1 -> genuine sample-wise relative L2 (not a global L1).
  * train/val/test split by CONTIGUOUS TIME BLOCKS per trajectory with gaps
    ("holding out later snapshots"); rollout ICs come from the held-out tail,
    so there is no temporal leakage.
  * NSEED = 5, as in the paper.
  * no test-set model selection: the rollout is reported over EVERY seed x EVERY IC
    (5 x 12 = 60 rollouts); the validation set only picks the representative
    seed used for the figure traces.
  * blow-up tested at EVERY step (non-finite OR max|w| >= 3x initial) with
    first-passage time; the rollout slope is fitted on the SECOND-HALF-AVERAGED
    spectrum (not the last instantaneous slope).
  * rollout metrics are reported as mean/std with raw blow-up counts (k/60).
  * cross-resolution rollout is reported over 5 ICs at the full 800-step horizon.

Outputs
  results/all_results.json   (metrics, incl. per-seed-per-IC aggregates)
  results/figdata.npz        (representative traces for figures)
"""
import os, sys, json, time
import numpy as np
import torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from rgno.models import NeuralOperator, UNet
from rgno.spectral import coarse_grain, energy_spectrum

DEV = "cuda"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
d = np.load(os.path.join(ROOT, "results", "data", "turb256.npy"))     # (S=5, T=700, 256, 256)
S, T = d.shape[:2]
SCALE = float(torch.tensor(d[:, :60]).std())
NSEED = 5                                                             # #3


def rg_tile_norms(net):
    """Return exact complex-matrix spectral norms for every learned RG tile."""
    layers = []
    for layer_index, layer in enumerate(net.spec):
        if not hasattr(layer, "W"):
            continue
        W = torch.view_as_complex(layer.W.detach().contiguous())
        norms = torch.linalg.matrix_norm(W, ord=2).cpu().numpy()
        layers.append(dict(
            layer=layer_index,
            n_tiles=int(norms.size),
            min=float(norms.min()),
            median=float(np.median(norms)),
            max=float(norms.max()),
            n_gt_1=int(np.sum(norms > 1.0 + 1e-7)),
            values=[float(x) for x in norms],
        ))
    all_norms = np.concatenate([np.asarray(x["values"]) for x in layers])
    return dict(
        all_tiles_contractive=bool(np.all(all_norms <= 1.0 + 1e-7)),
        max=float(all_norms.max()),
        n_tiles=int(all_norms.size),
        n_gt_1=int(np.sum(all_norms > 1.0 + 1e-7)),
        layers=layers,
    )

# --- #2 contiguous temporal blocks per trajectory (hold out later snapshots) ---
# pairs use time index t -> (t, t+1). Blocks are separated by GAP frames so that
# no train pair is temporally adjacent to a val/test pair (removes leakage).
GAP = 10
TR_END   = 480                       # train  t in [0, 480)
VAL_BEG  = TR_END + GAP              # val    t in [490, 560)
VAL_END  = 560
TE_BEG   = VAL_END + GAP             # test   t in [570, 640)
TE_END   = 640
IC_BEG   = 650                       # rollout ICs drawn from t >= 650 (held out)

ROLL_STEPS = 800
BLOWUP_FACTOR = 3.0
# 12 rollout ICs, all from the held-out tail t>=650 (no overlap with train) ------ #2/#4
IC_LIST = [(0, 650), (1, 660), (2, 670), (3, 680), (4, 690), (0, 680),
           (1, 690), (2, 650), (3, 660), (4, 670), (0, 695), (2, 685)]
# cross-resolution ICs (also held-out tail)                                        #20
IC_LIST_128 = [(3, 655), (0, 665), (1, 675), (2, 688), (4, 692)]


def make(kind, seed):
    torch.manual_seed(seed)
    # n_theta=4: on the rFFT half-plane theta in [0,pi], the corrected theta/pi mapping
    # puts every angular bin in use.  Four bins reproduce the pi/4 angular resolution of
    # the validated operator with NO dormant parameters (the earlier 0.5*x+0.5 map left
    # 4 of 8 bins gradient-free; see spectral.octave_tiles).
    return (UNet(width=32) if kind == "unet"
            else NeuralOperator(kind=kind, width=32, depth=4, modes=20, n_theta=4)).to(DEV)


def _block(res, t0, t1):
    """Build (X,Y) one-step pairs for time indices t in [t0, t1) over all trajectories."""
    ix = np.array([(s, t) for s in range(S) for t in range(t0, t1)])
    X = torch.tensor(d[ix[:, 0], ix[:, 1]],   dtype=torch.float32)
    Y = torch.tensor(d[ix[:, 0], ix[:, 1]+1], dtype=torch.float32)
    if res != 256:
        X = coarse_grain(X.to(DEV), res).cpu(); Y = coarse_grain(Y.to(DEV), res).cpu()
    return X, Y


def splits(res=64):
    """#2 temporal train / val / test with gaps; returns three (X,Y) tuples."""
    return (_block(res, 0, TR_END),
            _block(res, VAL_BEG, VAL_END),
            _block(res, TE_BEG, TE_END))


def rel_l2(p, t):
    """#1 sample-wise relative L2 (dim=1), then averaged over the batch."""
    return (torch.linalg.vector_norm((p - t).flatten(1), dim=1) /
            torch.linalg.vector_norm(t.flatten(1), dim=1)).mean().item()


def train(net, X, Y, epochs=60, bs=32, lr=1e-3):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    X, Y = X.to(DEV)/SCALE, Y.to(DEV)/SCALE
    for ep in range(epochs):
        perm = torch.randperm(len(X), device=DEV)
        for i in range(0, len(X), bs):
            j = perm[i:i+bs]
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(net(X[j].unsqueeze(1)), Y[j].unsqueeze(1))
            loss.backward(); opt.step()
        sch.step()
    return net


@torch.no_grad()
def evaluate(net, X, Y, diss=False):
    P = torch.cat([net((X[i:i+64].to(DEV)/SCALE).unsqueeze(1)).squeeze(1)*SCALE
                   for i in range(0, len(X), 64)])
    if diss:
        P = torch.fft.ifft2(torch.fft.fft2(P) * diss_filter(P.shape[-1])).real
    return rel_l2(P, Y.to(DEV))


def diss_filter(N, kcut=0.75):
    """Fixed exponential high-k damping (the standard hand-tuned stabilizer)."""
    k1 = torch.fft.fftfreq(N, d=1.0/N).to(DEV)
    KX, KY = torch.meshgrid(k1, k1, indexing="ij")
    kk = torch.sqrt(KX**2+KY**2)/(N/2)
    return torch.exp(-torch.clamp(kk-kcut, min=0)**2 / (2*0.1**2))


@torch.no_grad()
def rollout(net, ic, steps=ROLL_STEPS, diss=False):
    """#5 blow-up checked EVERY step (first-passage); spectra every 20 steps;
    reported slope/spec-error from the SECOND-HALF-AVERAGED spectrum."""
    N = ic.shape[-1]
    filt = diss_filter(N) if diss else None
    w = ic.to(DEV).clone()
    a0 = w.abs().max().item()
    amax, spec = [a0], []
    kref = np.arange(6, min(28, N//2-2))
    blow, first_passage = False, None
    for s in range(1, steps+1):
        w = net((w/SCALE).unsqueeze(0).unsqueeze(0)).squeeze()*SCALE
        if diss:
            w = torch.fft.ifft2(torch.fft.fft2(w)*filt).real
        a = w.abs().max().item()
        amax.append(a)
        # blow-up test at EVERY step
        if (not np.isfinite(a)) or (a >= BLOWUP_FACTOR*a0):
            blow, first_passage = True, s
            break
        if s % 20 == 0:
            _, E = energy_spectrum(w.unsqueeze(0)); spec.append(E.cpu().numpy())
    slope, spec_err = None, None
    if (not blow) and spec:
        st = np.mean(spec[len(spec)//2:], 0)                            # 2nd-half average
        slope = float(np.polyfit(np.log(kref), np.log(st[kref]+1e-30), 1)[0])
    amp_ratio = (amax[-1]/a0) if np.isfinite(amax[-1]) else np.inf
    return dict(amax=amax, spec=spec, blow=blow, first_passage=first_passage,
                slope=slope, amp_ratio=amp_ratio, kref=kref)


def _spec_err(spec_second_half_avg, Eref, kref):
    st = spec_second_half_avg
    return float(np.linalg.norm(np.log(st[kref]+1e-30)-np.log(Eref[kref]+1e-30)) /
                 np.linalg.norm(np.log(Eref[kref]+1e-30)))


def _mean_std(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return (float(np.mean(xs)) if xs else None,
            float(np.std(xs))  if xs else None, len(xs))


def main(quick=False):
    ep = 8 if quick else 60
    nseed = 2 if quick else NSEED
    ic_list = IC_LIST[:3] if quick else IC_LIST
    roll_steps = 80 if quick else ROLL_STEPS

    (Xtr, Ytr), (Xval, Yval), (Xte, Yte) = splits(64)
    print(f"scale={SCALE:.2f}  split(pairs): train={len(Xtr)} val={len(Xval)} test={len(Xte)}  "
          f"seeds={nseed} ICs={len(ic_list)} steps={roll_steps}")
    # DNS reference spectrum at 64^2 (target statistics), from held-out tail frames
    ref = coarse_grain(torch.tensor(d[:, IC_BEG::10].reshape(-1, 256, 256)).to(DEV), 64)
    _, Eref = energy_spectrum(ref); Eref = Eref.cpu().numpy()
    kref = np.arange(6, 28)
    ref_slope = float(np.polyfit(np.log(kref), np.log(Eref[kref]+1e-30), 1)[0])
    print(f"DNS ref slope(64^2, held-out tail)={ref_slope:+.2f}")

    kinds = ["rgno", "rgno_untied", "fno", "fno_diss", "unet"]
    diagnostics_only = "--tile-diagnostics-only" in sys.argv
    fno_diss_only = "--fno-diss-only" in sys.argv
    if diagnostics_only:
        kinds = ["rgno"]
    if fno_diss_only:
        kinds = ["fno_diss"]
        results = json.load(open(os.path.join(ROOT, "results", "all_results.json")))
        old_fig = np.load(os.path.join(ROOT, "results", "figdata.npz"))
        figdata = {key: old_fig[key] for key in old_fig.files}
    else:
        results = {}
        figdata = {}
    results["meta"] = dict(ref_slope=ref_slope, roll_steps=roll_steps, n_ic=len(ic_list),
                           n_seed=nseed, blowup_factor=BLOWUP_FACTOR,
                           split=dict(train=[0, TR_END], val=[VAL_BEG, VAL_END],
                                      test=[TE_BEG, TE_END], ic_from=IC_BEG, gap=GAP),
                           n_rollouts=nseed*len(ic_list))
    figdata["ref_spec"] = Eref
    for kind in kinds:
        t0 = time.time()
        base_kind = "fno" if kind == "fno_diss" else kind
        # ---- train nseed seeds; one-step on TEST (mean/std); pick rep seed on VAL ----
        nets, onestep_test, val_err = [], [], []
        for sd in range(nseed):
            net = train(make(base_kind, sd), Xtr, Ytr, epochs=ep)
            nets.append(net)
            filtered = kind == "fno_diss"
            onestep_test.append(evaluate(net, Xte, Yte, diss=filtered))
            val_err.append(evaluate(net, Xval, Yval, diss=filtered))
        tile_norms = [rg_tile_norms(net) for net in nets] if kind == "rgno" else None
        if diagnostics_only:
            summary = {
                "per_seed": tile_norms,
                "all_seeds_all_tiles_contractive": bool(all(x["all_tiles_contractive"] for x in tile_norms)),
                "max_over_seeds": float(max(x["max"] for x in tile_norms)),
                "n_gt_1_over_seeds": int(sum(x["n_gt_1"] for x in tile_norms)),
                "protocol": "same five seeds, split and 60-epoch training as Table 1",
            }
            old_path = os.path.join(ROOT, "results", "all_results.json")
            old = json.load(open(old_path))
            old["rgno"]["tile_spectral_norms"] = summary
            json.dump(old, open(old_path, "w"), indent=2)
            print("updated tile norms only in results/all_results.json")
            return
        rep = int(np.argmin(val_err))                          # representative seed for figures
        os_mean, os_std, _ = _mean_std(onestep_test)

        # ---- rollout over EVERY seed x EVERY IC (no selection) ----  #4/#12
        blow_flags, amp_ratios, slopes, spec_errs, first_pass = [], [], [], [], []
        amax_list = []
        surv_specs = []                                        # survivor-averaged spectra (Fig 3, matches Table 1)
        rep_traces = None
        for sd in range(nseed):
            for (s_ic, fr) in ic_list:
                ic = coarse_grain(torch.tensor(d[s_ic, fr]).unsqueeze(0).to(DEV), 64)[0]
                r = rollout(nets[sd], ic, steps=roll_steps, diss=(kind == "fno_diss"))
                blow_flags.append(1 if r["blow"] else 0)
                amp_ratios.append(r["amp_ratio"])
                amax_list.append(np.array(r["amax"], dtype=float))
                if not r["blow"]:
                    slopes.append(r["slope"])
                    st = np.mean(r["spec"][len(r["spec"])//2:], 0) if r["spec"] else None
                    if st is not None:
                        spec_errs.append(_spec_err(st, Eref, kref))
                        surv_specs.append(st)                  # same second-half-averaged spectrum used for the error
                if r["first_passage"] is not None:
                    first_pass.append(r["first_passage"])
                if sd == rep and (s_ic, fr) == ic_list[0]:
                    rep_traces = r
        n_roll = len(blow_flags)
        n_blow = int(np.sum(blow_flags))
        finite_amp = [x for x in amp_ratios if np.isfinite(x)]
        sl_mean, sl_std, sl_n = _mean_std(slopes)
        se_mean, se_std, se_n = _mean_std(spec_errs)
        results[kind] = dict(
            params=int(nets[rep].n_params()),
            onestep_relL2_mean=os_mean, onestep_relL2_std=os_std,
            one_step_filter_applied=(kind == "fno_diss"),
            rep_seed=rep,
            n_rollouts=n_roll, blowup_count=n_blow,
            blowup_rate=float(n_blow)/n_roll,
            first_passage_median=(float(np.median(first_pass)) if first_pass else None),
            amp_ratio_median=float(np.median(finite_amp)) if finite_amp else float('inf'),
            amp_ratio_mean=float(np.mean(finite_amp)) if finite_amp else float('inf'),
            slope_mean=sl_mean, slope_std=sl_std, slope_n=sl_n,
            spec_logerr_mean=se_mean, spec_logerr_std=se_std, spec_logerr_n=se_n,
        )
        if tile_norms is not None:
            results[kind]["tile_spectral_norms"] = {
                "per_seed": tile_norms,
                "all_seeds_all_tiles_contractive": bool(all(x["all_tiles_contractive"] for x in tile_norms)),
                "max_over_seeds": float(max(x["max"] for x in tile_norms)),
                "n_gt_1_over_seeds": int(sum(x["n_gt_1"] for x in tile_norms)),
            }
        # all-rollout amplitude envelope for Fig 2 bands: subsample every 5 steps,
        # pad (blown trajectories break early) to a common length -> (n_roll, L5).
        L5 = len(range(0, roll_steps+1, 5))
        amax_all = np.full((len(amax_list), L5), np.nan)
        for i, a in enumerate(amax_list):
            sub = a[::5]
            amax_all[i, :len(sub)] = sub[:L5]
        figdata[f"{kind}_amax_all"] = amax_all
        # survivor-averaged rollout spectrum (mean over the SAME surviving rollouts that
        # Table 1's spectral log-error uses) + std + count, for Fig 3 (fixes the earlier
        # single-representative-trace spectrum that could be a short pre-blow-up trace).
        if surv_specs:
            SS = np.array(surv_specs)
            figdata[f"{kind}_specmean"] = SS.mean(0)
            figdata[f"{kind}_specstd"] = SS.std(0)
            figdata[f"{kind}_specn"] = np.array([len(surv_specs)])
        else:
            figdata[f"{kind}_specmean"] = np.zeros(32)
            figdata[f"{kind}_specstd"] = np.zeros(32)
            figdata[f"{kind}_specn"] = np.array([0])
        # figure traces from representative (val-selected) seed, first IC
        if rep_traces is not None:
            figdata[f"{kind}_amax"] = np.array(rep_traces["amax"])
            figdata[f"{kind}_spec_final"] = (rep_traces["spec"][-1]
                                             if rep_traces["spec"] else np.zeros(32))
            figdata[f"{kind}_specstack"] = (np.array(rep_traces["spec"])
                                            if rep_traces["spec"] else np.zeros((1, 32)))
            figdata[f"{kind}_blow"] = np.array([1 if rep_traces["blow"] else 0])
        r = results[kind]
        print(f"{kind:12s} p={r['params']:>9,} 1step={r['onestep_relL2_mean']:.4f}"
              f"±{r['onestep_relL2_std']:.4f} | blowup={n_blow}/{n_roll} "
              f"ampRatio(med)={r['amp_ratio_median']:.2f} "
              f"specErr={se_mean} slope={sl_mean}  [{time.time()-t0:.0f}s]")

    if not fno_diss_only:
        # Cross-resolution: train at 64 and roll out at 128 on five held-out-tail ICs.
        net = train(make("rgno", 0), Xtr, Ytr, epochs=ep)
        cr_amp, cr_slope, cr_blow = [], [], 0
        for (s_ic, fr) in (IC_LIST_128[:2] if quick else IC_LIST_128):
            ic128 = coarse_grain(torch.tensor(d[s_ic, fr]).unsqueeze(0).to(DEV), 128)[0]
            r = rollout(net, ic128, steps=roll_steps)
            cr_blow += 1 if r["blow"] else 0
            cr_amp.append(r["amp_ratio"])
            if not r["blow"]:
                cr_slope.append(r["slope"])
        cra_m, cra_s, _ = _mean_std(cr_amp)
        crs_m, crs_s, _ = _mean_std(cr_slope)
        results["rgno_crossres128"] = dict(
            n_ic=len(IC_LIST_128), steps=roll_steps, blowup_count=cr_blow,
            amp_ratio_mean=cra_m, amp_ratio_std=cra_s,
            slope_mean=crs_m, slope_std=crs_s)
        figdata["rgno128_amax"] = np.array(rollout(net,
            coarse_grain(torch.tensor(d[3, 655]).unsqueeze(0).to(DEV), 128)[0],
            steps=roll_steps)["amax"])
        print("cross-res 128:", results["rgno_crossres128"])

    for record in results.values():
        if isinstance(record, dict):
            record.pop("blowup_upper95", None)

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump(results, open(os.path.join(ROOT, "results", "all_results.json"), "w"), indent=2)
    np.savez(os.path.join(ROOT, "results", "figdata.npz"), **figdata)
    print("saved results/all_results.json + figdata.npz")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
