"""Generate all manuscript figures from results/{all_results.json,figdata.npz}.
Academic style, colour-blind-safe, 600 dpi PNG + vector PDF, no overlapping text."""
import os, sys, json
import numpy as np
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, ROOT)
from plotstyle import setup, save, C, LABEL
# Figures fig1..fig10 and the graphical abstract are written to figures/output/.
# Filenames match the displayed figure numbers Fig. 1..Fig. 10 exactly.
FIG = os.path.join(ROOT, "figures", "output")
GA_DIR = os.path.join(ROOT, "figures", "output")
os.makedirs(FIG, exist_ok=True)
os.makedirs(GA_DIR, exist_ok=True)
setup()
def _logx(ax, ticks):
    from matplotlib.ticker import FixedLocator, FixedFormatter
    ax.minorticks_off(); ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))

R = json.load(open(os.path.join(ROOT, "results", "all_results.json")))
F = np.load(os.path.join(ROOT, "results", "figdata.npz"))
DNS = np.load(os.path.join(ROOT, "results", "data", "turb256.npy"))
ref_slope = R["meta"]["ref_slope"]
STEP = 5   # amax sampled every 5 rollout steps


# --------------------------------------------------------------------------- #
# Fig 1 — the turbulence substrate: vorticity snapshot + inertial-range spectrum
def fig_substrate():
    from rgno.spectral import energy_spectrum
    import torch
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
    w = DNS[0, 300]
    im = ax[0].imshow(w, cmap="RdBu_r", vmin=-3*w.std(), vmax=3*w.std())
    ax[0].set_title("(a) DNS vorticity field $\\omega$ (256$^2$)")
    ax[0].set_xticks([]); ax[0].set_yticks([])
    cb = fig.colorbar(im, ax=ax[0], fraction=0.046, pad=0.04); cb.ax.tick_params(labelsize=7)
    x = torch.tensor(DNS[0, :80]).cuda()
    k, E = energy_spectrum(x); k = k.cpu().numpy(); E = E.cpu().numpy()
    kk = np.arange(3, 90)
    ax[1].loglog(kk, E[kk], color=C["dns"], lw=2, label="DNS spectrum")
    kfit = np.arange(8, 48)
    ax[1].loglog(kfit, E[8]* (kfit/8.0)**(-3.0), "--", color=C["fno"], lw=1.5, label="$k^{-3}$ enstrophy cascade")
    ax[1].axvspan(8, 48, color="0.9", zorder=0)
    ax[1].set_xlabel("wavenumber $k$"); ax[1].set_ylabel("energy spectrum $E(k)$")
    ax[1].set_title("(b) inertial range ($k^{-3}$)"); _logx(ax[1],[3,10,30,80])
    ax[1].legend(loc="lower left")
    save(fig, os.path.join(FIG, "fig2_substrate"))


# --------------------------------------------------------------------------- #
# Fig 2 (HEADLINE) — long-rollout stability: max|omega| vs step, error bands
def fig_stability():
    fig, ax = plt.subplots(figsize=(4.4, 3.3))
    order = ["rgno", "fno_diss", "fno", "rgno_untied", "unet"]
    ntot = None
    for k in order:
        A = F[f"{k}_amax_all"]                       # (n_ic, L); NaN after blow-up
        ntot = A.shape[0]
        t = np.arange(A.shape[1]) * STEP
        med = np.nanmedian(A, 0)
        lo = np.nanpercentile(A, 25, axis=0); hi = np.nanpercentile(A, 75, axis=0)
        # only draw the median/envelope where at least a quarter of the rollouts survive,
        # so the curve is not an artefact of one or two lucky survivors (survivor bias).
        alive = np.sum(np.isfinite(A), 0)
        vis = alive >= max(2, np.ceil(0.25*ntot))
        med_v = np.where(vis, med, np.nan)
        ax.plot(t, med_v, color=C[k], label=LABEL[k], lw=2)
        ax.fill_between(t, np.where(vis, lo, np.nan), np.where(vis, hi, np.nan),
                        color=C[k], alpha=0.15, lw=0)
    # DNS physical amplitude as a DISTRIBUTION over held-out frames (5-95% band + median),
    # not a single snapshot.
    dns_amax = np.array([np.abs(DNS[s, t]).max() for s in range(DNS.shape[0])
                         for t in range(300, DNS.shape[1], 40)])
    d_lo, d_med, d_hi = np.percentile(dns_amax, [5, 50, 95])
    ax.axhspan(d_lo, d_hi, color="0.45", alpha=0.12, lw=0)
    ax.axhline(d_med, color="0.45", ls=":", lw=1)
    ax.text(70, d_hi*1.04, "DNS 5–95% band", ha="left", va="bottom",
            fontsize=6.4, color="0.5",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    ax.set_yscale("log")
    ax.set_xlabel("autoregressive rollout step")
    ax.set_ylabel("max$|\\omega|$  (blow-up indicator)")
    ax.set_title("Long-rollout stability")
    ax.legend(loc="upper left", fontsize=7.2)
    # inset: number of surviving (non-blown) rollouts vs step — the at-risk denominator
    axin = ax.inset_axes([0.60, 0.65, 0.37, 0.30])
    for k in order:
        A = F[f"{k}_amax_all"]; t = np.arange(A.shape[1]) * STEP
        axin.plot(t, np.sum(np.isfinite(A), 0), color=C[k], lw=1.2)
    axin.set_title("# surviving / %d" % (ntot or 0), fontsize=6)
    axin.tick_params(labelsize=5); axin.set_xlabel("step", fontsize=5.5)
    axin.set_ylim(0, (ntot or 12)*1.05)
    save(fig, os.path.join(FIG, "fig3_stability"))


# --------------------------------------------------------------------------- #
# Fig 3 — spectral fidelity of rolled-out fields vs DNS reference
def fig_spectrum():
    fig, ax = plt.subplots(figsize=(4.4, 3.3))
    Eref = F["ref_spec"]; kk = np.arange(3, 30)
    ax.loglog(kk, Eref[kk], color=C["dns"], lw=2.5, label="DNS reference", zorder=5)
    for k in ["rgno", "fno", "fno_diss"]:
        # survivor-averaged spectrum over the SAME rollouts Table 1 uses (with n and band)
        E = F[f"{k}_specmean"]; sd = F[f"{k}_specstd"]; n = int(F[f"{k}_specn"][0])
        if n == 0:
            continue
        m = min(len(E), 30)
        ax.loglog(np.arange(3, m), E[3:m], color=C[k], label=f"{LABEL[k]} (n={n})", lw=1.8)
        if n > 1:
            ax.fill_between(np.arange(3, m), np.clip(E[3:m]-sd[3:m], 1e-12, None),
                            E[3:m]+sd[3:m], color=C[k], alpha=0.15, lw=0)
    ax.set_xlabel("wavenumber $k$"); ax.set_ylabel("rollout energy spectrum $E(k)$")
    ax.set_title("Survivor-averaged rollout spectrum"); _logx(ax,[3,10,20])
    ax.legend(loc="lower left", fontsize=7)
    save(fig, os.path.join(FIG, "fig4_spectrum"))


# --------------------------------------------------------------------------- #
# Fig 4 — summary: accuracy-vs-params Pareto + stability/spectrum bars
def fig_summary():
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))
    models = ["rgno", "rgno_untied", "fno", "fno_diss", "unet"]
    # (a) one-step accuracy vs parameters (log x)
    offs = {"rgno": (6, 5), "rgno_untied": (6, -11), "fno": (-4, -12),
            "fno_diss": (8, 3), "unet": (6, 4)}
    for k in models:
        x = R[k]["params"]; y = R[k]["onestep_relL2_mean"]
        ax[0].scatter(x, y, color=C[k], s=55, zorder=3, edgecolor="white", linewidth=0.6)
        ax[0].annotate(LABEL[k].split(" (")[0], (x, y), textcoords="offset points",
                       xytext=offs[k], fontsize=6.8, color=C[k])
    ax[0].set_xscale("log")
    ax[0].set_xlabel("parameters"); ax[0].set_ylabel("one-step rel. $L_2$ error")
    ax[0].set_title("(a) accuracy vs size")
    ax[0].margins(x=0.25, y=0.2)
    # (b) spectrum log-error + blow-up rate. spec_logerr_mean is None when every
    # rollout blew up (no surviving spectrum) -> plot as NaN (bar absent).
    labs = [LABEL[k].split(" (")[0] for k in models]
    def _se(v): return v if (v is not None and np.isfinite(v)) else np.nan
    se = [_se(R[k]["spec_logerr_mean"]) for k in models]
    bu = [R[k]["blowup_rate"]*100 for k in models]
    xpos = np.arange(len(models))
    b1 = ax[1].bar(xpos-0.2, np.clip(se, 0, 1.2), 0.4, color=[C[k] for k in models], label="spectrum log-error")
    ax1b = ax[1].twinx()
    ax1b.plot(xpos+0.2, bu, "o", color="0.2", ms=6)
    ax1b.set_ylabel("blow-up rate (%)", fontsize=8); ax1b.set_ylim(-5, 108)
    ax1b.spines["top"].set_visible(False)
    ax[1].set_ylabel("spectrum log-error (clipped)")
    ax[1].set_xticks(xpos); ax[1].set_xticklabels(labs, rotation=25, ha="right", fontsize=6.8)
    ax[1].set_title("(b) fidelity & stability")
    save(fig, os.path.join(FIG, "fig5_summary"))


def fig_schematic():
    """Fig 0 — concept: RG coarse-graining + octave-tied (scale-equivariant) weights."""
    import matplotlib.patches as mp
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    # (a) octave rings in the Fourier plane, same tile pattern repeated (tying)
    a = ax[0]; a.set_aspect("equal"); a.set_xlim(-1.05, 1.05); a.set_ylim(-1.05, 1.05)
    a.axis("off"); a.set_title("(a) octave-tied spectral weights")
    radii = [0.18, 0.34, 0.62, 1.0]
    cols = [C["rgno"], C["fno"], C["fno_diss"], C["unet"]]  # 4 phi-bins repeated per octave
    for ri in range(len(radii)-1):
        r0, r1 = radii[ri], radii[ri+1]
        for ti in range(8):
            t0 = ti/8*2*np.pi; t1 = (ti+1)/8*2*np.pi
            w = mp.Wedge((0, 0), r1, np.degrees(t0), np.degrees(t1), width=r1-r0,
                         facecolor=cols[(ti) % len(cols)], edgecolor="white", lw=0.6, alpha=0.85)
            a.add_patch(w)
    a.text(0, -1.28, "each octave (ring) shares the SAME\nweights $\\Rightarrow$ scale-equivariance",
           ha="center", va="top", fontsize=7.2)
    for r, lab in zip(radii[1:], ["$k$", "$2k$", "$4k$"]):
        a.text(r*0.72, r*0.72, lab, fontsize=7, color="0.2")
    # (b) contrast FNO vs RG-NO
    b = ax[1]; b.axis("off"); b.set_xlim(0, 1); b.set_ylim(0, 1)
    b.set_title("(b) inductive bias")
    b.add_patch(mp.FancyBboxPatch((0.04, 0.55), 0.92, 0.34, boxstyle="round,pad=0.02",
                fc="#f4f4f4", ec=C["fno"], lw=1.4))
    b.text(0.5, 0.80, "FNO", ha="center", fontsize=9, color=C["fno"], weight="bold")
    b.text(0.5, 0.635, "independent weight per mode\n(scale-dependent; blind to unseen scales)",
           ha="center", va="center", fontsize=7)
    b.add_patch(mp.FancyBboxPatch((0.04, 0.09), 0.92, 0.34, boxstyle="round,pad=0.02",
                fc="#eef4fa", ec=C["rgno"], lw=1.4))
    b.text(0.5, 0.34, "RG-NO (ours)", ha="center", fontsize=9, color=C["rgno"], weight="bold")
    b.text(0.5, 0.175, "one kernel tied across octaves\n(RG fixed point; linear-mode bound if contractive)",
           ha="center", va="center", fontsize=7)
    save(fig, os.path.join(FIG, "fig1_schematic"))


def fig_reynolds():
    """Fig 6 — Reynolds-number robustness: RG-NO trained @med deploys across Re.
    Leakage-free protocol: med-only normalization, contiguous train block,
    held-out tail ICs, per-step first-passage blow-up."""
    import json
    RR = json.load(open(os.path.join(ROOT, "results", "reynolds.json")))
    order = ["lo", "med", "hi"]
    knees = [RR["dissipation_knee"]["settings"][r]["k_d"] for r in order]
    xlab = [f"{label} Re\n$k_d{{\\approx}}{knee}$"
            for label, knee in zip(("low", "med", "high"), knees)]
    fig, ax = plt.subplots(figsize=(4.2, 3.1))
    x = np.arange(3)
    rg = [RR["rgno"][r]["specerr"] for r in order]
    ax.plot(x, rg, "o-", color=C["rgno"], lw=2, ms=7, label="RG-NO (trained @ med Re)")
    for xi, v in zip(x, rg):
        ax.annotate(f"{v:.2f}", (xi, v), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=6.8, color=C["rgno"])
    ax.axhspan(0, 0.28, color=C["rgno"], alpha=0.08, lw=0)
    # FNO blows up on the majority of rollouts at every Re (survivor spectral error is
    # off-scale / undefined). Mark blow-up RATE at each Re rather than a spurious on-axis
    # error value (FNO 80/100/100% blow-up).
    fno_bl = [RR["fno"][r]["blowup"] for r in order]
    band_y = 0.60
    ax.axhspan(band_y - 0.03, band_y + 0.03, color=C["fno"], alpha=0.10, hatch="//////", lw=0)
    for xi in x:
        ax.plot(xi, band_y, "X", color=C["fno"], ms=9,
                label="FNO (blow-up on most rollouts)" if xi == 0 else None)
        ax.annotate(f"{fno_bl[xi]:.0%}", (xi, band_y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=6.5, color=C["fno"])
    ax.text(2.34, band_y - 0.06, "FNO blow-up rate", ha="right", va="center",
            fontsize=6.3, color=C["fno"])
    ax.axvline(1, color="0.7", ls=":", lw=1)
    ax.text(1.04, 0.42, "training Re", rotation=90, va="center", ha="left",
            fontsize=6.5, color="0.5")
    ax.set_xticks(x); ax.set_xticklabels(xlab, fontsize=7.5)
    ax.set_ylabel("rollout spectral log-error"); ax.set_ylim(0, 0.66)
    ax.set_xlim(-0.35, 2.35)
    ax.set_title("Reynolds-number robustness (zero-shot transfer)")
    # legend in the empty mid-band (0.3–0.55), clear of the RG-NO curve (<0.25) and the
    # FNO blow-up band (~0.6)
    ax.legend(loc="center", fontsize=6.8, bbox_to_anchor=(0.60, 0.68), framealpha=0.92,
              frameon=True, edgecolor="0.8")
    save(fig, os.path.join(FIG, "fig6_reynolds"))


def fig_3d():
    """128^3 slice, 128^3/256^3 DNS spectra, and 3-D representation size."""
    import json, torch
    from rgno.spectral import kinetic_energy_spectrum3d
    R3 = json.load(open(os.path.join(ROOT, "results", "results3d.json")))
    STUDY256 = os.path.join(ROOT, "studies", "three_d_256")
    D3 = np.load(os.path.join(ROOT, "results", "data", "turb3d_128_hermitian.npy"), mmap_mode="r")
    fig, ax = plt.subplots(1, 3, figsize=(8.4, 2.7))
    # (a) x-velocity mid-plane from the held-out trajectory.
    sl = np.asarray(D3[1, 120, 0, :, :, 64])
    im = ax[0].imshow(sl, cmap="RdBu_r", vmin=-3*sl.std(), vmax=3*sl.std())
    ax[0].set_title("(a) 3D velocity slice (128$^3$)"); ax[0].set_xticks([]); ax[0].set_yticks([])
    fig.colorbar(im, ax=ax[0], fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)
    # (b) Three-component DNS reference from held-out trajectory 1 only, matching the
    # test reference used by the corrected 128^3 calibration/test protocol.
    spectra = []
    for t in range(0, 150, 12):
        u = torch.tensor(np.asarray(D3[1, t]), dtype=torch.float32, device="cuda")
        _, Et = kinetic_energy_spectrum3d(u)
        spectra.append(Et.cpu().numpy())
    E128 = np.mean(spectra, axis=0)
    S256 = np.load(os.path.join(STUDY256, "data", "streaming_spectra.npy"), mmap_mode="r")
    E256 = np.mean(S256[1, ::12], axis=0)
    k128 = np.arange(2, 43)
    k256 = np.arange(2, 86)
    ax[1].loglog(k128, E128[k128]/E128[4], color=C["dns"], lw=2, label="$128^3$ DNS")
    ax[1].loglog(k256, E256[k256]/E256[4], color=C["rgno"], lw=1.8, label="$256^3$ DNS")
    kf = np.arange(4, 30)
    ax[1].loglog(kf, (kf/4.0)**(-5/3), "--", color=C["fno"], lw=1.5,
                 label="$k^{-5/3}$ (Kolmogorov)")
    ax[1].set_xlabel("wavenumber $k$"); ax[1].set_ylabel("$E(k)/E(4)$")
    ax[1].set_title("(b) held-out DNS spectra")
    ax[1].legend(loc="lower left", fontsize=6.4); _logx(ax[1],[2,5,10,20,40,80])
    # (c) parameter efficiency in 3D: the untrained Chollet-Lesieur port-Hamiltonian
    # closure that reaches k^-5/3 (26 params, matching the main text) vs a 3D FNO.
    p = [26, R3["fno"]["params"]]
    ax[2].bar([0, 1], p, color=[C["rgno"], C["fno"]], width=0.55)
    ax[2].set_yscale("log"); ax[2].set_ylabel("parameters (3D operator)")
    ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(["PH-RG-NO\n(CL closure)", "FNO"], fontsize=7.5)
    ax[2].text(0, p[0]*2.2, f"{p[0]:d}", ha="center", fontsize=7.5, color=C["rgno"])
    ax[2].text(1, p[1]*1.6, f"{p[1]/1e6:.0f}M", ha="center", fontsize=7.5, color=C["fno"])
    ax[2].set_ylim(3, p[1]*6)
    ax[2].set_title(f"(c) $\\sim$10$^6$$\\times$ fewer parameters")
    ax[2].margins(y=0.3)
    save(fig, os.path.join(FIG, "fig9_3d"))


def fig_porthamiltonian():
    """Fig 7 — the accuracy-stability frontier and its port-Hamiltonian resolution."""
    import json
    S = json.load(open(os.path.join(ROOT, "results", "stability_study.json")))
    # Fig. 7 and Table 3 use the same 1000-step/five-IC protocol as the constrained
    # frontier. The separate 800-step/60-rollout capacity sweep is reserved for Table 4.
    PH = json.load(open(os.path.join(ROOT, "results", "porthamiltonian.json")))["ph2d"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1))
    # (a) accuracy vs spectral fidelity; stable=filled, unstable=hollow
    pts = {"plain_rgno": ("plain RG-NO", C["rgno"]),
           "sweep_rgno": ("sweep (free)", C["fno"]),
           "sp_contract": ("contractive", C["unet"]),
           "hamiltonian": ("unitary", C["fno_diss"]),
           "sp_diag": ("diag. dissip.", "#888888")}
    CLIP = 4.4
    any_clipped = any(((not np.isfinite(S[k]["specerr"])) or S[k]["specerr"] > CLIP)
                      for k in pts)
    if any_clipped:
        ax[0].axhspan(CLIP, 5.1, color="0.5", alpha=0.10, hatch="////", lw=0)
        ax[0].text(0.055, CLIP+0.28, "diverged: spectral error clipped to top",
                   fontsize=6.0, color="0.35", va="center")
    for k, (lab, col) in pts.items():
        se = S[k]["specerr"]; ac = S[k]["onestep"]
        stable = S[k]["amp_ratio"] < 3 and S[k]["amp_ratio"] > 0.4 and np.isfinite(se)
        clipped = (not np.isfinite(se)) or se > CLIP           # mark, don't silently clip (item 16)
        se_plot = CLIP if clipped else se
        off = {"plain_rgno": (5, 8), "sp_contract": (8, 8), "sweep_rgno": (10, 8),
               "hamiltonian": (5, 4), "sp_diag": (5, 4)}.get(k, (5, 4))
        ha = "left"
        ax[0].scatter(ac, se_plot, s=60, facecolor=col if stable else "none",
                      edgecolor=col, linewidth=1.6, zorder=3,
                      marker="^" if clipped else "o")
        ax[0].annotate(lab + (r" ($\infty$)" if clipped else ""), (ac, se_plot),
                       textcoords="offset points", xytext=off,
                       fontsize=6.6, color=col, ha=ha)
    ax[0].scatter(PH["onestep"], PH["specerr"], s=110, marker="*", facecolor=C["rgno"],
                  edgecolor="k", linewidth=0.8, zorder=5)
    ax[0].annotate("port-Hamiltonian (ours)", (PH["onestep"], PH["specerr"]),
                   textcoords="offset points", xytext=(10, -9), fontsize=6.8, color=C["rgno"], weight="bold")
    ax[0].set_xlabel("one-step rel. $L_2$ error"); ax[0].set_ylabel("rollout spectral log-error")
    ax[0].set_title("(a) accuracy–stability frontier"); ax[0].set_ylim(-0.4, 4.4); ax[0].set_xlim(0.05, 0.83)
    ax[0].text(0.62, 0.32, "filled = stable\nhollow = unstable / collapse",
               transform=ax[0].transAxes, fontsize=6.2, color="0.4", ha="left", va="top")
    # (b) amplitude ratio over rollout: only PH holds ~1
    labs = ["plain\nRG-NO", "unitary", "contractive", "port-Ham.\n(ours)"]
    ars = [S["plain_rgno"]["amp_ratio"], S["hamiltonian"]["amp_ratio"],
           S["sp_contract"]["amp_ratio"], PH["amp_ratio"]]
    cols = [C["rgno"], C["fno_diss"], C["unet"], C["rgno"]]
    ax[1].bar(range(4), ars, color=cols, width=0.6, edgecolor="k", linewidth=0.5)
    ax[1].axhline(1.0, color="0.3", ls="--", lw=1); ax[1].text(3.4, 1.05, "ideal (=1)", fontsize=6.5, ha="right", color="0.3")
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(labs, fontsize=7)
    ax[1].set_ylabel("1000-step amplitude ratio"); ax[1].set_ylim(0, 1.25)
    ax[1].set_title("(b) max-amplitude ratio over rollout")
    save(fig, os.path.join(FIG, "fig7_porthamiltonian"))


def fig_3d_trajectory():
    """Fig. 10: paired classical/learned cross-resolution validation."""
    import json
    bounded = json.load(open(os.path.join(
        ROOT, "results", "bounded_learned_3d_closure.json"
    )))
    pairs = [bounded[f"test_{resolution}"] for resolution in (48, 128, 256)]
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.25))

    # (a) The same learned controller is compared with each frozen classical anchor.
    x = np.arange(3)
    classical_slope = [pair["classical_anchor"]["rollout_slope"] for pair in pairs]
    learned_slope = [pair["bounded_learned"]["rollout_slope"] for pair in pairs]
    dns_slope = [pair["bounded_learned"]["reference_slope"] for pair in pairs]
    ax[0].plot(x, dns_slope, "s--", color=C["dns"], lw=1.6, ms=6,
               label="held-out DNS")
    ax[0].plot(x, classical_slope, "o-", color=C["fno_diss"], lw=1.8, ms=6,
               label="classical CL anchor")
    ax[0].plot(x, learned_slope, "D-", color=C["rgno"], lw=2, ms=6,
               label="bounded learned")
    ax[0].set_xticks(x); ax[0].set_xticklabels(["48$^3$\n270 steps", "128$^3$\n600 steps",
                                                 "256$^3$\n600 steps"])
    ax[0].set_ylabel("inertial-range spectrum slope")
    ax[0].set_ylim(-1.84, -1.49)
    ax[0].set_title("(a) slopes at matched horizon $T=13.5$")
    ax[0].legend(loc="lower left", fontsize=6.4, frameon=False)

    # (b) The prespecified full-band metric improves, while panel (a) records
    # that fitted-slope improvement is not uniform.
    classical_rmse = [pair["classical_anchor"]["spectral_log_rmse"] for pair in pairs]
    learned_rmse = [pair["bounded_learned"]["spectral_log_rmse"] for pair in pairs]
    improvements = [
        100.0 * (classic - learned) / classic
        for classic, learned in zip(classical_rmse, learned_rmse)
    ]
    width = 0.34
    ax[1].bar(x - width/2, classical_rmse, width, color=C["fno_diss"],
              label="classical CL anchor", edgecolor="white", linewidth=0.5)
    ax[1].bar(x + width/2, learned_rmse, width, color=C["rgno"],
              label="bounded learned", edgecolor="white", linewidth=0.5)
    for xi, (classic, learned, improvement) in enumerate(
            zip(classical_rmse, learned_rmse, improvements)):
        ax[1].text(xi - width/2, classic + 0.008, f"{classic:.3f}",
                   ha="center", va="bottom", fontsize=6.4)
        ax[1].text(xi + width/2, learned + 0.008, f"{learned:.3f}",
                   ha="center", va="bottom", fontsize=6.4)
        ax[1].text(xi, max(classic, learned) + 0.035, f"{improvement:.1f}% lower",
                   ha="center", va="bottom", fontsize=6.4, color="0.3")
    ax[1].set_ylabel("unit-invariant spectral log-RMSE")
    ax[1].set_xticks(x); ax[1].set_xticklabels(["48$^3$", "128$^3$", "256$^3$"])
    ax[1].set_ylim(0, 0.34)
    ax[1].set_title("(b) full-band spectral fidelity")
    ax[1].legend(loc="upper left", fontsize=6.4, frameon=False)
    save(fig, os.path.join(FIG, "fig10_3d_trajectory"))


def fig_graphical_abstract():
    """Graphical abstract — one-panel story: problem (blow-up) -> method (octave-tied
    port-Hamiltonian, RG fixed point) -> result (proved 2D energy bound + held-out 3D spectrum)."""
    import json
    import matplotlib.patches as mp
    F2 = np.load(os.path.join(ROOT, "results", "figdata.npz"))
    R128 = json.load(open(os.path.join(ROOT, "results", "results3d_128.json")))
    R48 = json.load(open(os.path.join(ROOT, "results", "learned_3d_closure_controls.json")))
    R256 = json.load(open(os.path.join(ROOT, "studies", "three_d_256", "results",
                                      "closure_results.json")))
    fig = plt.figure(figsize=(7.4, 4.2))
    try:
        fig.set_layout_engine("none")   # manual layout for the composite abstract
    except Exception:
        pass
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[1.05, 1.0, 1.05],
                          hspace=0.75, wspace=0.5, top=0.86, bottom=0.12, left=0.09, right=0.97)

    # ---- title strip ----
    fig.suptitle("Renormalization-Group Neural Operator: structure with a proved energy bound",
                 fontsize=10, weight="bold", y=1.02)

    # ---- (1) PROBLEM: neural operators blow up ----
    axP = fig.add_subplot(gs[0, 0])
    for k, col in [("fno", C["fno"]), ("rgno_untied", C["rgno_untied"])]:
        A = F2[f"{k}_amax_all"]; t = np.arange(A.shape[1]) * 5
        axP.plot(t, np.nanmedian(A, 0), color=col, lw=1.6)
    axP.plot(np.arange(F2["rgno_amax_all"].shape[1])*5,
             np.nanmedian(F2["rgno_amax_all"], 0), color=C["rgno"], lw=2)
    axP.set_yscale("log"); axP.set_title("Problem:\nsurrogates blow up", fontsize=8)
    axP.set_xlabel("rollout step", fontsize=7); axP.set_ylabel("max$|\\omega|$", fontsize=7)
    axP.tick_params(labelsize=6)
    axP.text(0.05, 0.9, "FNO / ablation\n$\\to$ diverge", transform=axP.transAxes,
             fontsize=6, color=C["rgno_untied"], va="top",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.5))
    axP.text(0.95, 0.14, "RG-NO (ours)\n0/60 blow-ups", transform=axP.transAxes,
             fontsize=6, color=C["rgno"], va="bottom", ha="right")

    # ---- (2) METHOD: octave-tied weights = RG fixed point ----
    axM = fig.add_subplot(gs[0, 1]); axM.set_aspect("equal"); axM.axis("off")
    axM.set_title("Method:\noctave-tied = RG fixed point", fontsize=8)
    radii = [0.22, 0.42, 0.72, 1.05]
    cols = [C["rgno"], C["fno_diss"], C["fno"], C["unet"]]
    for ri in range(len(radii)-1):
        r0, r1 = radii[ri], radii[ri+1]
        for ti in range(6):
            t0 = ti/6*360; t1 = (ti+1)/6*360
            axM.add_patch(mp.Wedge((0, 0), r1, t0, t1, width=r1-r0,
                          facecolor=cols[ti % len(cols)], edgecolor="white", lw=0.5, alpha=0.85))
    axM.set_xlim(-1.15, 1.15); axM.set_ylim(-1.15, 1.15)
    axM.text(0, -1.32, "same kernel every octave\n$\\Rightarrow$ scale-equivariant",
             ha="center", va="top", fontsize=6)

    # ---- (3) METHOD-2: port-Hamiltonian energy budget (schematic) ----
    axH = fig.add_subplot(gs[0, 2]); axH.axis("off"); axH.set_xlim(0, 1); axH.set_ylim(0, 1)
    axH.set_title("Energy structure", fontsize=8)
    axH.add_patch(mp.FancyBboxPatch((0.04, 0.10), 0.92, 0.74, boxstyle="round,pad=0.02",
                  fc="#eef4fa", ec=C["rgno"], lw=1.2, zorder=0))
    axH.text(0.5, 0.70, r"$\frac{d}{dt}\|\omega\|^2 = 0 - \mathrm{diss.} + \langle\omega,F\rangle$",
             ha="center", fontsize=7.5)
    axH.text(0.5, 0.44, "conservative bracket\ndoes no work $\\Rightarrow$", ha="center",
             fontsize=6, color="0.35")
    axH.text(0.5, 0.22, "2D absorbing ball proved;\ndiscrete / 3D conditional", ha="center",
             fontsize=6.2, color=C["rgno"], weight="bold")

    # ---- (4) RESULT 2D: amplitude ratio bars ----
    import json as _j
    PH = _j.load(open(os.path.join(ROOT, "results", "porthamiltonian.json")))["ph2d"]
    S = _j.load(open(os.path.join(ROOT, "results", "stability_study.json")))
    axR = fig.add_subplot(gs[1, 0])
    vals = [S["sp_contract"]["amp_ratio"], S["hamiltonian"]["amp_ratio"], PH["amp_ratio"]]
    labs = ["contr.", "unitary", "port-H\n(ours)"]
    axR.bar(range(3), vals, color=["0.7", "0.7", C["rgno"]], width=0.6, edgecolor="k", lw=0.4)
    axR.axhline(1.0, color="0.3", ls="--", lw=0.9)
    axR.set_ylim(0, 1.25); axR.set_xticks(range(3)); axR.set_xticklabels(labs, fontsize=6)
    axR.tick_params(labelsize=6); axR.set_ylabel("1000-step\namp. ratio", fontsize=7)
    axR.set_title("Result (2D): energy-bound structure + accuracy", fontsize=8)

    # ---- (5) RESULT 3D: matched-horizon replication across resolutions ----
    axK = fig.add_subplot(gs[1, 1:])
    m48 = R48["classical_cl"]["test"]
    m128 = R128["best"]
    m256 = R256["held_out_test"]
    x = np.arange(3)
    model = [m48["rollout_slope"], m128["rollout_slope"], m256["rollout_slope"]]
    dns = [m48["ref_slope"], R128["ref_slope_test"], R256["reference_slope_test"]]
    axK.plot(x, dns, "s--", color="0.25", lw=1.6, ms=6, label="held-out DNS")
    axK.plot(x, model, "o-", color=C["rgno"], lw=2, ms=7, label="classical CL")
    for xi, (sm, sd) in enumerate(zip(model, dns)):
        axK.annotate(f"{sm:.3f}", (xi, sm), textcoords="offset points", xytext=(0, 7),
                     ha="center", fontsize=6.2, color=C["rgno"])
        axK.annotate(f"{sd:.3f}", (xi, sd), textcoords="offset points", xytext=(0, -10),
                     ha="center", fontsize=6.2, color="0.25")
    axK.set_xticks(x); axK.set_xticklabels(["48$^3$", "128$^3$", "256$^3$"])
    axK.set_ylim(-1.9, -1.4)
    axK.set_ylabel("3D spectrum slope", fontsize=7)
    axK.tick_params(labelsize=6)
    axK.legend(loc="upper center", ncol=2, fontsize=6.2, frameon=False)
    axK.text(0.5, 0.06, "$T=13.5$; 9/9 finite; safeguards 0/0",
             transform=axK.transAxes, ha="center", fontsize=6.2, color="0.35")
    axK.set_title("Result (3D): near-Kolmogorov slopes across three grids", fontsize=8)
    save(fig, os.path.join(GA_DIR, "graphical_abstract"))


def fig_tradeoff():
    """Fig 8 — the amplitude–spectrum trade-off and why an energy bound is useful despite its
    small accuracy cost. (a) All-operator panorama: spectral log-error rises as the
    amplitude ratio departs from ideal conservation (collapse amp<<1 or divergence
    amp>>1). (b) Capacity trajectories: adding capacity drives the base RG-NO toward
    blow-up (red rings), while the port-Hamiltonian operator stays pinned in the safe,
    near-conserving corner. Illustrative (7 operators / strict-split protocol), not a
    fitted law."""
    S = json.load(open(os.path.join(ROOT, "results", "stability_study.json")))
    cs = json.load(open(os.path.join(ROOT, "results", "capacity_stability.json")))
    ph = json.load(open(os.path.join(ROOT, "results", "ph_capacity.json")))
    ph0 = next(r for r in ph if r["n_phi"] == 4)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.5))

    # ---- (a) all-operator panorama ----
    pts = [("plain RG-NO", S['plain_rgno']['amp_ratio'], S['plain_rgno']['specerr'], 'emp'),
           ("port-Ham.", ph0["amp_med"], ph0["specerr_mean"], 'prov'),
           ("SP-diag", S['sp_diag']['amp_ratio'], S['sp_diag']['specerr'], 'col'),
           ("Hamiltonian", S['hamiltonian']['amp_ratio'], S['hamiltonian']['specerr'], 'col'),
           ("SP-contractive", S['sp_contract']['amp_ratio'], S['sp_contract']['specerr'], 'col'),
           ("Sweep", S['sweep_rgno']['amp_ratio'], S['sweep_rgno']['specerr'], 'div')]
    # semantic colours (independent of the model palette, to avoid clashes)
    sty = {'prov': ('#0072B2', '*', 320, 'energy bound; discrete conditional'),
           'emp':  ('#000000', 'o', 70,  'empirically stable (no proof)'),
           'col':  ('#D55E00', 'v', 75,  'collapses (amp$\\ll$1)'),
           'div':  ('#9467bd', '^', 75,  'diverges (amp$\\gg$1)')}
    seen = set()
    ax[0].axvspan(0, 0.3, color='#0072B2', alpha=0.06, zorder=0)
    lab_off = {"plain RG-NO": (7, -6), "port-Ham.": (8, 6), "SP-diag": (7, 3),
               "Hamiltonian": (-4, 8), "SP-contractive": (7, -2), "Sweep": (-6, 9)}
    for name, amp, se, cl in pts:
        col, mk, sz, lab = sty[cl]; x = abs(amp - 1.0)
        ax[0].scatter(x, se, c=col, marker=mk, s=sz, edgecolor='k', linewidth=0.6,
                      zorder=3, label=(lab if cl not in seen else None)); seen.add(cl)
        ax[0].annotate(name, (x, se), textcoords="offset points",
                       xytext=lab_off.get(name, (6, 5)), fontsize=6.3)
    ax[0].set_xscale('symlog', linthresh=0.3)
    ax[0].set_xlabel("amplitude deviation $|\\mathrm{amp}-1|$")
    ax[0].set_ylabel("rollout spectral log-error")
    ax[0].set_title("(a) amplitude–spectrum trade-off", fontsize=8.5)
    ax[0].set_ylim(-0.3, 4.4)
    ax[0].legend(fontsize=5.9, loc='center left', bbox_to_anchor=(0.0, 0.55),
                 ncol=1, handletextpad=0.3, borderpad=0.3, labelspacing=0.25)
    ax[0].grid(alpha=0.2)

    # ---- (b) capacity trajectories (zoom into the safe corner) ----
    plain = [(r['n_theta'], r['amp_med'], r['specerr_mean'], r['blowup']) for r in cs if not r['spectral_norm']]
    port = [(r['n_phi'], r['amp_med'], r['specerr_mean'], r['blowup']) for r in ph]
    ax[1].axvspan(0, 0.3, color=C['rgno'], alpha=0.06, zorder=0)

    def traj(data, col, lab, mk, sym):
        xs = [abs(a - 1) for _, a, _, _ in data]; ys = [s for _, _, s, _ in data]
        ax[1].plot(xs, ys, '-', color=col, lw=1.2, alpha=0.5, zorder=2)
        for (n, a, s, b), x, y in zip(data, xs, ys):
            frac = b / 60.0
            ax[1].scatter(x, y, s=70 + frac * 240, facecolor=col, marker=mk,
                          edgecolor='red' if frac > 0 else 'k',
                          linewidth=0.8 + frac * 4, zorder=4)
            lo = f"{sym}={n}" + (f" ({b}/60)" if b > 0 else "")

            if sym == "$n_\\theta$" and n == 32:
                off = (8, 5)  # shift right 8 pt
            elif sym == "$n_\\varphi$" and n == 16:
                off = (-10, 5)  # shift left 10 pt
            elif sym == "$n_\\varphi$" and n == 4:
                off = (6, 0)  # label offset (points)
            else:
                off = (5, 5)  # default offset

            ax[1].annotate(lo, (x, y), textcoords="offset points", xytext=off,
                           fontsize=5.6, color='red' if frac > 0 else '0.35')
        ax[1].plot([], [], marker=mk, color=col, lw=1.2, label=lab)

    traj(plain, '#000000', "plain RG-NO (base): $n_\\theta$ 4$\\to$32", 'o', "$n_\\theta$")
    traj(port, '#0072B2', "port-Ham.: $n_\\varphi$ 4$\\to$32", '*', "$n_\\varphi$")
    ax[1].text(0.008, 0.183, "safe / near-conserving", fontsize=6, color='#0072B2')
    ax[1].set_xlim(-0.02, 0.34); ax[1].set_ylim(0.10, 0.19)
    ax[1].set_xlabel("amplitude deviation $|\\mathrm{amp}-1|$")
    ax[1].set_ylabel("rollout spectral log-error")
    ax[1].set_title("(b) capacity trajectories (ring $\\propto$ blow-up)", fontsize=8.5)
    ax[1].legend(fontsize=6.3, loc='lower left')
    ax[1].grid(alpha=0.2)
    save(fig, os.path.join(FIG, "fig8_tradeoff"))


if __name__ == "__main__":
    fig_schematic(); print("fig1 done")
    fig_substrate(); print("fig2 done")
    fig_stability(); print("fig3 done")
    fig_spectrum(); print("fig4 done")
    fig_summary(); print("fig5 done")
    fig_reynolds(); print("fig6 done")
    fig_3d(); print("fig9 done")
    fig_porthamiltonian(); print("fig7 done")
    fig_3d_trajectory(); print("fig10 done")
    fig_tradeoff(); print("fig8 done")
    fig_graphical_abstract(); print("graphical abstract done")
    print("all figures ->", FIG)
