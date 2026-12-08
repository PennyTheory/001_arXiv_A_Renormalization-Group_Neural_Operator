"""
Step 3b — run the Chollet-Lesieur port-Hamiltonian operator at 128^3.

Evaluates the 128^3 arm of the matched-physical-horizon cross-resolution study. The
same physics-based closure is evaluated with both the manuscript's normalized
log-error and the unit-invariant RMSE of log(E_model/E_DNS); only the latter is
compared across resolutions.

No gradient training is used (the best 3D operator is physics-based, 26 configurable
degrees of freedom). We scan the CL plateau nu0 on three calibration initial conditions
from trajectory 0, select by agreement with that trajectory's inertial-range slope,
then report the selected value on two correlated initial conditions
from the disjoint trajectory 1. Calibration and test references are constructed from
their respective trajectories; test statistics never enter model selection.

Runtime ~5-8 min, ~3.7 GB GPU.  ->  results/results3d_128.json
"""
import os, sys, json, time
import numpy as np, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from rgno.sweep import PortHamiltonianRGNO3dEddy
from rgno.spectral import kinetic_energy_spectrum3d
from experiments.gen_data3d_128 import DT as DNS_DT, STRIDE as SNAPSHOT_STRIDE

DEV = "cuda"; ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
N = 128
KC = 42.0          # dealiased cutoff (128/3 ~ 42) for the eddy-viscosity cusp
DT0 = DNS_DT * SNAPSHOT_STRIDE
NSUB = 6           # substeps (CFL headroom at 128^3)
KREF = np.arange(4, 30)   # clean -5/3 inertial range at 128^3
CL = 0.267 * 1.4**-1.5    # classic Chollet-Lesieur plateau


def spec(u):
    # full three-component kinetic-energy spectrum (isotropic), NOT a single component
    _, E = kinetic_energy_spectrum3d(u); return E.cpu().numpy()


def main():
    path = os.path.join(ROOT, "results", "data", "turb3d_128_hermitian.npy")
    if not os.path.exists(path):
        print("!! run experiments/gen_data3d_128.py first (turb3d_128_hermitian.npy missing)"); return
    D = np.load(path, mmap_mode="r")                 # (2,150,3,128,128,128) — mmap to save RAM
    SCALE = float(np.std(np.asarray(D[0, :20]).astype(np.float32)))
    # Calibration and test statistics are separated by trajectory. The energy set-point
    # is a model-selection quantity and is therefore derived from trajectory 0 only.
    def trajectory_reference(s):
        Es, refs = [], []
        for t in range(0, 150, 12):
            u = torch.tensor(np.asarray(D[s, t]), dtype=torch.float32, device=DEV)/SCALE
            Es.append(float((torch.fft.rfftn(u, dim=(1, 2, 3)).abs()**2).sum()/N**3))
            refs.append(spec(u))
        ref = np.mean(refs, 0)
        slope = float(np.polyfit(np.log(KREF), np.log(ref[KREF]+1e-30), 1)[0])
        return float(np.mean(Es)), ref, slope

    Estar, ref_cal, ref_slope_cal = trajectory_reference(0)
    _, ref_test, ref_slope_test = trajectory_reference(1)
    print(f"scale={SCALE:.3f} Estar(cal)={Estar:.0f} "
          f"DNS slopes cal/test={ref_slope_cal:+.2f}/{ref_slope_test:+.2f}", flush=True)

    # Split ICs into a CALIBRATION set (used to pick nu0) and a TEST set (used to
    # report the final numbers), with NO overlap, so nu0 is not selected on the same data
    # it is reported on.  With only two DNS trajectories we split by trajectory:
    #   calibration = trajectory 0 ICs ; test = trajectory 1 ICs.
    CAL_ICS = [(0, 30), (0, 90), (0, 140)]     # pick nu0 here
    TEST_ICS = [(1, 20), (1, 120)]             # report final metrics here (unseen by selection)

    def eval_ic_set(net, ic_set, reference):
        ars, ses, log_rmses, sls = [], [], [], []
        max_high_fraction = 0.0
        numerator_clamps = 0; denominator_clamps = 0; n_internal_substeps = 0
        with torch.no_grad():
            for (s, t) in ic_set:
                u = torch.tensor(np.asarray(D[s, t]), dtype=torch.float32, device=DEV)/SCALE
                a0 = u.abs().max().item(); sp = []; ok = True
                for it in range(600):
                    u, diag = net(u.unsqueeze(0), return_diagnostics=True)
                    u = u.squeeze(0)
                    max_high_fraction = max(max_high_fraction, diag["max_high_fraction"])
                    numerator_clamps += diag["numerator_clamp_activations"]
                    denominator_clamps += diag["denominator_clamp_activations"]
                    n_internal_substeps += diag["n_internal_substeps"]
                    if not torch.isfinite(u).all(): ars.append(np.inf); ses.append(np.nan); sls.append(np.nan); ok = False; break
                    if it > 300 and it % 25 == 0: sp.append(spec(u))   # normalized units, matching reference
                if ok:
                    Em = np.mean(sp, 0); ars.append(u.abs().max().item()/a0)
                    log_difference = (np.log(Em[KREF]+1e-30)
                                      - np.log(reference[KREF]+1e-30))
                    ses.append(float(
                        np.linalg.norm(log_difference)
                        / np.linalg.norm(np.log(reference[KREF]+1e-30))
                    ))
                    log_rmses.append(float(np.sqrt(np.mean(log_difference**2))))
                    sls.append(float(np.polyfit(np.log(KREF), np.log(Em[KREF]+1e-30), 1)[0]))
        return dict(amp_ratio=float(np.median(ars)),
                    amp_ratio_values=[float(v) for v in ars],
                    rollout_steps=600,
                    physical_horizon=600*DT0,
                    blowup=float(np.mean([a == np.inf for a in ars])),
                    specerr=float(np.nanmean(ses)) if any(np.isfinite(ses)) else np.nan,
                    specerr_std=float(np.nanstd(ses)) if any(np.isfinite(ses)) else np.nan,
                    specerr_values=[float(v) for v in ses],
                    spec_log_rmse_unit_invariant=(
                        float(np.nanmean(log_rmses)) if log_rmses else np.nan
                    ),
                    spec_log_rmse_values=[float(v) for v in log_rmses],
                    rollout_slope=float(np.nanmean(sls)) if any(np.isfinite(sls)) else np.nan,
                    rollout_slope_std=float(np.nanstd(sls)) if any(np.isfinite(sls)) else np.nan,
                    rollout_slope_values=[float(v) for v in sls],
                    max_high_energy_fraction=max_high_fraction,
                    numerator_clamp_activations=numerator_clamps,
                    denominator_clamp_activations=denominator_clamps,
                    clamp_activations=numerator_clamps+denominator_clamps,
                    n_internal_substeps=n_internal_substeps)

    out = {"ref_slope": ref_slope_test, "ref_slope_cal": ref_slope_cal,
           "ref_slope_test": ref_slope_test, "Estar_from": "calibration trajectory 0",
           "kc": KC, "N": N,
           "time_protocol": {"data": "turb3d_128_hermitian.npy",
                             "dns_timestep": DNS_DT,
                             "snapshot_stride": SNAPSHOT_STRIDE,
                             "operator_step": DT0},
           "protocol": "nu0 and Estar selected using trajectory 0 only; reported on "
                       "disjoint trajectory 1 using a trajectory-1 DNS reference; the "
                       "two test ICs are correlated frames from that trajectory"}
    for scale in [1.0, 0.6, 0.4, 0.25, 0.12, 0.05, 0.03, 0.012, 0.006,
                  0.003, 0.0015, 0.001, 0.0007, 0.0005, 0.0003]:
        net = PortHamiltonianRGNO3dEddy(N=N, nsub=NSUB, kc=KC, dt0=DT0, Estar=Estar,
                                        nu0=CL*scale).to(DEV).eval()
        cal = eval_ic_set(net, CAL_ICS, ref_cal)
        tst = eval_ic_set(net, TEST_ICS, ref_test)
        r = dict(nu0scale=scale, cal=cal, test=tst)
        out[f"nu0x{scale}"] = r
        print(f"nu0x{scale}: CAL specErr={cal['specerr']:.2f} slope={cal['rollout_slope']:+.2f} | "
              f"TEST specErr={tst['specerr']:.2f} slope={tst['rollout_slope']:+.2f} "
              f"blowup={tst['blowup']:.0%} clamps(cal/test)="
              f"{cal['clamp_activations']}/{tst['clamp_activations']}", flush=True)
    # Select on calibration only, restricted to finite, non-blown runs that remain in
    # the exact set-point operating regime at every recorded internal substep.  The
    # scientific target of this resolution experiment is the inertial-range exponent,
    # so the primary criterion is agreement with the calibration DNS slope.  Spectral
    # log-error breaks ties and its unconstrained minimum is recorded separately.
    cands = [(k, v) for k, v in out.items() if k.startswith("nu0x")
             and v["cal"]["blowup"] == 0
             and v["cal"]["clamp_activations"] == 0
             and np.isfinite(v["cal"]["specerr"])]
    if cands:
        _, selected_v = min(
            cands,
            key=lambda kv: (
                abs(kv[1]["cal"]["rollout_slope"] - ref_slope_cal),
                kv[1]["cal"]["specerr"],
            ),
        )
        _, spectral_v = min(cands, key=lambda kv: kv[1]["cal"]["specerr"])
        # REPORT the selected nu0's performance on the held-out TEST ICs
        out["selection_criterion"] = (
            "minimum absolute inertial-range slope error on calibration trajectory 0 "
            "among finite, non-blown, clamp-free candidates; calibration spectral "
            "log-error breaks ties"
        )
        out["selected_nu0"] = selected_v["nu0scale"]
        out["best"] = dict(nu0scale=selected_v["nu0scale"],
                           selected_on="calibration slope (traj 0)",
                           reported_on="test (traj 1)",
                           calibration_slope_error=abs(
                               selected_v["cal"]["rollout_slope"] - ref_slope_cal
                           ),
                           **selected_v["test"])
        out["calibration_spectral_error_minimum"] = dict(
            nu0scale=spectral_v["nu0scale"],
            calibration_specerr=spectral_v["cal"]["specerr"],
            calibration_slope=spectral_v["cal"]["rollout_slope"],
            reported_on="test (traj 1)",
            **spectral_v["test"],
        )
    else:
        out["best"] = None
    json.dump(out, open(os.path.join(ROOT, "results", "results3d_128.json"), "w"), indent=2)
    print("\nSELECTED nu0 (calibration slope match):", out.get("selected_nu0"))
    print("REPORTED on held-out test ICs:", out["best"])
    print("CALIBRATION spectral-error minimum:",
          out.get("calibration_spectral_error_minimum"))
    print("SAVED results/results3d_128.json", flush=True)


if __name__ == "__main__":
    main()
