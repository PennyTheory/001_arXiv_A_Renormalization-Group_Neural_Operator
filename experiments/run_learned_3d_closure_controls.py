"""Strict learned 3-D closure controls on a trajectory-disjoint protocol.

Trajectory 0 supplies normalization and all training windows. Trajectory 1 is first
used for one-step testing and five 600-step rollouts. Both learned Chollet-Lesieur
variants use the full three-component kinetic-energy spectrum in training/evaluation.
The same output includes a classical CL plateau scan selected on trajectory 0 and
reported on trajectory 1, so learned-versus-classical comparisons share one metric
and split. It also complements the learned fixed-viscosity port-Hamiltonian control
produced by ``train_porthamiltonian.py --3d-only``.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from experiments.generate_data3d import DT as DNS_DT, STRIDE as SNAPSHOT_STRIDE
from experiments.gen_data3d_128 import DT as DNS_DT_128, STRIDE as SNAPSHOT_STRIDE_128
from experiments.train_porthamiltonian import bin_matrix
from rgno.spectral import kinetic_energy_spectrum3d
from rgno.sweep import PortHamiltonianRGNO3dEddy


DEV = "cuda"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DATA = os.path.join(ROOT, "results", "data", "turb3d_hermitian.npy")
OUT = os.path.join(ROOT, "results", "learned_3d_closure_controls.json")
N = 48
K = 6
EPOCHS = 45
OPERATOR_DT = DNS_DT * SNAPSHOT_STRIDE
REFERENCE_STEPS_128 = 600
MATCHED_PHYSICAL_HORIZON = REFERENCE_STEPS_128 * DNS_DT_128 * SNAPSHOT_STRIDE_128
CLASSICAL_MATCHED_STEPS = int(round(MATCHED_PHYSICAL_HORIZON / OPERATOR_DT))
assert abs(CLASSICAL_MATCHED_STEPS * OPERATOR_DT - MATCHED_PHYSICAL_HORIZON) < 1e-12
TEST_ICS = [(1, 20), (1, 70), (1, 120), (1, 170), (1, 220)]
CAL_ICS = [(0, 20), (0, 70), (0, 120), (0, 170), (0, 220)]
CLASSICAL_SCALES = [1.0, 0.6, 0.4, 0.25, 0.12, 0.05, 0.03, 0.012, 0.006,
                    0.003, 0.0015, 0.001, 0.0007, 0.0005, 0.0003]
KREF = np.arange(3, 16)


def save_json(path, data):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    os.replace(temporary, path)


def spectrum(u):
    _, E = kinetic_energy_spectrum3d(u)
    return E.detach().cpu().numpy()


def batch_log_spectrum(u, M):
    """Differentiable full three-component shell log-spectrum for a batch."""
    power = torch.fft.fftn(u, dim=(-3, -2, -1)).abs().square().sum(1).flatten(1)
    return torch.log(power @ M.T + 1e-8)[:, 2:]


def evaluate(net, D, scale, refE, rollout_ics=TEST_ICS, one_step_trajectory=1,
             collect_diagnostics=False, rollout_steps=600):
    test = np.array([(one_step_trajectory, t) for t in range(60)])
    X = torch.tensor(D[test[:, 0], test[:, 1]], dtype=torch.float32)
    Y = torch.tensor(D[test[:, 0], test[:, 1] + 1], dtype=torch.float32)
    with torch.no_grad():
        P = torch.cat([
            net(X[i:i + 8].to(DEV) / scale) * scale
            for i in range(0, len(X), 8)
        ])
        one_step = (
            torch.linalg.vector_norm((P - Y.to(DEV)).flatten(1), dim=1)
            / torch.linalg.vector_norm(Y.to(DEV).flatten(1), dim=1)
        ).mean().item()
        amps, specerrs, log_rmses, slopes = [], [], [], []
        max_high_fraction = 0.0
        numerator_clamps = denominator_clamps = internal_substeps = 0
        for s, t in rollout_ics:
            u = torch.tensor(D[s, t], dtype=torch.float32, device=DEV) / scale
            a0 = u.abs().max().item()
            spectra = []
            finite = True
            spectrum_stride = 10 if rollout_steps <= 300 else 20
            for step in range(rollout_steps):
                if collect_diagnostics:
                    u, diag = net(u.unsqueeze(0), return_diagnostics=True)
                    u = u.squeeze(0)
                    max_high_fraction = max(max_high_fraction, diag["max_high_fraction"])
                    numerator_clamps += diag["numerator_clamp_activations"]
                    denominator_clamps += diag["denominator_clamp_activations"]
                    internal_substeps += diag["n_internal_substeps"]
                else:
                    u = net(u.unsqueeze(0)).squeeze(0)
                if not torch.isfinite(u).all():
                    finite = False
                    break
                if step > rollout_steps // 2 and step % spectrum_stride == 0:
                    spectra.append(spectrum(u * scale))
            if not finite:
                amps.append(float("inf"))
                continue
            Em = np.mean(spectra, axis=0)
            amps.append(u.abs().max().item() / a0)
            log_difference = np.log(Em[KREF] + 1e-30) - np.log(refE[KREF] + 1e-30)
            specerrs.append(float(
                np.linalg.norm(log_difference)
                / np.linalg.norm(np.log(refE[KREF] + 1e-30))
            ))
            log_rmses.append(float(np.sqrt(np.mean(log_difference ** 2))))
            slopes.append(float(np.polyfit(np.log(KREF), np.log(Em[KREF] + 1e-30), 1)[0]))
    finite_amps = [x for x in amps if np.isfinite(x)]
    result = {
        "params": net.n_params(),
        "onestep": one_step,
        "amp_ratio": float(np.median(finite_amps)) if finite_amps else None,
        "blowup_count": int(sum(not np.isfinite(x) for x in amps)),
        "n_rollouts": len(rollout_ics),
        "rollout_steps": rollout_steps,
        "physical_horizon": rollout_steps * OPERATOR_DT,
        "specerr": float(np.mean(specerrs)) if specerrs else None,
        "spec_log_rmse_unit_invariant": float(np.mean(log_rmses)) if log_rmses else None,
        "rollout_slope": float(np.mean(slopes)) if slopes else None,
        "ref_slope": float(np.polyfit(np.log(KREF), np.log(refE[KREF] + 1e-30), 1)[0]),
    }
    if collect_diagnostics:
        result.update({
            "max_high_fraction": max_high_fraction,
            "numerator_clamp_activations": numerator_clamps,
            "denominator_clamp_activations": denominator_clamps,
            "n_internal_substeps": internal_substeps,
        })
    return result


def train_variant(name, constraint, D, train_cpu, train_logspec, scale, Estar, M, refE):
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    starts = np.arange(D.shape[1] - K)
    rng = np.random.default_rng(0)
    starts = starts[rng.permutation(len(starts))]
    net = PortHamiltonianRGNO3dEddy(
        N=N, nsub=4, kc=16.0, dt0=OPERATOR_DT, Estar=Estar
    ).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    classic_nu0 = float(0.267 * 1.4 ** -1.5)
    t0 = time.time()
    for epoch in range(EPOCHS):
        order = rng.permutation(len(starts))
        total = 0.0
        batches = 0
        for i in range(0, len(starts), 4):
            idx = starts[order[i:i + 4]]
            target_indices = torch.as_tensor(idx[:, None] + np.arange(1, K + 1)[None, :])
            h = train_cpu[idx].to(DEV)
            targets = train_cpu[target_indices].to(DEV)
            target_spectra = train_logspec[target_indices].to(DEV)
            opt.zero_grad()
            loss = 0.0
            for k in range(1, K + 1):
                h = checkpoint(net, h, use_reentrant=False)
                target = targets[:, k - 1]
                loss = loss + 0.3 * torch.nn.functional.mse_loss(
                    batch_log_spectrum(h, M), target_spectra[:, k - 1]
                )
                if k <= 2:
                    loss = loss + torch.nn.functional.mse_loss(h, target)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if constraint == "classical_lower_floor":
                with torch.no_grad():
                    net.log_nu0.clamp_(min=float(np.log(classic_nu0)))
                    net.log_Ccusp.clamp_(min=float(np.log(34.5)))
            total += float(loss.detach())
            batches += 1
        sch.step()
        if epoch % 5 == 0:
            print(
                f"{name} epoch={epoch} loss={total / max(batches, 1):.4f} "
                f"nu0={net.log_nu0.exp().item():.5f} Ccusp={net.log_Ccusp.exp().item():.3f}",
                flush=True,
            )
    checkpoint_dir = os.path.join(ROOT, "results", "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, f"{name}.pt")
    checkpoint_temporary = checkpoint_path + ".tmp"
    torch.save(net.state_dict(), checkpoint_temporary)
    os.replace(checkpoint_temporary, checkpoint_path)
    result = evaluate(net, D, scale, refE, collect_diagnostics=True)
    result.update({
        "learned_nu0": float(net.log_nu0.exp().detach()),
        "learned_Ccusp": float(net.log_Ccusp.exp().detach()),
        "constraint": constraint or "none",
        "epochs": EPOCHS,
        "pushforward_horizon": K,
        "n_training_windows": int(D.shape[1] - K),
        "checkpoint": os.path.relpath(checkpoint_path, ROOT),
        "elapsed_seconds": time.time() - t0,
    })
    print(name, result, flush=True)
    return result


def evaluate_classical_control(D, scale, Estar, ref_cal, ref_test):
    """Calibrate on trajectory 0 and report once on the disjoint trajectory 1."""
    scan = {}
    for nu0_scale in CLASSICAL_SCALES:
        net = PortHamiltonianRGNO3dEddy(
            N=N, nsub=4, kc=16.0, dt0=OPERATOR_DT, Estar=Estar
        ).to(DEV)
        with torch.no_grad():
            net.log_nu0.add_(float(np.log(nu0_scale)))
        cal = evaluate(
            net, D, scale, ref_cal, rollout_ics=CAL_ICS,
            one_step_trajectory=0, collect_diagnostics=True,
            rollout_steps=CLASSICAL_MATCHED_STEPS,
        )
        scan[f"nu0x{nu0_scale:g}"] = cal
        print(f"classical_cl nu0x{nu0_scale:g} CAL", cal, flush=True)

    eligible = [
        (key, value) for key, value in scan.items()
        if value["blowup_count"] == 0
        and value["numerator_clamp_activations"] == 0
        and value["denominator_clamp_activations"] == 0
        and value["specerr"] is not None
    ]
    if not eligible:
        raise RuntimeError("No finite safeguard-inactive classical CL calibration candidate")
    selected_key, selected_cal = min(
        eligible,
        key=lambda item: (
            abs(item[1]["rollout_slope"] - item[1]["ref_slope"]),
            item[1]["specerr"],
        ),
    )
    spectral_key, spectral_cal = min(eligible, key=lambda item: item[1]["specerr"])
    selected_scale = float(selected_key.removeprefix("nu0x"))
    net = PortHamiltonianRGNO3dEddy(
        N=N, nsub=4, kc=16.0, dt0=OPERATOR_DT, Estar=Estar
    ).to(DEV)
    with torch.no_grad():
        net.log_nu0.add_(float(np.log(selected_scale)))
    test = evaluate(
        net, D, scale, ref_test, rollout_ics=TEST_ICS,
        one_step_trajectory=1, collect_diagnostics=True,
        rollout_steps=CLASSICAL_MATCHED_STEPS,
    )
    stress_test_600 = evaluate(
        net, D, scale, ref_test, rollout_ics=TEST_ICS,
        one_step_trajectory=1, collect_diagnostics=True, rollout_steps=600,
    )
    spectral_scale = float(spectral_key.removeprefix("nu0x"))
    if spectral_key == selected_key:
        spectral_test = dict(test)
    else:
        spectral_net = PortHamiltonianRGNO3dEddy(
            N=N, nsub=4, kc=16.0, dt0=OPERATOR_DT, Estar=Estar
        ).to(DEV)
        with torch.no_grad():
            spectral_net.log_nu0.add_(float(np.log(spectral_scale)))
        spectral_test = evaluate(
            spectral_net, D, scale, ref_test, rollout_ics=TEST_ICS,
            one_step_trajectory=1, collect_diagnostics=True,
            rollout_steps=CLASSICAL_MATCHED_STEPS,
        )
    result = {
        "learned": False,
        "candidate_scales": CLASSICAL_SCALES,
        "selection_criterion": (
            "minimum absolute calibration inertial-range slope error among finite, "
            "safeguard-inactive candidates at the 13.5-time-unit matched horizon; "
            "calibration full-spectrum log-error breaks ties"
        ),
        "selected_nu0_scale": selected_scale,
        "selected_calibration": selected_cal,
        "calibration_scan": scan,
        "test": test,
        "stress_test_600": stress_test_600,
        "calibration_spectral_error_minimum": {
            "nu0_scale": spectral_scale,
            "calibration": spectral_cal,
            "test": spectral_test,
        },
    }
    print("classical_cl TEST", result, flush=True)
    return result


def add_fixed_control_unit_invariant_metric(conversion):
    """Convert the fixed-control normalized error using its shared reference norm."""
    path = os.path.join(ROOT, "results", "porthamiltonian.json")
    data = json.load(open(path))
    ph3d = data.get("ph3d", {})
    if ph3d.get("specerr") is not None:
        ph3d["spec_log_rmse_unit_invariant"] = ph3d["specerr"] * conversion
        save_json(path, data)


def add_learned_rollout_metadata(out):
    for key in ("learned_cl_free", "learned_cl_floor"):
        if key in out:
            out[key].setdefault("rollout_steps", 600)
            out[key].setdefault("physical_horizon", 600 * OPERATOR_DT)


def main():
    D = np.load(DATA, mmap_mode="r")
    scale = float(torch.tensor(np.asarray(D[0, :40])).std())
    train_sample = torch.tensor(np.asarray(D[0, ::8]), dtype=torch.float32) / scale
    Estar = float(
        torch.fft.rfftn(train_sample, dim=(2, 3, 4)).abs().square()
        .sum(dim=(1, 2, 3, 4)).mean() / N ** 3
    )
    ref_cal = np.mean([
        spectrum(torch.tensor(np.asarray(D[0, t]), dtype=torch.float32, device=DEV))
        for t in range(0, D.shape[1], 20)
    ], axis=0)
    ref_test = np.mean([
        spectrum(torch.tensor(np.asarray(D[1, t]), dtype=torch.float32, device=DEV))
        for t in range(0, D.shape[1], 20)
    ], axis=0)
    protocol = {
        "data": "turb3d_hermitian.npy",
        "normalization": "trajectory 0 frames 0:40 only",
        "training_trajectory": 0,
        "test_trajectory": 1,
        "test_ics": [list(x) for x in TEST_ICS],
        "rollout_steps": 600,
        "learned_control_rollout_steps": 600,
        "classical_matched_rollout_steps": CLASSICAL_MATCHED_STEPS,
        "classical_matched_physical_horizon": MATCHED_PHYSICAL_HORIZON,
        "classical_selected_stress_steps": 600,
        "spectrum": "full three-component kinetic energy",
        "training_seed": 0,
        "training_window_length": K,
        "n_training_windows": int(D.shape[1] - K),
        "dns_timestep": DNS_DT,
        "snapshot_stride": SNAPSHOT_STRIDE,
        "operator_step": OPERATOR_DT,
    }
    if "--classical-only" in sys.argv:
        out = json.load(open(OUT)) if os.path.exists(OUT) else {}
        out["protocol"] = protocol
        conversion = (
            np.linalg.norm(np.log(ref_test[KREF] + 1e-30)) / np.sqrt(len(KREF))
        )
        for key in ("learned_cl_free", "learned_cl_floor"):
            if key in out and out[key].get("specerr") is not None:
                out[key]["spec_log_rmse_unit_invariant"] = (
                    out[key]["specerr"] * conversion
                )
        add_learned_rollout_metadata(out)
        add_fixed_control_unit_invariant_metric(conversion)
        out["classical_cl"] = evaluate_classical_control(
            D, scale, Estar, ref_cal, ref_test
        )
        save_json(OUT, out)
        print(f"saved {OUT}")
        return
    train_cpu = torch.tensor(np.asarray(D[0]), dtype=torch.float32) / scale
    M, _ = bin_matrix(N, DEV, 3)
    with torch.no_grad():
        train_logspec = torch.cat([
            batch_log_spectrum(train_cpu[i:i + 16].to(DEV), M).cpu()
            for i in range(0, len(train_cpu), 16)
        ])
    if "--learned-free-only" in sys.argv:
        out = json.load(open(OUT)) if os.path.exists(OUT) else {}
        out.pop("learned_cl_ceiling", None)
        out["protocol"] = protocol
        out["learned_cl_free"] = train_variant(
            "learned_cl_free", None, D, train_cpu, train_logspec, scale, Estar, M,
            ref_test
        )
        conversion = np.linalg.norm(np.log(ref_test[KREF] + 1e-30)) / np.sqrt(len(KREF))
        if out["learned_cl_free"].get("specerr") is not None:
            out["learned_cl_free"]["spec_log_rmse_unit_invariant"] = (
                out["learned_cl_free"]["specerr"] * conversion
            )
        add_learned_rollout_metadata(out)
        save_json(OUT, out)
        print(f"saved {OUT}")
        return
    if "--learned-floor-only" in sys.argv:
        out = json.load(open(OUT))
        out.pop("learned_cl_ceiling", None)
        out["protocol"] = protocol
        out["learned_cl_floor"] = train_variant(
            "learned_cl_floor", "classical_lower_floor", D, train_cpu,
            train_logspec, scale, Estar, M, ref_test
        )
        conversion = np.linalg.norm(np.log(ref_test[KREF] + 1e-30)) / np.sqrt(len(KREF))
        if out["learned_cl_floor"].get("specerr") is not None:
            out["learned_cl_floor"]["spec_log_rmse_unit_invariant"] = (
                out["learned_cl_floor"]["specerr"] * conversion
            )
        add_learned_rollout_metadata(out)
        save_json(OUT, out)
        print(f"saved {OUT}")
        return
    out = {
        "protocol": protocol,
        "classical_cl": evaluate_classical_control(
            D, scale, Estar, ref_cal, ref_test
        ),
        "learned_cl_free": train_variant(
            "learned_cl_free", None, D, train_cpu, train_logspec, scale, Estar, M, ref_test
        ),
        "learned_cl_floor": train_variant(
            "learned_cl_floor", "classical_lower_floor", D, train_cpu,
            train_logspec, scale, Estar, M, ref_test
        ),
    }
    conversion = np.linalg.norm(np.log(ref_test[KREF] + 1e-30)) / np.sqrt(len(KREF))
    add_learned_rollout_metadata(out)
    save_json(OUT, out)
    add_fixed_control_unit_invariant_metric(conversion)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
