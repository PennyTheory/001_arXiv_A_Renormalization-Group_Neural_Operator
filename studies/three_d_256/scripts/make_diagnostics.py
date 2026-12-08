from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import STUDY, load_protocol


def main() -> None:
    protocol = load_protocol()
    generation = json.loads(
        (STUDY / "results" / "dns_generation_summary.json").read_text(encoding="utf-8")
    )
    closure = json.loads(
        (STUDY / "results" / "closure_results.json").read_text(encoding="utf-8")
    )
    spectra = np.load(STUDY / "data" / "streaming_spectra.npy", mmap_mode="r")
    metrics = np.load(STUDY / "data" / "streaming_frame_metrics.npy", mmap_mode="r")
    out = STUDY / "figures"
    out.mkdir(parents=True, exist_ok=True)

    colors = ["#176B87", "#B03A2E"]
    ref_stride = int(protocol["spectral_diagnostics"]["reference_frame_stride"])
    scale = float(generation["normalization_scale_first_20_frames_trajectory_0"])
    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    references = []
    for trajectory in range(2):
        reference = np.mean(spectra[trajectory, ::ref_stride], axis=0) / scale**2
        references.append(reference)
        k = np.arange(1, min(120, len(reference)))
        ax.loglog(k, reference[k], color=colors[trajectory], linewidth=1.8,
                  label=f"trajectory {trajectory}")
    anchor_k = 8
    anchor = float(np.mean([ref[anchor_k] for ref in references]))
    guide_k = np.arange(4, 64)
    guide = anchor * (guide_k / anchor_k) ** (-5.0 / 3.0)
    ax.loglog(guide_k, guide, color="#333333", linestyle="--", linewidth=1.2,
              label=r"$k^{-5/3}$ guide")
    ax.axvspan(4, 29, color="#7F8C8D", alpha=0.12, label="locked fit band")
    ax.axvline(64, color="#555555", linestyle=":", linewidth=1.0)
    ax.axvline(85, color="#111111", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Wavenumber k")
    ax.set_ylabel("Normalized kinetic-energy spectrum")
    ax.set_title("256^3 DNS reference spectra")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / "dns_reference_spectra.png", dpi=220)
    fig.savefig(out / "dns_reference_spectra.pdf")
    plt.close(fig)

    candidates = closure["calibration_candidates"]
    x = np.array([item["nu0_scale"] for item in candidates], dtype=float)
    slopes = np.array([
        np.nan if item["calibration"]["rollout_slope"] is None
        else item["calibration"]["rollout_slope"] for item in candidates
    ])
    rmses = np.array([
        np.nan if item["calibration"]["unit_invariant_log_rmse"] is None
        else item["calibration"]["unit_invariant_log_rmse"] for item in candidates
    ])
    eligible = np.array([
        item["calibration"]["nonfinite_count"] == 0
        and item["calibration"]["clamp_activations"] == 0
        for item in candidates
    ])
    order = np.argsort(x)
    x, slopes, rmses, eligible = x[order], slopes[order], rmses[order], eligible[order]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 7.0), sharex=True, constrained_layout=True)
    axes[0].semilogx(x[eligible], slopes[eligible], "o-", color="#176B87", label="eligible")
    axes[0].semilogx(x[~eligible], slopes[~eligible], "x", color="#B03A2E",
                     markersize=8, label="non-finite or safeguarded")
    axes[0].axhline(closure["reference_slope_calibration"], color="#222222",
                    linestyle="--", label="calibration DNS")
    axes[0].axvline(closure["selected_nu0_scale"], color="#1E8449", linestyle=":",
                    label="selected")
    axes[0].set_ylabel("Rollout slope")
    axes[0].grid(True, which="both", alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].loglog(x[eligible], rmses[eligible], "o-", color="#7D3C98")
    axes[1].semilogx(x[~eligible], np.full((~eligible).sum(), 0.02), "x",
                     color="#B03A2E", markersize=8)
    axes[1].axvline(closure["selected_nu0_scale"], color="#1E8449", linestyle=":")
    axes[1].set_xlabel("Chollet-Lesieur nu0 scale")
    axes[1].set_ylabel("Unit-invariant log-RMSE")
    axes[1].grid(True, which="both", alpha=0.2)
    fig.suptitle("256^3 calibration-only closure scan")
    fig.savefig(out / "closure_calibration_scan.png", dpi=220)
    fig.savefig(out / "closure_calibration_scan.pdf")
    plt.close(fig)

    metric_names = generation["metric_names"]
    time = (np.arange(metrics.shape[1]) + 1) * protocol["closure"]["operator_timestep"]
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 8.0), sharex=True, constrained_layout=True)
    for trajectory in range(2):
        axes[0].plot(time, metrics[trajectory, :, metric_names.index("kinetic_energy")],
                     color=colors[trajectory], label=f"trajectory {trajectory}")
        axes[1].plot(time, metrics[trajectory, :, metric_names.index("high_tail_energy_fraction")],
                     color=colors[trajectory])
        axes[2].plot(time, metrics[trajectory, :, metric_names.index("cfl_proxy")],
                     color=colors[trajectory])
    axes[0].set_ylabel("Kinetic energy")
    axes[1].set_ylabel("High-tail fraction")
    axes[2].set_ylabel("CFL proxy")
    axes[2].set_xlabel("Post-spinup physical time")
    axes[2].axhline(protocol["pilot"]["acceptance"]["maximum_cfl_proxy"],
                    color="#222222", linestyle="--", linewidth=1.0)
    axes[0].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(True, alpha=0.2)
    fig.suptitle("256^3 streaming DNS diagnostics")
    fig.savefig(out / "dns_streaming_diagnostics.png", dpi=220)
    fig.savefig(out / "dns_streaming_diagnostics.pdf")
    plt.close(fig)

    print(f"Wrote diagnostic figures to {out}")


if __name__ == "__main__":
    main()

