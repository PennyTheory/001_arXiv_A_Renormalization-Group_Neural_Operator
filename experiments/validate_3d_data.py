"""Validate the two authoritative 3-D data sets before any model run."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from rgno.spectral import kinetic_energy_spectrum3d


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
OUT = os.path.join(ROOT, "results", "data_validation.json")
SPECS = {
    "turb3d_hermitian.npy": {
        "shape": (2, 260, 3, 48, 48, 48), "sample_stride": 20,
        "fit_band": (3, 16),
    },
    "turb3d_128_hermitian.npy": {
        "shape": (2, 150, 3, 128, 128, 128), "sample_stride": 12,
        "fit_band": (4, 30),
    },
}


def divergence_ratio(field):
    n = field.shape[-1]
    uhat = np.fft.rfftn(np.asarray(field, dtype=np.float32), axes=(-3, -2, -1))
    k = np.fft.fftfreq(n, d=1.0 / n)
    kr = np.fft.rfftfreq(n, d=1.0 / n)
    kx, ky, kz = np.meshgrid(k, k, kr, indexing="ij")
    k2 = kx * kx + ky * ky + kz * kz
    div = kx * uhat[0] + ky * uhat[1] + kz * uhat[2]
    denominator = np.sqrt(np.sum(k2 * np.sum(np.abs(uhat) ** 2, axis=0)))
    return float(np.linalg.norm(div.ravel()) / denominator)


def validate_file(name, spec):
    path = os.path.join(ROOT, "results", "data", name)
    data = np.load(path, mmap_mode="r")
    if tuple(data.shape) != spec["shape"] or data.dtype != np.float32:
        raise AssertionError((name, data.shape, data.dtype))
    finite = bool(np.isfinite(data).all())
    if not finite:
        raise AssertionError(f"non-finite values in {name}")

    sample_times = (0, data.shape[1] // 2, data.shape[1] - 1)
    divergence = [
        divergence_ratio(data[trajectory, time_index])
        for trajectory in range(2) for time_index in sample_times
    ]
    if max(divergence) >= 5e-6:
        raise AssertionError((name, "divergence", divergence))

    lo, hi = spec["fit_band"]
    band = np.arange(lo, hi)
    slopes = []
    for trajectory in range(2):
        spectra = []
        for time_index in range(0, data.shape[1], spec["sample_stride"]):
            field = torch.tensor(np.asarray(data[trajectory, time_index]),
                                 dtype=torch.float32)
            _, energy = kinetic_energy_spectrum3d(field)
            spectra.append(energy.numpy())
        mean_energy = np.mean(spectra, axis=0)
        if not np.all(mean_energy[band] > 0):
            raise AssertionError((name, "non-positive fitted-band energy"))
        slope = float(np.polyfit(np.log(band), np.log(mean_energy[band]), 1)[0])
        slopes.append(slope)
    if any(abs(slope + 5.0 / 3.0) >= 0.3 for slope in slopes):
        raise AssertionError((name, "slope", slopes))

    return {
        "shape": list(data.shape),
        "dtype": str(data.dtype),
        "all_finite": finite,
        "divergence_relative_values": divergence,
        "divergence_relative_max": max(divergence),
        "fit_band": [lo, hi - 1],
        "trajectory_slopes": slopes,
        "spectrum_definition": "full three-component kinetic energy",
    }


def main():
    result = {name: validate_file(name, spec) for name, spec in SPECS.items()}
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
