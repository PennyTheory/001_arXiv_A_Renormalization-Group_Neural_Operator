from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rgno.dns3d import NS3D  # noqa: E402

PROTOCOL_PATH = STUDY / "protocol.json"
SUBDIRS = ("data", "results", "logs", "checkpoints", "figures")


def ensure_layout() -> None:
    for name in SUBDIRS:
        (STUDY / name).mkdir(parents=True, exist_ok=True)


def load_protocol() -> dict[str, Any]:
    with PROTOCOL_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def protocol_hash() -> str:
    return hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()


def dns_implementation_hash() -> str:
    digest = hashlib.sha256()
    for path in (ROOT / "rgno" / "dns3d.py", Path(__file__).resolve()):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def file_sha256(path: Path, chunk_size: int = 64 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("The locked 256^3 protocol requires CUDA, but CUDA is unavailable")
    return torch.device("cuda")


def make_sim(protocol: dict[str, Any]) -> NS3D:
    dns = protocol["dns"]
    forcing = dns["forcing"]
    return NS3D(
        N=dns["N"],
        nu=dns["nu"],
        kf=forcing["kf"],
        dkf=forcing["dkf"],
        f_amp=forcing["amplitude"],
        device="cuda",
        dtype=torch.float64,
    )


def initial_state(sim: NS3D, seed: int) -> torch.Tensor:
    g = torch.Generator(device=sim.device).manual_seed(seed)
    physical = torch.randn(
        3, sim.N, sim.N, sim.N, generator=g, device=sim.device, dtype=sim.dtype
    )
    return sim._project(torch.fft.rfftn(physical, dim=(1, 2, 3)) * sim.ring)


def save_checkpoint(path: Path, uhat: torch.Tensor, metadata: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "protocol_sha256": protocol_hash(),
        "dns_implementation_sha256": dns_implementation_hash(),
        "metadata": metadata,
        "uhat": uhat.detach().to("cpu"),
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path, device: torch.device) -> tuple[torch.Tensor, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("protocol_sha256") != protocol_hash():
        raise RuntimeError(f"Protocol mismatch in checkpoint {path}")
    if payload.get("dns_implementation_sha256") != dns_implementation_hash():
        raise RuntimeError(f"DNS implementation mismatch in checkpoint {path}")
    return payload["uhat"].to(device), payload["metadata"]


def rfft_geometry(sim: NS3D) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shell = sim.kmag.round().long()
    weight = torch.full(
        (sim.N // 2 + 1,), 2.0, device=sim.device, dtype=sim.dtype
    )
    weight[0] = 1.0
    weight[-1] = 1.0
    componentwise_outside = (sim.K.abs() > sim.N / 3.0).any(dim=0)
    return shell, weight.view(1, 1, -1), componentwise_outside


def spectrum_from_rfft(
    uhat: torch.Tensor,
    n: int,
    shell: torch.Tensor,
    conjugate_weight: torch.Tensor,
) -> torch.Tensor:
    per_mode = 0.5 * uhat.abs().square().sum(0) / float(n**6)
    weighted = per_mode * conjugate_weight
    max_shell = int(math.ceil(math.sqrt(3.0) * n / 2.0)) + 1
    return torch.bincount(
        shell.reshape(-1), weights=weighted.reshape(-1), minlength=max_shell
    )[:max_shell]


def state_diagnostics(
    sim: NS3D,
    uhat: torch.Tensor,
    dt: float,
    high_tail_start: int,
    do_roundtrip: bool = False,
) -> dict[str, Any]:
    shell, weight, outside = rfft_geometry(sim)
    spectrum = spectrum_from_rfft(uhat, sim.N, shell, weight)
    energy_mode = 0.5 * uhat.abs().square().sum(0) * weight / float(sim.N**6)
    total_energy = energy_mode.sum()
    high_tail = spectrum[high_tail_start:].sum() / total_energy.clamp_min(1e-300)
    outside_fraction = energy_mode[outside].sum() / total_energy.clamp_min(1e-300)
    divergence = (sim.K * uhat).sum(0).abs()
    scale = sim.kmag * torch.sqrt(uhat.abs().square().sum(0))
    relative_divergence = divergence.max() / scale.max().clamp_min(1e-300)
    u = torch.fft.irfftn(uhat, s=(sim.N,) * 3, dim=(1, 2, 3))
    dx = 2.0 * math.pi / sim.N
    cfl = dt * u.abs().sum(0).max() / dx
    result: dict[str, Any] = {
        "finite": bool(torch.isfinite(uhat).all().item() and torch.isfinite(u).all().item()),
        "kinetic_energy": float(total_energy.item()),
        "high_tail_energy_fraction": float(high_tail.item()),
        "componentwise_dealias_outside_energy_fraction": float(outside_fraction.item()),
        "relative_divergence_max": float(relative_divergence.item()),
        "cfl_proxy": float(cfl.item()),
        "velocity_abs_max": float(u.abs().max().item()),
        "velocity_rms": float(torch.sqrt(u.square().mean()).item()),
        "spectrum": spectrum.detach().cpu().numpy(),
    }
    if do_roundtrip:
        reconstructed = torch.fft.rfftn(u, dim=(1, 2, 3))
        residual = (reconstructed - uhat).abs().max() / uhat.abs().max().clamp_min(1e-300)
        result["rfft_roundtrip_relative_max"] = float(residual.item())
    return result


def fitted_slope(spectrum: np.ndarray, inclusive_band: list[int] | tuple[int, int]) -> float:
    lo, hi = inclusive_band
    k = np.arange(lo, hi + 1, dtype=np.float64)
    values = np.asarray(spectrum[lo : hi + 1], dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        return float("nan")
    return float(np.polyfit(np.log(k), np.log(values), 1)[0])


def forced_linear_lawson_order_test() -> dict[str, Any]:
    lam, forcing, y0, final_time = -2.0, 0.7, 0.1, 1.0

    def exact(t: float) -> float:
        return math.exp(lam * t) * y0 + math.expm1(lam * t) / lam * forcing

    def integrate(nsteps: int) -> float:
        h = final_time / nsteps
        e = math.exp(lam * h)
        e2 = math.exp(lam * h / 2.0)
        y = y0
        for _ in range(nsteps):
            y = e * y + h * (e + 4.0 * e2 + 1.0) * forcing / 6.0
        return y

    nsteps = [4, 8, 16, 32]
    errors = [abs(integrate(n) - exact(final_time)) for n in nsteps]
    orders = [math.log(errors[i] / errors[i + 1], 2.0) for i in range(3)]
    return {
        "problem": "y'=lambda*y+F with exact solution",
        "lambda": lam,
        "forcing": forcing,
        "nsteps": nsteps,
        "errors": errors,
        "observed_orders": orders,
        "minimum_observed_order": min(orders),
    }


def gpu_info() -> dict[str, Any]:
    props = torch.cuda.get_device_properties(0)
    return {
        "name": props.name,
        "total_memory_bytes": props.total_memory,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
