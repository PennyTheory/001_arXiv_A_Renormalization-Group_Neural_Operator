"""Modern 2-D baselines and locked 64 -> {64,128,256} evaluation.

The temporal split matches ``run_all.py``.  Every model trains only on 64^2 fields;
all resolutions use the same held-out DNS frames, normalization, failure rule,
physical rollout length, and spectral metrics.  TFNO is provided by neuraloperator
2.0.0.  FNO-PF implements pushforward/noise training for autoregressive stability.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from neuralop.models import TFNO
from rgno.models import NeuralOperator
from rgno.spectral import coarse_grain, energy_spectrum

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DATA = os.path.join(ROOT, "results", "data", "turb256.npy")
OUT = os.path.join(ROOT, "results", "modern_crossres.json")
DEV = "cuda"
TRAIN_RES = 64
RESOLUTIONS = (64, 128, 256)
SEEDS = (0, 1, 2)
TR_END = 480
VAL_BEG, VAL_END = 490, 560
TE_BEG, TE_END = 570, 640
IC_BEG = 650
IC_LIST = ((0, 650), (1, 660), (2, 670), (3, 680), (4, 690))
SCALE = None
BLOWUP_FACTOR = 3.0


class NeuralopAdapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = TFNO(
            n_modes=(20, 20), in_channels=1, out_channels=1,
            hidden_channels=32, n_layers=4, factorization="tucker", rank=0.15,
            positional_embedding=None, use_channel_mlp=True,
        )

    def forward(self, x):
        return self.model(x)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def make_model(kind, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if kind == "tfno":
        return NeuralopAdapter().to(DEV)
    architecture = "rgno" if kind == "rgno" else "fno"
    return NeuralOperator(
        kind=architecture, width=32, depth=4, modes=20, n_theta=4
    ).to(DEV)


def block(data, resolution, begin, end):
    indices = np.array([(s, t) for s in range(data.shape[0]) for t in range(begin, end)])
    x = torch.tensor(data[indices[:, 0], indices[:, 1]], dtype=torch.float32)
    y = torch.tensor(data[indices[:, 0], indices[:, 1] + 1], dtype=torch.float32)
    if resolution != 256:
        x = coarse_grain(x.to(DEV), resolution).cpu()
        y = coarse_grain(y.to(DEV), resolution).cpu()
    return x, y


def train_one_step(net, x, y, epochs, seed):
    generator = torch.Generator(device=DEV).manual_seed(seed)
    x, y = x.to(DEV) / SCALE, y.to(DEV) / SCALE
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=generator, device=DEV)
        for start in range(0, len(x), 32):
            index = order[start:start + 32]
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(net(x[index, None]), y[index, None])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
    return net


def pushforward_finetune(net, data, epochs, seed):
    """Two-step pushforward loss with perturbations on the no-gradient first step."""
    starts = np.array([(s, t) for s in range(data.shape[0]) for t in range(TR_END - 2)])
    generator = torch.Generator(device=DEV).manual_seed(1000 + seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for _ in range(epochs):
        order = torch.randperm(len(starts), generator=generator, device=DEV).cpu().numpy()
        for start in range(0, len(starts), 24):
            selected = starts[order[start:start + 24]]
            x = torch.tensor(data[selected[:, 0], selected[:, 1]], device=DEV)
            target = torch.tensor(data[selected[:, 0], selected[:, 1] + 2], device=DEV)
            x = coarse_grain(x, TRAIN_RES) / SCALE
            target = coarse_grain(target, TRAIN_RES) / SCALE
            with torch.no_grad():
                pushed = net(x[:, None]).squeeze(1)
                noise = 0.01 * torch.randn(
                    pushed.shape, generator=generator, device=DEV, dtype=pushed.dtype
                )
                pushed = pushed + noise
            optimizer.zero_grad(set_to_none=True)
            prediction = net(pushed[:, None]).squeeze(1)
            loss = F.mse_loss(prediction, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
    return net


@torch.no_grad()
def one_step_metrics(net, x, y, resolution):
    predictions = []
    batch = 64 if resolution <= 128 else 16
    for start in range(0, len(x), batch):
        predictions.append(net((x[start:start + batch].to(DEV) / SCALE)[:, None]).squeeze(1) * SCALE)
    prediction = torch.cat(predictions)
    target = y.to(DEV)
    relative = (
        torch.linalg.vector_norm((prediction - target).flatten(1), dim=1)
        / torch.linalg.vector_norm(target.flatten(1), dim=1)
    )
    ph = torch.fft.fft2(prediction)
    th = torch.fft.fft2(target)
    k = torch.fft.fftfreq(resolution, d=1.0 / resolution, device=DEV)
    kx, ky = torch.meshgrid(k, k, indexing="ij")
    # Modes outside the componentwise 64^2 training Nyquist square are genuinely
    # absent from every training sample.  Radial k>32 corner modes at 64^2 are not.
    high = (kx.abs() > TRAIN_RES / 2) | (ky.abs() > TRAIN_RES / 2)
    if high.any():
        high_relative = (
            torch.linalg.vector_norm((ph[..., high] - th[..., high]), dim=1)
            / torch.linalg.vector_norm(th[..., high], dim=1).clamp_min(1e-12)
        )
        high_value = float(high_relative.mean())
    else:
        high_value = None
    return {"relative_l2": float(relative.mean()), "unseen_high_k_relative_l2": high_value}


@torch.no_grad()
def rollout_metrics(net, data, resolution, steps):
    reference_fields = torch.tensor(
        data[:, IC_BEG::10].reshape(-1, 256, 256), device=DEV
    )
    if resolution != 256:
        reference_fields = coarse_grain(reference_fields, resolution)
    _, reference = energy_spectrum(reference_fields)
    reference = reference.cpu().numpy()
    kref = np.arange(6, min(28, resolution // 2 - 2))
    records = []
    for trajectory, frame in IC_LIST:
        field = torch.tensor(data[trajectory, frame], device=DEV)
        if resolution != 256:
            field = coarse_grain(field[None], resolution)[0]
        initial_max = float(field.abs().max())
        spectra = []
        finite = True
        first_passage = None
        for step in range(1, steps + 1):
            field = net((field / SCALE)[None, None]).squeeze() * SCALE
            maximum = float(field.abs().max())
            if not np.isfinite(maximum) or maximum >= BLOWUP_FACTOR * initial_max:
                finite = False
                first_passage = step
                break
            if step % 20 == 0:
                _, energy = energy_spectrum(field[None])
                spectra.append(energy.cpu().numpy())
        item = {"finite": finite, "first_passage": first_passage}
        if finite and spectra:
            model_spectrum = np.mean(spectra[len(spectra) // 2:], axis=0)
            delta = np.log(model_spectrum[kref] + 1e-30) - np.log(reference[kref] + 1e-30)
            item.update({
                "amplitude_ratio": float(field.abs().max() / initial_max),
                "slope": float(np.polyfit(np.log(kref), np.log(model_spectrum[kref] + 1e-30), 1)[0]),
                "spectral_log_rmse": float(np.sqrt(np.mean(np.square(delta)))),
            })
        records.append(item)
    survivors = [record for record in records if record["finite"]]
    def mean(name):
        values = [record[name] for record in survivors]
        return float(np.mean(values)) if values else None
    return {
        "n_rollouts": len(records),
        "blowup_count": len(records) - len(survivors),
        "amplitude_ratio_mean": mean("amplitude_ratio"),
        "slope_mean": mean("slope"),
        "spectral_log_rmse_mean": mean("spectral_log_rmse"),
        "per_initial_condition": records,
    }


def atomic_json(path, value):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
    os.replace(temporary, path)


def main(quick=False):
    global SCALE
    data = np.load(DATA, mmap_mode="r")
    SCALE = float(torch.tensor(np.asarray(data[:, :60])).std())
    train_x, train_y = block(data, TRAIN_RES, 0, TR_END)
    epochs = 4 if quick else 40
    pf_epochs = 2 if quick else 20
    rollout_steps = 60 if quick else 400
    seeds = SEEDS[:1] if quick else SEEDS
    output = {
        "protocol": {
            "train_resolution": TRAIN_RES,
            "test_resolutions": list(RESOLUTIONS),
            "train_pairs": int(len(train_x)),
            "temporal_split": {"train": [0, TR_END], "validation": [VAL_BEG, VAL_END], "test": [TE_BEG, TE_END], "rollout_ic_begin": IC_BEG},
            "seeds": list(seeds),
            "rollout_initial_conditions": [list(item) for item in IC_LIST],
            "rollout_steps": rollout_steps,
            "neuraloperator_version": "2.0.0",
            "tfno_tucker_rank": 0.15,
            "one_step_epochs": epochs,
            "pushforward_epochs": pf_epochs,
            "pushforward_noise_std_normalized": 0.01,
        },
        "models": {},
    }
    for kind in ("rgno", "tfno", "fno_pf"):
        output["models"][kind] = []
        for seed in seeds:
            started = time.time()
            net = make_model(kind, seed)
            net = train_one_step(net, train_x, train_y, epochs, seed)
            if kind == "fno_pf":
                net = pushforward_finetune(net, data, pf_epochs, seed)
            result = {"seed": seed, "params": net.n_params(), "resolutions": {}}
            for resolution in RESOLUTIONS:
                test_x, test_y = block(data, resolution, TE_BEG, TE_END)
                result["resolutions"][str(resolution)] = {
                    "one_step": one_step_metrics(net, test_x, test_y, resolution),
                    "rollout": rollout_metrics(net, data, resolution, rollout_steps),
                }
                del test_x, test_y
            result["elapsed_seconds"] = time.time() - started
            output["models"][kind].append(result)
            atomic_json(OUT, output)
            print(kind, seed, result, flush=True)
            del net
            torch.cuda.empty_cache()
    atomic_json(OUT, output)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
