"""Phase B — 3D turbulence: does RG-NO's stability carry to 3D?
Train the velocity operator u_t -> u_{t+dt} at 48^3 (Kolmogorov k^-5/3 flow),
roll out autoregressively, compare RG-NO vs FNO stability and spectral fidelity."""
import os, sys, json, time
import numpy as np, torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from rgno.models import NeuralOperator3d
from rgno.spectral import kinetic_energy_spectrum3d

DEV = "cuda"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
D = np.load(os.path.join(ROOT, "results", "data", "turb3d_hermitian.npy"))  # (S,T,3,48,48,48)
SCALE = float(torch.tensor(D[0, :40]).std())
ROLL = 600


def pairs():
    train_idx = np.array([(0, t) for t in range(D.shape[1] - 1)])
    test_idx = np.array([(1, t) for t in range(60)])
    def build(ix):
        X = torch.tensor(D[ix[:, 0], ix[:, 1]], dtype=torch.float32)
        Y = torch.tensor(D[ix[:, 0], ix[:, 1]+1], dtype=torch.float32)
        return X, Y
    return build(train_idx), build(test_idx)


def spectrum(u):
    _, E = kinetic_energy_spectrum3d(u)
    return E.cpu().numpy()


def train(kind, X, Y, epochs=40, bs=8):
    torch.manual_seed(0)
    if kind == "rgno":
        net = NeuralOperator3d(kind=kind, cin=3, width=48, depth=4, n_phi=16).to(DEV)
    else:
        net = NeuralOperator3d(kind=kind, cin=3, width=24, depth=4, modes=12).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    X, Y = X/SCALE, Y/SCALE
    for ep in range(epochs):
        p = torch.randperm(len(X))
        for i in range(0, len(X), bs):
            j = p[i:i+bs]
            xb, yb = X[j].to(DEV), Y[j].to(DEV)
            opt.zero_grad()
            torch.nn.functional.mse_loss(net(xb), yb).backward(); opt.step()
        sch.step()
    return net


@torch.no_grad()
def evaluate(net, X, Y):
    e = []
    for i in range(0, len(X), 16):
        p = net(X[i:i+16].to(DEV)/SCALE)*SCALE
        t = Y[i:i+16].to(DEV)
        e.append((torch.linalg.vector_norm((p-t).flatten(1), dim=1)/torch.linalg.vector_norm(t.flatten(1), dim=1)))
    return torch.cat(e).mean().item()


@torch.no_grad()
def rollout(net, ic, refE):
    u = ic.to(DEV).clone(); a0 = u.abs().max().item(); specs = []
    for s in range(ROLL):
        u = net((u/SCALE).unsqueeze(0)).squeeze(0)*SCALE
        amplitude = u.abs().max().item()
        if (not np.isfinite(amplitude)) or amplitude >= 3*a0:
            return dict(blow=1, amax=amplitude/a0, specerr=np.nan,
                        slope=np.nan, first_passage=s+1)
        if s > ROLL//2 and s % 15 == 0:
            specs.append(spectrum(u))
    amax = u.abs().max().item()
    kref = np.arange(3, 16)
    Em = np.mean(specs, 0)
    se = float(np.linalg.norm(np.log(Em[kref]+1e-30)-np.log(refE[kref]+1e-30))/np.linalg.norm(np.log(refE[kref]+1e-30)))
    slope = float(np.polyfit(np.log(kref), np.log(Em[kref]+1e-30), 1)[0])
    return dict(blow=0, amax=amax/a0, specerr=se, slope=slope,
                first_passage=None)


def main():
    (Xtr, Ytr), (Xte, Yte) = pairs()
    refE = np.mean([
        spectrum(torch.tensor(D[1, t], dtype=torch.float32, device=DEV))
        for t in range(0, D.shape[1], 20)
    ], axis=0)
    a, b = 3, 16
    ref_slope = np.polyfit(np.log(np.arange(a, b)), np.log(refE[a:b]+1e-30), 1)[0]
    print(f"scale={SCALE:.3f}  3D DNS spectrum slope[{a},{b}]={ref_slope:+.2f} (Kolmogorov -1.67)")
    out = {
        "ref_slope": float(ref_slope),
        "protocol": {
            "data": "turb3d_hermitian.npy",
            "normalization": "trajectory 0 frames 0:40 only",
            "training_trajectory": 0,
            "test_trajectory": 1,
            "one_step_test_frames": [0, 59],
            "rollout_steps": ROLL,
            "operator_step": 0.05,
            "spectrum": "full three-component kinetic energy",
            "blowup": "first non-finite value or amplitude >=3x initial",
        },
    }
    ics = [torch.tensor(D[1, t]) for t in (20, 70, 120, 170, 220)]
    for kind in ["rgno", "fno"]:
        t0 = time.time()
        net = train(kind, Xtr, Ytr)
        acc = evaluate(net, Xte, Yte)
        st = [rollout(net, ic, refE) for ic in ics]
        out[kind] = dict(params=net.n_params(), onestep=acc,
                         blowup=float(np.mean([x["blow"] for x in st])),
                         amp_ratio=float(np.median([x["amax"] for x in st])),
                         specerr=(float(np.nanmean([x["specerr"] for x in st]))
                                  if any(np.isfinite(x["specerr"]) for x in st) else None),
                         rollout_slope=(float(np.nanmean([x["slope"] for x in st]))
                                        if any(np.isfinite(x["slope"]) for x in st) else None),
                         first_passage_steps=[x["first_passage"] for x in st])
        r = out[kind]
        spec_text = f"{r['specerr']:.3f}" if r["specerr"] is not None else "undefined"
        print(f"{kind.upper():5s} p={r['params']:>10,} 1step={r['onestep']:.3f} "
              f"blowup={r['blowup']:.0%} ampRatio={r['amp_ratio']:.2f} "
              f"specErr={spec_text} [{time.time()-t0:.0f}s]")
    json.dump(out, open(os.path.join(ROOT, "results", "results3d.json"), "w"), indent=2)
    print("saved results/results3d.json")


if __name__ == "__main__":
    main()
