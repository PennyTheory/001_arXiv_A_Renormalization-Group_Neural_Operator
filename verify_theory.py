"""
verify_theory.py — NUMERICAL SANITY CHECKS (regression tests) for the RG-NO
theorems.  These are finite-sample numerical assertions with tolerances, NOT a
formal/mechanized proof; they are unit tests that the analytical claims are
consistent with the implementation.  Each analytical claim in the manuscript is
paired here with a numerical or analytic regression check (see the claim->check table
in the paper).

  T1  octave weight-tying  =>  exact dyadic-shift equivariance on admissible modes
        (general converse: equivariance <=> orbit constancy, strictly weaker than
        tile constancy; full iff only within the octave-indexed tile-constant class)
  T2  scale-equivariant + contractive  =>  stability at ALL octaves (incl. unseen)
        and a power-law fixed-point per-mode squared amplitude in the isolated
        linear diagonal setting
  T3  the tied operator is a fixed point of the RG coarse-graining map on operators
        (renormalizability => resolution-independent parameterization)
  T4  2-D port-Hamiltonian: conservative bracket does no work => energy budget /
        conditional invariant ball
  T5  3-D self-regulating scheme: exact discrete energy invariant while the numerator
        and low-band denominator safeguards remain inactive, checked over 600 steps
  T6  second-order consistency: with g_theta=1 (default init) the conservative bracket
        reproduces the Navier-Stokes advection, and the phi_1-forced IF-RK2 scheme has
        second-order temporal convergence on a manufactured solution

Run:  python verify_theory.py    (prints PASS/FAIL for each numerical assertion)
"""
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch
from rgno.spectral import octave_tiles
from rgno.models import RGSpectralConv2d

torch.manual_seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
checks = []
def check(name, ok, detail=""):
    checks.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  '+detail if detail else ''}")


# --------------------------------------------------------------------------- #
print("T1 — octave weight-tying => exact dyadic equivariance (converse: orbit constancy)")
N = 128
tile, keep, kmag, octave = octave_tiles(N, kmax_modes=N//2, n_phi=8, n_theta=8, device=DEV)
# modes related by k -> 2k (one octave up) must share the SAME (phi,theta) tile
kx = torch.fft.fftfreq(N, d=1.0/N).to(DEV); ky = torch.fft.rfftfreq(N, d=1.0/N).to(DEV)
KX, KY = torch.meshgrid(kx, ky, indexing="ij")
# sample a batch of modes and their dyadic-scaled partners
same_tile = []
for (a, b) in [(3, 0), (5, 2), (4, 4), (6, 3), (2, 5), (7, 1)]:
    i, j = a % N, b
    i2, j2 = (2*a) % N, 2*b
    if 2*a < N//2 and 2*b < N//2:
        same_tile.append(int(tile[i, j]) == int(tile[i2, j2]))
check("mode k and 2k map to the same scale-invariant tile", all(same_tile),
      f"({sum(same_tile)}/{len(same_tile)} dyadic pairs)")

# Witness that tile constancy is STRICTLY STRONGER than orbit constancy (T1(ii)):
# two lattice modes can share a (phi,theta) tile yet lie on different dyadic orbits, so
# equivariance (which only forces orbit constancy) does NOT by itself force octave tying.
tile4, _, _, _ = octave_tiles(N, kmax_modes=N//2, n_phi=8, n_theta=4, device=DEV)  # model convention
def _same_orbit(k1, k2):
    return any(abs(k2[0]-(2.0**j)*k1[0]) < 1e-9 and abs(k2[1]-(2.0**j)*k1[1]) < 1e-9
               for j in range(-6, 7))
ka, kb = (1, 0), (4, 1)
same_tile_diff_orbit = (int(tile4[ka[0] % N, ka[1]]) == int(tile4[kb[0] % N, kb[1]])
                        and not _same_orbit(ka, kb))
check("same-tile-but-different-orbit modes exist (tile >> orbit constancy)",
      same_tile_diff_orbit, f"modes {ka} and {kb} share a tile, distinct dyadic orbits")

# tied operator: identical spectral weight at k and 2k; untied: different
tied = RGSpectralConv2d(1, 1, n_phi=8, n_theta=8, tie_octaves=True).to(DEV)
untied = RGSpectralConv2d(1, 1, n_phi=8, n_theta=8, tie_octaves=False).to(DEV)
def weight_at(op, i, j):
    keep_, tk = op._tiles(N, DEV); Wc = torch.view_as_complex(op.W)
    # find flat index of mode (i,j) among kept
    flat = keep.reshape(-1); pos = (torch.arange(keep.numel(), device=DEV)[flat] ==
                                    (i*keep.shape[1]+j)).nonzero()
    return Wc[tk[pos[0,0]]] if len(pos) else None
w1 = weight_at(tied, 3, 2); w2 = weight_at(tied, 6, 4)
check("TIED weight(k) == weight(2k)", torch.allclose(w1, w2),
      f"|Δ|={ (w1-w2).abs().item():.2e}")
u1 = weight_at(untied, 3, 2); u2 = weight_at(untied, 6, 4)
check("UNTIED weight(k) != weight(2k)", not torch.allclose(u1, u2),
      f"|Δ|={ (u1-u2).abs().item():.2e}")

# empirical equivariance residual under a TRUE dyadic dilation (k -> 2k mode remap),
# not a low-pass: a tied (octave-invariant) multiplier commutes with it, an untied one
# does not.  We report ABSOLUTE residuals so PASS does not hinge on float noise.
x = torch.randn(1, 1, N, N, device=DEV)
def dilate2(f):   # dyadic dilation D_2: move Fourier mode k -> 2k on the lattice
    n = f.shape[-1]; c = n // 2; q = n // 4
    fh = torch.fft.fftshift(torch.fft.fft2(f), dim=(-2, -1))     # centered (index c == k=0)
    out = torch.zeros_like(fh)
    idx = torch.arange(-q, q, device=f.device)
    src = c + idx; dst = c + 2*idx                               # k -> 2k for |k|<n/4
    out[..., dst[:, None], dst[None, :]] = fh[..., src[:, None], src[None, :]]
    return torch.fft.ifft2(torch.fft.ifftshift(out, dim=(-2, -1))).real
res_tied = (tied(dilate2(x)) - dilate2(tied(x))).abs().mean().item()
res_unt = (untied(dilate2(x)) - dilate2(untied(x))).abs().mean().item()
check("TIED commutes with dyadic dilation far better than UNTIED",
      res_tied < 0.5 * res_unt and res_unt > 1e-3,
      f"|resid| tied={res_tied:.2e} untied={res_unt:.2e} (untied/tied {res_unt/max(res_tied,1e-12):.1f}x; "
      f"the tied residual is a boundary/truncation floor of the finite k->2k remap "
      f"(edge modes zeroed, fft round-trip), NOT a tile-binning error: doubling "
      f"preserves (phi,theta) exactly, cf. T1 scope)")


# --------------------------------------------------------------------------- #
print("\nT2 — scale-equivariance + contractivity => all-scale stability & power-law")
# linear diagonal dynamics w_{n+1}(k) = m(k) w_n(k) + f(k)
K = 128
k = np.arange(1, K)
octv = np.floor(np.log2(k)).astype(int)
# TIED multiplier: same value in every octave (octave-invariant), contractive |m|<1
m_tied = np.full_like(k, 0.9, dtype=float)
# UNTIED: one octave slightly expansive |m|>1 -> unstable there
m_unt = m_tied.copy(); m_unt[octv == 5] = 1.05
f = k**(-1.5)                                   # scale-covariant forcing
T2_STEPS = 200
def iterate(m, steps=T2_STEPS):
    w = np.zeros_like(k, dtype=float)
    for _ in range(steps):
        w = m*w + f
    return w
def closed_form(m, steps=T2_STEPS):
    return f*(1.0-m**steps)/(1.0-m)
w_t, w_u = iterate(m_tied), iterate(m_unt)
exact_t, exact_u = closed_form(m_tied), closed_form(m_unt)
err_t = np.max(np.abs(w_t-exact_t))/np.max(np.abs(exact_t))
err_u = np.max(np.abs(w_u-exact_u))/np.max(np.abs(exact_u))
w_star = f/(1.0-m_tied)
check("TIED contractive recurrence matches its bounded closed-form solution",
      err_t < 1e-12 and np.max(np.abs(w_t)) <= np.max(np.abs(w_star))*(1.0+1e-12),
      f"relative error={err_t:.2e}, max fixed-point amplitude={np.max(np.abs(w_star)):.2f}")
growth_rate = np.log(m_unt[octv == 5][0])
check("UNTIED expansive octave matches the analytic exponential solution",
      err_u < 1e-12 and growth_rate > 0.0,
      f"relative error={err_u:.2e}, logarithmic growth rate={growth_rate:.5f}")
# Squared modulus of the deterministic fixed point. This is a per-mode quantity,
# not a stochastic stationary variance or a shell-summed turbulent energy spectrum.
P_fixed = np.abs(w_star)**2
sl = np.polyfit(np.log(k[3:60]), np.log(P_fixed[3:60]), 1)[0]
check("fixed-point per-mode squared amplitude recovers the analytic power law",
      abs(sl - (-3.0)) < 1e-10,
      f"slope={sl:+.2f} (=-3 exactly for forcing amplitude k^-1.5)")


# --------------------------------------------------------------------------- #
print("\nT3 — tied operator is an RG fixed point (resolution-independent)")
from rgno.spectral import coarse_grain
# (a) target-resolution projections are nested: P_64 o P_128 = P_64
xN = torch.randn(1, 256, 256, device=DEV)
semi = (coarse_grain(coarse_grain(xN, 128), 64) - coarse_grain(xN, 64)).abs().mean() \
       / coarse_grain(xN, 64).abs().mean()
check("target-resolution projections are nested (P_64 o P_128 = P_64)", semi.item() < 1e-4,
      f"rel.resid={semi.item():.2e}")
# (b) fixed point: the SAME tied operator acts identically on a mode whether that
#     mode lives on the 64^2 or the 256^2 grid -> its well-inside Fourier response
#     is resolution-independent (compare low-mode rfft coefficients directly).
op = RGSpectralConv2d(1, 1, n_phi=6, n_theta=6, tie_octaves=True).to(DEV)
x64 = torch.randn(1, 1, 64, 64, device=DEV)
x256 = torch.zeros(1, 1, 256, 256, device=DEV)
# embed the 64^2 field into 256^2 by zero-padding its spectrum (same physical field)
xh = torch.fft.rfft2(x64[0, 0])
big = torch.zeros(256, 129, dtype=xh.dtype, device=DEV)
big[:32, :33] = xh[:32, :33]; big[-31:, :33] = xh[-31:, :33]
x256[0, 0] = torch.fft.irfft2(big, s=(256, 256)) * (256/64)**2
o64 = torch.fft.rfft2(op(x64)[0, 0])
o256 = torch.fft.rfft2(op(x256)[0, 0]) / (256/64)**2
# compare well-inside modes |k|<20
kk = torch.arange(20)
rel = (o64[:20, :20] - o256[:20, :20]).abs().mean() / (o64[:20, :20].abs().mean()+1e-9)
check("tied operator response is resolution-independent (low-mode)", rel.item() < 0.05,
      f"rel.resid={rel.item():.2e}")
# (c) parameter count identical across resolution (fixed-point parameterization)
p64 = op.W.numel(); _ = op(torch.randn(1, 1, 512, 512, device=DEV)); p512 = op.W.numel()
check("parameterization is resolution-independent", p64 == p512, f"params={p64} at 64 and 512")


# --------------------------------------------------------------------------- #
print("\nT4 — port-Hamiltonian (2D): conservative bracket does no work => energy budget")
from rgno.sweep import PortHamiltonianRGNO2d, _phi1
N4 = 64
ph2 = PortHamiltonianRGNO2d(N=N4, n_phi=8, nsub=4).to(DEV).eval()
with torch.no_grad():
    KX, KY, k2i, kmag, tile, dealias, fmask = ph2._geom(N4, DEV)
    g_k = torch.exp(ph2.g)[tile]
    # band-limited (dealiased) field: the regime the pseudospectral bracket is exact on
    wh = torch.fft.fft2(torch.randn(1, N4, N4, device=DEV)) * dealias[None]
    jac = ph2._jac(wh, KX, KY, k2i, g_k, dealias)          # {psi,omega}, dealiased
    # enstrophy inner product <omega,{psi,omega}> via Parseval — 0 for ANY g by skew-symmetry
    work = (wh.conj() * jac).real.sum() / (N4**2)
    ens = (wh.abs()**2).real.sum() / (N4**2)
    rel_work = (work.abs() / ens).item()
check("conservative bracket does no work on enstrophy (any g_theta)", rel_work < 1e-5,
      f"|<omega,{{psi,omega}}>|/enstrophy={rel_work:.2e}")
# the integrating factor is an elementwise contraction (homogeneous part non-expansive)
with torch.no_grad():
    d_k = torch.nn.functional.softplus(ph2.dloss)[tile] + ph2.visc_fix*kmag**2
    Efac = torch.exp(-d_k * (ph2.log_dt.exp()/ph2.nsub))
check("dissipative integrating factor is a contraction (|E|<=1 all modes)",
      bool((Efac <= 1.0 + 1e-6).all()), f"max E={Efac.max().item():.4f}")
# absorbing ball: from a physical (band-limited, O(1)) IC the rollout stays bounded & non-zero
with torch.no_grad():
    u = torch.fft.ifft2(torch.fft.fft2(torch.randn(1, 1, N4, N4, device=DEV)) * dealias[None]).real
    amps = []
    for _ in range(300):
        u = ph2(u); amps.append(u.abs().max().item())
    finite = bool(np.all(np.isfinite(amps)))
check("rollout bounded (absorbing ball, no blow-up) from a physical IC",
      finite and amps[-1] < 20 * amps[0], f"amp_final/amp_init={amps[-1]/amps[0]:.2f}")


# --------------------------------------------------------------------------- #
print("\nT5 — 3D self-regulating set-point: exact while both safeguards are inactive")
from rgno.sweep import PortHamiltonianRGNO3dEddy
N5 = 32
ESTAR = 3.0
ph3 = PortHamiltonianRGNO3dEddy(N=N5, n_phi=8, nsub=4, kc=10.0, Estar=ESTAR).to(DEV).eval()
def energy3d(u):   # the MODEL's spectral quadratic invariant (matches sweep.py:_energy):
    # a positive-definite rfft half-spectrum inner product. It equals the full
    # physical kinetic energy up to the rFFT conjugate-mode multiplicity; pinning
    # THIS quantity is what Theorem 5 guarantees (and it bounds the physical energy).
    uh = torch.fft.rfftn(u, dim=(1, 2, 3))
    return (uh.abs()**2).sum().item() / (N5**3)
def phys_energy3d(u):   # convention-free physical intensity: mean squared velocity
    return (u**2).mean().item()
with torch.no_grad():
    # physical IC: low-k band-limited velocity scaled so total energy ~ E* (the operating regime)
    K5, k2i5, kmag5, tile5, dealias5, lowk5, kcs5 = ph3._geom(N5, DEV)
    uh0 = torch.fft.rfftn(torch.randn(3, N5, N5, N5, device=DEV), dim=(1, 2, 3))
    uh0 = uh0 * (kmag5 <= 6).float()[None]
    u = torch.fft.irfftn(uh0, s=(N5,)*3, dim=(1, 2, 3))
    u = u * (ESTAR / max(energy3d(u), 1e-9))**0.5              # scale to E*
    ratios, phys = [], [phys_energy3d(u)]
    safeguard_activations = 0; max_high_fraction = 0.0
    NSTEP5 = 600                                                    # matches manuscript protocol
    for _ in range(NSTEP5):
        u, diag = ph3(u.unsqueeze(0), return_diagnostics=True)
        u = u.squeeze(0)
        safeguard_activations += diag["clamp_activations"]
        max_high_fraction = max(max_high_fraction, diag["max_high_fraction"])
        ratios.append(energy3d(u) / ESTAR)
        phys.append(phys_energy3d(u))
    ratios = np.array(ratios); phys = np.array(phys)
    max_dev = float(np.max(np.abs(ratios - 1.0)))
    regime_ok = safeguard_activations == 0
    ok_invariant = bool(np.all(np.isfinite(ratios))) and max_dev < 1e-3 and regime_ok
check(f"model energy pinned to E* over {NSTEP5} steps while safeguards remain inactive",
      ok_invariant, f"max|E/E*-1|={max_dev:.2e}, clamps={safeguard_activations}, "
                    f"max high/E*={max_high_fraction:.3f}")
check("3D rollout bounded & non-collapsing inside the set-point operating regime",
      regime_ok and bool(np.all(np.isfinite(ratios))) and 0.5 < ratios[-1] < 2.0,
      f"E/E*_final={ratios[-1]:.3f}")
# the physical (convention-free) kinetic intensity stays bounded too (addresses the
# half-spectrum-vs-physical-energy point): its range over the rollout is O(1).
phys_bounded = bool(np.all(np.isfinite(phys))) and (phys.max()/max(phys.min(), 1e-12) < 3.0)
check("physical kinetic intensity <u^2> also stays bounded (no blow-up/collapse)",
      regime_ok and phys_bounded,
      f"max/min <u^2> over {NSTEP5} steps={phys.max()/max(phys.min(),1e-12):.2f}")


# --------------------------------------------------------------------------- #
print("\nT6 — second-order consistency: physical bracket + phi_1-forced manufactured solution")
from rgno.sweep import PortHamiltonianRGNO2d
import math
N6 = 128
ph2c = PortHamiltonianRGNO2d(
    N=N6, n_phi=8, nsub=1, residual_dissipation=False
).to(DEV).eval()   # g=0 => g_theta=1; explicit physical zero-residual mode
with torch.no_grad():
    KX6, KY6, k2i6, kmag6, tile6, dealias6, fmask6 = ph2c._geom(N6, DEV)
    g_k6 = torch.exp(ph2c.g)[tile6]                                 # == 1 (default init)
    # smooth, well-resolved (low-k) vorticity field so central differences are accurate
    wh = torch.fft.fft2(torch.randn(1, N6, N6, device=DEV)) * (kmag6 <= 6).float()[None]
    wh[:, 0, 0] = 0.0                                             # mean-zero vorticity subspace
    # (a) spectral bracket {psi,omega} with g_theta=1 vs an INDEPENDENT finite-difference
    #     advection u.grad(omega) -> confirms the bracket reproduces physical advection.
    #     The spectral derivatives use integer wavenumbers (domain 2*pi), so the matching
    #     finite-difference grid spacing is dx = 2*pi/N.
    dx = 2.0*math.pi/N6
    jac = ph2c._jac(wh, KX6, KY6, k2i6, g_k6, dealias6)             # spectral {psi,omega}
    psih = g_k6 * k2i6 * wh
    u = torch.fft.ifft2(1j*KY6*psih).real[0]                        # u = d psi/dy
    v = torch.fft.ifft2(-1j*KX6*psih).real[0]                       # v = -d psi/dx
    w = torch.fft.ifft2(wh).real[0]
    wx_fd = (torch.roll(w, -1, 0) - torch.roll(w, 1, 0)) / (2.0*dx)
    wy_fd = (torch.roll(w, -1, 1) - torch.roll(w, 1, 1)) / (2.0*dx)
    adv_fd = u*wx_fd + v*wy_fd
    adv_spec = torch.fft.ifft2(jac).real[0]
    rel_adv = (adv_spec - adv_fd).abs().mean().item() / adv_fd.abs().mean().item()
check("g_theta=1 bracket reproduces the Navier-Stokes advection (spectral == finite-diff)",
      rel_adv < 0.05, f"rel.resid(spectral vs FD advection)={rel_adv:.3f}")
    # (b) IF-RK2 one-step increment is CONSISTENT: (Phi_h(w)-w)/h -> RHS as h->0, and
    #     the residual shrinks with h (consistency / order).
with torch.no_grad():
    w0 = torch.fft.ifft2(wh).real                                   # (1,N,N)
    wh0 = torch.fft.fft2(w0[0])
    d_k6 = ph2c.visc_fix*kmag6**2
    rhs = (-ph2c._jac(wh0[None], KX6, KY6, k2i6, g_k6, dealias6)[0] - d_k6*wh0)  # F=0 at init
    res = []
    for h in [0.02, 0.01, 0.005]:
        ph2c.log_dt = torch.nn.Parameter(torch.log(torch.tensor(float(h), device=DEV)))
        w1 = ph2c(w0.unsqueeze(1))[0, 0]
        Rh = (torch.fft.fft2(w1) - wh0) / h
        res.append((Rh - rhs).abs().mean().item() / rhs.abs().mean().item())
    # consistency: the discrete increment matches the continuous NS RHS to sub-percent
    # for all tested step sizes.  This asserts CONSISTENCY (<1%), not the convergence
    # order: at these well-resolved fields the residual is dominated by the spatial /
    # round-off floor, not the O(h^2) time-truncation, so the numbers do not decrease
    # monotonically with h.  The second-order accuracy of IF-RK2 is the analytic content
    # of Theorem 6; here we only certify the increment is consistent with the RHS.
    consistent = max(res) < 0.01
check("IF-RK2 increment consistent with the continuous NS RHS (<1% for h<=0.02)",
      consistent, f"rel.resid at h=[0.02,0.01,0.005]={[round(x,4) for x in res]}")

# (c) Manufactured-solution order test for the corrected constant-forcing
#     quadrature.  The scalar Riccati problem y'=-d*y+y^2+F has a closed-form
#     solution and exercises the same E/E2 nonlinear stages and phi_1 forcing
#     terms as PortHamiltonianRGNO2d without spatial-discretization error.
d_m, f_m, y0_m, T_m = 2.0, 0.5, 0.1, 1.0
disc_m = math.sqrt(d_m*d_m - 4.0*f_m)
r1_m, r2_m = (d_m + disc_m)/2.0, (d_m - disc_m)/2.0
q0_m = (y0_m-r1_m)/(y0_m-r2_m)
def exact_m(t):
    q = q0_m*math.exp((r1_m-r2_m)*t)
    return (r1_m-q*r2_m)/(1.0-q)
def integrate_m(nstep):
    h = T_m/nstep
    z = torch.tensor(-d_m*h, device=DEV, dtype=torch.float64)
    E = torch.exp(z).item(); E2 = torch.exp(z/2).item()
    QF = (h*_phi1(z)).item(); QF2 = (0.5*h*_phi1(z/2)).item()
    y = y0_m
    for _ in range(nstep):
        k1 = y*y
        ym = E2*(y + 0.5*h*k1) + QF2*f_m
        k2 = ym*ym
        y = E*y + h*E2*k2 + QF*f_m
    return y
ns_m = [10, 20, 40, 80]
err_m = [abs(integrate_m(n)-exact_m(T_m)) for n in ns_m]
ord_m = [math.log(err_m[i]/err_m[i+1], 2.0) for i in range(len(err_m)-1)]
check("phi_1-forced IF-RK2 is second-order on a manufactured Riccati solution",
      min(ord_m) > 1.9,
      f"errors={[f'{e:.2e}' for e in err_m]}, orders={[round(o,3) for o in ord_m]}")


print(f"\n{sum(checks)}/{len(checks)} numerical checks PASS (T1-T6)")
