"""
spectral.py — coarse-graining (the RG semigroup), spectra, and octave geometry.
"""
from __future__ import annotations
import torch


def coarse_grain(field: torch.Tensor, n_coarse: int) -> torch.Tensor:
    """Spectral low-pass projection P_n: (B,N,N) -> (B,n_coarse,n_coarse).

    This is the renormalization-group coarse-graining operator: keep the low
    |k|<n_coarse/2 Fourier shell and discard the rest.  Amplitude-preserving.
    """
    B, N, _ = field.shape
    fh = torch.fft.fftshift(torch.fft.fft2(field), dim=(-2, -1))
    c = N // 2; h = n_coarse // 2
    fh_c = fh[:, c-h:c+h, c-h:c+h]
    out = torch.fft.ifft2(torch.fft.ifftshift(fh_c, dim=(-2, -1))).real
    return out * (n_coarse / N) ** 2          # preserve physical amplitude


def energy_spectrum(field: torch.Tensor):
    """Radially-averaged energy spectrum E(k)=|w_hat|^2/(2k^2). Returns (kvals,E)."""
    B, N, _ = field.shape
    wh = torch.fft.fft2(field) / (N * N)
    k1 = torch.fft.fftfreq(N, d=1.0/N).to(field.device)
    KX, KY = torch.meshgrid(k1, k1, indexing="ij")
    k2 = KX**2 + KY**2
    k2inv = torch.where(k2 == 0, torch.zeros_like(k2), 1.0/k2)
    P = (wh.abs()**2 * k2inv / 2.0).mean(0)
    kint = torch.sqrt(k2).round().long()
    kmax = N // 2
    E = torch.zeros(kmax, device=field.device)
    for k in range(1, kmax):
        m = kint == k
        if m.any():
            E[k] = P[m].sum()
    return torch.arange(kmax, device=field.device), E


def octave_tiles(N: int, kmax_modes: int, n_phi: int, n_theta: int, device):
    """Assign each rfft2 mode (kx in [-N/2,N/2], ky in [0,N/2]) to a scale-invariant
    tile (phi-bin, theta-bin), where phi = frac(log2|k|) is the *intra-octave*
    radial position (octave-invariant) and theta the angle.  Tiles are shared
    across octaves -> weight-tying across octaves = dilation equivariance.

    Returns: tile_id (Kx, Ky) long in [0, n_phi*n_theta), and a keep-mask for
    |k|<=kmax_modes (0 => untouched/identity).
    """
    kx = torch.fft.fftfreq(N, d=1.0/N).to(device)           # (N,)
    ky = torch.fft.rfftfreq(N, d=1.0/N).to(device)          # (N//2+1,)
    KX, KY = torch.meshgrid(kx, ky, indexing="ij")
    kmag = torch.sqrt(KX**2 + KY**2)
    theta = torch.atan2(KY, KX)                             # [-pi, pi]
    with torch.no_grad():
        safe = kmag.clamp_min(1e-6)
        l2 = torch.log2(safe)
        phi = (l2 % 1.0)                                   # intra-octave position [0,1)
        phi_bin = (phi * n_phi).long().clamp(0, n_phi-1)
        # On the rFFT half-plane KY>=0, so atan2(KY,KX) in [0,pi].  Map that half-range
        # to the full [0,1) so ALL n_theta bins are populated (the earlier 0.5*x+0.5 map
        # sent [0,pi] -> [0.5,1) and left the lower half of the bins permanently unused /
        # gradient-free).  theta=pi (KX<0,KY=0) folds onto bin 0 by the modulo, matching
        # theta=0 (KX>0,KY=0) — both lie on the real axis.
        th = ((theta / torch.pi) % 1.0)                    # [0,1) using the full half-plane
        theta_bin = (th * n_theta).long().clamp(0, n_theta-1)
        tile = phi_bin * n_theta + theta_bin               # octave-INVARIANT tile id
        octave = l2.floor().long().clamp_min(0)            # which octave (for the untied ablation)
        keep = (kmag <= kmax_modes) & (kmag >= 1.0)
    return tile.long(), keep, kmag, octave


# --------------------------------------------------------------------------- #
#  3D versions (isotropic radial octaves)
# --------------------------------------------------------------------------- #
def coarse_grain3d(field: torch.Tensor, n_coarse: int) -> torch.Tensor:
    """Spectral low-pass projection P_n in 3D: (B,N,N,N) -> (B,nc,nc,nc)."""
    B, N = field.shape[0], field.shape[-1]
    fh = torch.fft.fftshift(torch.fft.fftn(field, dim=(-3, -2, -1)), dim=(-3, -2, -1))
    c = N // 2; h = n_coarse // 2
    fh_c = fh[:, c-h:c+h, c-h:c+h, c-h:c+h].clone()
    # For an even target grid the first centered index is the unpaired -Nyquist
    # plane. Removing all three such planes preserves Hermitian symmetry when the
    # cropped spectrum is transformed back to a real field.
    fh_c[:, 0, :, :] = 0
    fh_c[:, :, 0, :] = 0
    fh_c[:, :, :, 0] = 0
    out = torch.fft.ifftn(torch.fft.ifftshift(fh_c, dim=(-3, -2, -1)), dim=(-3, -2, -1)).real
    return out * (n_coarse / N) ** 3


def energy_spectrum3d(field: torch.Tensor):
    """Radially-averaged spectrum of a scalar 3D field (B,N,N,N)."""
    N = field.shape[-1]
    fh = torch.fft.fftn(field, dim=(-3, -2, -1)) / (N**3)
    k1 = torch.fft.fftfreq(N, d=1.0/N).to(field.device)
    KX, KY, KZ = torch.meshgrid(k1, k1, k1, indexing="ij")
    kmag = torch.sqrt(KX**2+KY**2+KZ**2)
    P = (fh.abs()**2).mean(0)
    kint = kmag.round().long()
    E = torch.zeros(N//2, device=field.device)
    for k in range(1, N//2):
        m = kint == k
        if m.any():
            E[k] = P[m].sum()
    return torch.arange(N//2, device=field.device), E


def kinetic_energy_spectrum3d(u: torch.Tensor):
    """Full three-component kinetic-energy spectrum of a 3D velocity field u=(3,N,N,N).

    E(k) = (1/2) sum_{|k'|~k} sum_{i=1..3} |u_i_hat(k')|^2, with the full (complex) FFT
    and the 1/N^3 forward-transform normalization, shell-binned by rounded |k|.  Unlike
    ``energy_spectrum3d(u[0:1])`` (a single-component proxy) this is the true isotropic
    kinetic-energy spectrum summed over all three velocity components.  Returns (kvals,E).
    """
    N = u.shape[-1]
    uh = torch.fft.fftn(u, dim=(-3, -2, -1)) / (N**3)      # (3,N,N,N)
    k1 = torch.fft.fftfreq(N, d=1.0/N).to(u.device)
    KX, KY, KZ = torch.meshgrid(k1, k1, k1, indexing="ij")
    kmag = torch.sqrt(KX**2+KY**2+KZ**2)
    P = 0.5*(uh.abs()**2).sum(0)                            # sum over the 3 components
    kint = kmag.round().long()
    E = torch.zeros(N//2, device=u.device)
    for k in range(1, N//2):
        m = kint == k
        if m.any():
            E[k] = P[m].sum()
    return torch.arange(N//2, device=u.device), E


def octave_tiles3d(N, n_phi, device):
    """Isotropic radial octave tiles for rfftn modes: tile = intra-octave radial bin,
    shared across octaves (3D dilation-equivariance)."""
    kx = torch.fft.fftfreq(N, d=1.0/N).to(device)
    kz = torch.fft.rfftfreq(N, d=1.0/N).to(device)
    KX, KY, KZ = torch.meshgrid(kx, kx, kz, indexing="ij")
    kmag = torch.sqrt(KX**2+KY**2+KZ**2)
    with torch.no_grad():
        safe = kmag.clamp_min(1e-6)
        phi = (torch.log2(safe) % 1.0)
        tile = (phi * n_phi).long().clamp(0, n_phi-1)
        octave = torch.log2(safe).floor().long().clamp_min(0)
        keep = kmag >= 1.0
    return tile.long(), keep, kmag, octave
