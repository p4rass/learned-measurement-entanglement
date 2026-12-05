"""Step 2: measurement simulator (PyTorch). Two qubits, local settings only (no entangling gates).

A setting = one direction per qubit, each given by 2 angles (theta, phi) -> unit vector n.
Qubit projectors: P(+/-) = (I +/- n.sigma)/2. Four joint outcomes: ++, +-, -+, --.
probs[b, k, m] = Re tr(rho_b  P_k,m)   (differentiable in the angles)
"""
import math
import torch

_I = torch.eye(2, dtype=torch.complex128)
_SIG = torch.tensor([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=torch.complex128)  # X,Y,Z


def direction(angles):
    """angles (..., 2) = (theta, phi) -> unit vectors (..., 3)."""
    t, p = angles[..., 0], angles[..., 1]
    return torch.stack([torch.sin(t) * torch.cos(p), torch.sin(t) * torch.sin(p), torch.cos(t)], -1)


def projectors(angles):
    """angles (k, 2 qubits, 2) -> projectors (k, 4 outcomes, 4, 4)."""
    n = direction(angles).to(torch.complex128)                       # (k,2,3)
    ns = torch.einsum("kqc,cij->kqij", n, _SIG.to(n.device))        # n.sigma, (k,2,2,2)
    I = _I.to(n.device)
    pl = torch.stack([(I + ns) / 2, (I - ns) / 2], 2)               # (k,2 qubit,2 sign,2,2)
    out = torch.einsum("kaij,kbmn->kabimjn", pl[:, 0], pl[:, 1])    # (k,sa,sb,i,m,j,n)
    return out.reshape(angles.shape[0], 4, 4, 4)


NOISE = None  # module-level default; set with set_noise(profile) -> device noise on/off switch


def set_noise(profile=None, scale_gate=1.0, path="data/device_noise.json"):
    """profile in {None, 'best', 'median', 'worst'}: IBM FakeSherbrooke qubit-pair parameters (see src/device.py)."""
    global NOISE
    if profile is None:
        NOISE = None
        return
    import json
    prm = json.load(open(path))[profile]["params"]
    NOISE = dict(e01=[p["e01"] for p in prm], e10=[p["e10"] for p in prm], esx=[p["esx"] * scale_gate for p in prm],
                 ecr=json.load(open(path))[profile].get("ecr", 0.0) * scale_gate)


def _noisy_projectors(angles, noise):
    """Per-qubit effective measurement operators: gate error shrinks the direction (depolarising, prob 1.5*esx*cost,
    cost ~ 2*|sin(theta)|: 0 for Z, ~2 sx gates for a generic direction), then readout confusion (e01, e10)."""
    n = direction(angles).to(torch.complex128)                       # (k,2,3)
    th = angles[..., 0].to(torch.float64)                            # (k,2)
    esx = torch.tensor(noise["esx"], dtype=torch.float64, device=n.device)
    shrink = (1 - 1.5 * esx * 2 * torch.sin(th).abs()).to(torch.complex128)  # (k,2)
    ns = torch.einsum("kqc,cij->kqij", n * shrink[..., None], _SIG.to(n.device))
    I = _I.to(n.device)
    ideal = torch.stack([(I + ns) / 2, (I - ns) / 2], 2)             # (k,2,sign,2,2) outcome "0"/"+" first
    e01 = torch.tensor(noise["e01"], dtype=torch.float64, device=n.device)[None, :, None, None]
    e10 = torch.tensor(noise["e10"], dtype=torch.float64, device=n.device)[None, :, None, None]
    read0 = (1 - e01) * ideal[:, :, 0] + e10 * ideal[:, :, 1]
    read1 = e01 * ideal[:, :, 0] + (1 - e10) * ideal[:, :, 1]
    pl = torch.stack([read0, read1], 2)
    return torch.einsum("kaij,kbmn->kabimjn", pl[:, 0], pl[:, 1]).reshape(angles.shape[0], 4, 4, 4)


def probs(rho, angles, noise="default"):
    """rho (B,4,4) complex, angles (k,2,2) -> outcome probabilities (B,k,4). noise: None / dict / 'default' (module NOISE)."""
    noise = NOISE if noise == "default" else noise
    P = (projectors(angles) if noise is None else _noisy_projectors(angles, noise)).to(rho.device)
    p = torch.einsum("kmij,bji->bkm", P, rho.to(torch.complex128)).real
    return p.clamp(min=0)


# Pauli directions as angles: X=(pi/2,0), Y=(pi/2,pi/2), Z=(0,0)
PAULI_ANGLES = {"X": (math.pi / 2, 0.0), "Y": (math.pi / 2, math.pi / 2), "Z": (0.0, 0.0)}
PAULI_PAIRS = [(a, b) for a in "XYZ" for b in "XYZ"]  # 9 settings, order XX,XY,XZ,YX,...


def pauli_settings(pairs=PAULI_PAIRS):
    return torch.tensor([[PAULI_ANGLES[a], PAULI_ANGLES[b]] for a, b in pairs], dtype=torch.float64)


def multinomial_freqs(p, N, generator=None):
    """True shot noise: counts ~ Multinomial(N, p) per (sample, setting). Returns frequencies (same shape)."""
    flat = p.reshape(-1, 4).double()
    flat = flat / flat.sum(1, keepdim=True)
    # sequential binomials (vectorised): exact multinomial
    counts = torch.zeros_like(flat)
    left = torch.full((flat.shape[0],), float(N), dtype=torch.float64, device=p.device)
    rest = torch.ones(flat.shape[0], dtype=torch.float64, device=p.device)
    for j in range(3):
        q = (flat[:, j] / rest).clamp(0, 1)
        c = torch.binomial(left, q, generator=generator)
        counts[:, j] = c
        left = left - c
        rest = (rest - flat[:, j]).clamp(min=1e-12)
    counts[:, 3] = left
    return (counts / N).reshape(p.shape)


def gaussian_freqs(p, N):
    """Differentiable approximation used for training."""
    return p + torch.randn_like(p) * torch.sqrt(p.clamp(1e-6, 1) * (1 - p).clamp(1e-6, 1) / N)
