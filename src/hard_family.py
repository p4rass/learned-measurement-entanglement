"""Harder held-out test set 'test_hard' (never used in training): states placed right next to the PPT boundary.
rho(p) = p * (partially entangled pure state, random Schmidt weights, random local rotations) + (1-p) * (random separable mixture).
For each state we find the boundary p* (where min PT eigenvalue crosses 0) by bisection, then choose p = p* * (1 +/- delta),
delta ~ U(0.10, 0.90): entangled if p > p*. Classes balanced 50/50. Labels re-checked with the exact PPT test.
Usage: python src/hard_family.py   -> data/test_hard.npz"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import dataset as D


def separable_mix(rng, n):
    out = np.zeros((n, 4, 4), complex)
    m = rng.integers(1, 5, size=n)
    w = rng.dirichlet(np.ones(4), size=n) * (np.arange(4)[None] < m[:, None])
    w /= w.sum(1, keepdims=True)
    for j in range(4):
        a, b = D._random_pure(rng, n, 2), D._random_pure(rng, n, 2)
        out += w[:, j, None, None] * D._proj((a[:, :, None] * b[:, None, :]).reshape(n, 4))
    return out


def pure_partial(rng, n):
    s = rng.uniform(0.1, 1.0, size=n)                     # Schmidt angle: weights cos^2, sin^2 (not maximally entangled)
    base = np.zeros((n, 4), complex); base[:, 0] = np.cos(np.arctan(s)); base[:, 3] = np.sin(np.arctan(s))
    return D._proj(np.einsum("nij,nj->ni", D._local_unitaries(rng, n), base))


def make(n_target=20000, seed=777):
    rng = np.random.default_rng(seed)
    n = n_target * 2
    psi, sig = pure_partial(rng, n), separable_mix(rng, n)
    lo, hi = np.zeros(n), np.ones(n)
    for _ in range(40):                                   # bisection for boundary p*
        mid = (lo + hi) / 2
        neg = D.ppt_min_eig(mid[:, None, None] * psi + (1 - mid)[:, None, None] * sig) < -1e-12
        hi = np.where(neg, mid, hi); lo = np.where(neg, lo, mid)
    pstar = (lo + hi) / 2
    delta = rng.uniform(0.10, 0.90, size=n)
    sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)     # alternate: balanced entangled / separable
    p = np.clip(pstar * (1 + sign * delta), 0, 1)
    rho = p[:, None, None] * psi + (1 - p)[:, None, None] * sig
    mn = D.ppt_min_eig(rho); lab = (mn < -D.PPT_TOL).astype(np.int8)
    keep = np.where(pstar < 0.999)[0]                     # boundary must exist inside (0,1)
    ent, sep = keep[lab[keep] == 1], keep[lab[keep] == 0]
    m = min(len(ent), len(sep), n_target // 2)
    idx = np.random.default_rng(seed + 1).permutation(np.concatenate([ent[:m], sep[:m]]))
    return dict(rho=rho[idx], label=lab[idx], ppt_min_eig=mn[idx], family=np.full(len(idx), 6, np.int8), purity=D.purity(rho[idx]))


if __name__ == "__main__":
    d = make()
    np.savez_compressed("data/test_hard.npz", **d)
    y, m = d["label"], d["ppt_min_eig"]
    print(f"test_hard: n={len(y)}, frac entangled={y.mean():.3f}, median |margin| entangled={np.median(-m[y==1]):.4f}, "
          f"share within 0.02 of boundary (entangled)={np.mean(-m[y==1] < 0.02):.2f}, mean purity={d['purity'].mean():.3f}")
