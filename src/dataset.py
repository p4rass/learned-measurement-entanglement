"""Step 1: dataset of 2-qubit states (4x4 density matrices) with PPT labels.

ML view: each sample = a 4x4 complex matrix rho (trace 1, positive). Label = 1 if entangled.
Label comes from the PPT test (exact for 2 qubits): partial-transpose rho, entangled iff
the smallest eigenvalue is negative.

Several "families" = different random generators. Some families are held out for testing
(out-of-distribution test). Within each family, classes are balanced AND matched on purity
(so purity alone cannot give the label away).

Run:  python src/dataset.py            -> writes data/*.npz
"""
import numpy as np
from pathlib import Path

TRAIN_FAMILIES = ["hs_full", "low_rank", "noisy_bell", "product_mix"]
HELDOUT_FAMILIES = ["bures", "pure_plus_noise"]
ALL_FAMILIES = TRAIN_FAMILIES + HELDOUT_FAMILIES
PPT_TOL = 1e-9
N_PURITY_BINS = 12


# ---------- helpers ----------
def _normalize(r):
    return r / np.trace(r, axis1=-2, axis2=-1).real[:, None, None]


def _haar_unitary(rng, n, d):
    z = rng.normal(size=(n, d, d)) + 1j * rng.normal(size=(n, d, d))
    q, r = np.linalg.qr(z)
    ph = np.diagonal(r, axis1=-2, axis2=-1)
    return q * (ph / np.abs(ph))[:, None, :]


def _random_pure(rng, n, d=4):
    v = rng.normal(size=(n, d)) + 1j * rng.normal(size=(n, d))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def _proj(v):
    return v[:, :, None] * v[:, None, :].conj()


def _local_unitaries(rng, n):
    return np.einsum("nij,nkl->nikjl", _haar_unitary(rng, n, 2), _haar_unitary(rng, n, 2)).reshape(n, 4, 4)


# ---------- families ----------
def gen_hs_full(rng, n):
    g = rng.normal(size=(n, 4, 4)) + 1j * rng.normal(size=(n, 4, 4))
    return _normalize(g @ g.conj().transpose(0, 2, 1))


def gen_low_rank(rng, n):
    rank = rng.integers(1, 4, size=n)  # 1..3
    g = rng.normal(size=(n, 4, 4)) + 1j * rng.normal(size=(n, 4, 4))
    g = g * (np.arange(4)[None, None, :] < rank[:, None, None])  # keep `rank` columns
    return _normalize(g @ g.conj().transpose(0, 2, 1))


def gen_bures(rng, n):  # Bures-measure random state: (1+U) G G^+ (1+U^+)
    g = rng.normal(size=(n, 4, 4)) + 1j * rng.normal(size=(n, 4, 4))
    a = np.eye(4)[None] + _haar_unitary(rng, n, 4)
    m = a @ g
    return _normalize(m @ m.conj().transpose(0, 2, 1))


def gen_noisy_bell(rng, n):
    """p * (maximally entangled state, random local rotations) + (1-p) * noise (white or product state)."""
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    u = _local_unitaries(rng, n)
    psi = u @ bell
    u = rng.uniform(0, 1, size=n)
    p = np.where(rng.random(n) < 0.5, u, u ** 3)[:, None, None]  # extra weight on small p
    # noise = white noise, or (half the time) a random product state, so purity does not decide the label
    a, b = _random_pure(rng, n, 2), _random_pure(rng, n, 2)
    prod = _proj((a[:, :, None] * b[:, None, :]).reshape(n, 4))
    noise = np.where((rng.random(n) < 0.5)[:, None, None], np.eye(4)[None] / 4, prod)
    return p * _proj(psi) + (1 - p) * noise


def gen_product_mix(rng, n):
    """Mixture of 1-4 random product states; half the time add a small entangled pure component."""
    out = np.zeros((n, 4, 4), complex)
    m = rng.integers(1, 5, size=n)
    w = rng.dirichlet(np.ones(4), size=n) * (np.arange(4)[None] < m[:, None])
    w /= w.sum(1, keepdims=True)
    for j in range(4):
        a = _random_pure(rng, n, 2)
        b = _random_pure(rng, n, 2)
        prod = (a[:, :, None] * b[:, None, :]).reshape(n, 4)
        out += w[:, j, None, None] * _proj(prod)
    eps = rng.uniform(0, 0.4, size=n) * (rng.random(n) < 0.5)
    return (1 - eps)[:, None, None] * out + eps[:, None, None] * _proj(_random_pure(rng, n))


def gen_pure_plus_noise(rng, n):
    """Random pure state mixed with white noise, p ~ U(0,1)."""
    p = rng.uniform(0, 1, size=n)[:, None, None]
    return p * _proj(_random_pure(rng, n)) + (1 - p) * np.eye(4)[None] / 4


GENERATORS = dict(hs_full=gen_hs_full, low_rank=gen_low_rank, noisy_bell=gen_noisy_bell,
                  product_mix=gen_product_mix, bures=gen_bures, pure_plus_noise=gen_pure_plus_noise)


# ---------- labels ----------
def ppt_min_eig(rho):
    """Smallest eigenvalue of the partially transposed state (< 0  <=>  entangled)."""
    r = rho.reshape(-1, 2, 2, 2, 2)           # (a, b, a', b')
    pt = r.transpose(0, 1, 4, 3, 2).reshape(-1, 4, 4)  # swap b <-> b'
    return np.linalg.eigvalsh(pt)[:, 0]


def purity(rho):
    return np.einsum("nij,nji->n", rho, rho).real


# ---------- balanced sampling ----------
def sample_family(name, n_target, rng, chunk=200_000):
    """Return n_target states of one family, class-balanced and purity-matched."""
    edges = np.linspace(0.25, 1.0, N_PURITY_BINS + 1)
    per_bin = n_target // 2 // N_PURITY_BINS + 1
    keep = {(c, b): [] for c in (0, 1) for b in range(N_PURITY_BINS)}
    counts = {k: 0 for k in keep}
    # pass 1: accumulate until each (class, bin) either full or pool is large
    tries = 0
    while True:
        rho = GENERATORS[name](rng, chunk)
        mn = ppt_min_eig(rho)
        lab = (mn < -PPT_TOL).astype(int)
        pur = purity(rho)
        b = np.clip(np.digitize(pur, edges) - 1, 0, N_PURITY_BINS - 1)
        for c in (0, 1):
            for bb in range(N_PURITY_BINS):
                idx = np.where((lab == c) & (b == bb))[0]
                room = 4 * per_bin - counts[(c, bb)]
                if room > 0 and len(idx):
                    idx = idx[:room]
                    keep[(c, bb)].append((rho[idx], mn[idx]))
                    counts[(c, bb)] += len(idx)
        tries += 1
        n_bal = sum(2 * min(counts[(0, bb)], counts[(1, bb)]) for bb in range(N_PURITY_BINS))
        if n_bal >= n_target or tries >= 40:
            break
    # balanced selection: per bin equal numbers of both classes, shared across bins as evenly as possible
    cap = [min(counts[(0, bb)], counts[(1, bb)]) for bb in range(N_PURITY_BINS)]
    take = np.zeros(N_PURITY_BINS, int)
    need = n_target // 2
    while take.sum() < need and (take < cap).any():  # round-robin
        for bb in range(N_PURITY_BINS):
            if take[bb] < cap[bb] and take.sum() < need:
                take[bb] += 1
    rhos, mins = [], []
    for c in (0, 1):
        for bb in range(N_PURITY_BINS):
            if take[bb]:
                r = np.concatenate([x[0] for x in keep[(c, bb)]])[: take[bb]]
                m = np.concatenate([x[1] for x in keep[(c, bb)]])[: take[bb]]
                rhos.append(r)
                mins.append(m)
    rho = np.concatenate(rhos)
    mn = np.concatenate(mins)
    if len(rho) < n_target:
        print(f"  [warn] {name}: only {len(rho)} balanced states (wanted {n_target})")
    return rho, mn


def build_split(families, n_total, rng, tag):
    per = n_total // len(families)
    R, M, F = [], [], []
    for f in families:
        r, m = sample_family(f, per, rng)
        R.append(r); M.append(m); F.append(np.full(len(r), ALL_FAMILIES.index(f)))
    rho = np.concatenate(R); mn = np.concatenate(M); fam = np.concatenate(F)
    perm = rng.permutation(len(rho))
    rho, mn, fam = rho[perm], mn[perm], fam[perm]
    lab = (mn < -PPT_TOL).astype(np.int8)
    print(f"{tag}: n={len(rho)}, frac entangled={lab.mean():.3f}")
    return dict(rho=rho.astype(np.complex128), label=lab, ppt_min_eig=mn, family=fam.astype(np.int8),
                purity=purity(rho))


def main(out_dir="data", seed=2026, n_train=200_000, n_val=20_000, n_test_id=25_000, n_test_ood=25_000):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    splits = {
        "train": (TRAIN_FAMILIES, n_train),
        "val": (TRAIN_FAMILIES, n_val),
        "test_id": (TRAIN_FAMILIES, n_test_id),      # same generators as training, fresh samples
        "test_ood": (HELDOUT_FAMILIES, n_test_ood),  # generators never seen in training
    }
    for name, (fams, n) in splits.items():
        d = build_split(fams, n, rng, name)
        np.savez_compressed(out / f"{name}.npz", **d)
        for f in fams:
            sel = d["family"] == ALL_FAMILIES.index(f)
            print(f"   {f:16s} n={sel.sum():6d} ent={d['label'][sel].mean():.3f} purity={d['purity'][sel].mean():.3f}")
    (out / "families.txt").write_text("\n".join(f"{i} {f}" for i, f in enumerate(ALL_FAMILIES)))


if __name__ == "__main__":
    main()
