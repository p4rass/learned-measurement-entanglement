"""Advisor control: compare measurement DESIGNS at equal TOTAL copies with simple calibrated rules (no neural network).
Includes the analytic design MUB-5: 5 fixed settings covering all 15 Pauli values, 3 local + 2 needing one CNOT (2 CNOTs total).
Rules: tomography with cutoff 0, tuned cutoff, 4-feature logistic regression on PT eigenvalues (as threshold_control.py).
CPU only. Usage: python src/design_check.py     (results/design_check.json)"""
import json, sys
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, str(Path(__file__).parent))
import measure, baselines as B, joint, tomo_joint

torch.set_default_device("cpu")
I2, (X, Y, Z) = np.eye(2, dtype=complex), B.SIG
kron = np.kron
TOTALS = [5000, 50000, 500000]
TESTS = ("test_id", "test_ood", "test_hard")


def mub5():
    """Each setting measures 3 commuting Paulis A, B, C at once, with ABC = +/-I. Projectors (I + s1 A + s2 B + s3 C)/4."""
    triples = [(kron(X, I2), kron(I2, X), kron(X, X)), (kron(Y, I2), kron(I2, Y), kron(Y, Y)), (kron(Z, I2), kron(I2, Z), kron(Z, Z)),
               (kron(X, Y), kron(Y, Z), kron(Z, X)), (kron(Y, X), kron(Z, Y), kron(X, Z))]
    out = []
    for A, Bb, C in triples:
        sign = np.real(np.trace(A @ Bb @ C)) / 4                       # ABC = sign * I
        assert abs(abs(sign) - 1) < 1e-12
        out.append([(np.eye(4) + s1 * A + s2 * Bb + sign * s1 * s2 * C) / 4 for s1 in (1, -1) for s2 in (1, -1)])
    return np.array(out)


def joint_proj(params):
    U = tomo_joint.total_unitary(params).numpy()
    return np.array([[np.outer(u[m].conj(), u[m]) for m in range(4)] for u in U])


def design_A(P):
    """A (4k+1, 16): measured probabilities + trace row; p = A vec(rho) (row-major)."""
    rows = [p.T.reshape(-1) for s in P for p in s]
    return np.vstack(rows + [np.eye(4).reshape(-1).astype(complex)])


def pt_eigs(rho_vec_y, pinv):
    r = (rho_vec_y @ pinv.T).reshape(-1, 4, 4)
    r = 0.5 * (r + r.conj().transpose(0, 2, 1))
    return np.linalg.eigvalsh(r.reshape(-1, 2, 2, 2, 2).transpose(0, 1, 4, 3, 2).reshape(-1, 4, 4))


def run(P, rho, N, pinv, seed):
    rng = np.random.default_rng(seed)
    p = np.einsum("kmij,bji->bkm", P, rho).real.clip(0)
    p /= p.sum(-1, keepdims=True)
    f = rng.multinomial(N, p) / N
    y = np.c_[f.reshape(len(f), -1), np.ones(len(f))]
    return pt_eigs(y, pinv)


if __name__ == "__main__":
    J45 = json.load(open("results_ref/joint_k45.json")); Jc = json.load(open("results_ref/joint_clean.json")); Jr = json.load(open("results_ref/joint_random_fixed.json"))
    t64 = lambda x: torch.tensor(x, dtype=torch.float64)
    designs = {
        "local-9 (0 CNOT)": measure.projectors(measure.pauli_settings()).numpy(),
        "MUB-5 (2 CNOT)": mub5(),
        "random-5 g=1 (5 CNOT)": joint_proj(joint.init_params(5, 1, 0)),
        "random-5 g=3 (15 CNOT)": joint_proj(joint.init_params(5, 3, 0)),
        "learned-5 g=1 (5 CNOT)": joint_proj(t64(J45["joint/g=1/k=5/seed=0/params"])),
        "random-6 g=1 (6 CNOT)": joint_proj(t64(Jr["joint/g=1/k=6/seed=0/params"])),
        "learned-6 g=1 (6 CNOT)": joint_proj(t64(Jc["joint/g=1/k=6/seed=0/params"])),
    }
    tr = B.load("train"); idx = np.random.default_rng(0).choice(len(tr["rho"]), 40000, replace=False)
    rtr, ytr = tr["rho"][idx], tr["label"][idx]
    tests = {s: B.load(s) for s in TESTS}
    res = {}
    for name, P in designs.items():
        A = design_A(P); pinv = np.linalg.pinv(A); k = P.shape[0]
        sv = np.linalg.svd(A, compute_uv=False)
        res[f"{name}/rank"] = int((sv > 1e-8).sum())
        res[f"{name}/var_trace"] = float(k * np.sum(np.abs(pinv) ** 2))     # noise amplification at equal total copies (lower = better)
        print(f"{name}: rank {res[f'{name}/rank']}, noise amplification {res[f'{name}/var_trace']:.2f}", flush=True)
        for T in TOTALS:
            N = T // k
            e = run(P, rtr, N, pinv, 1)
            ts = np.linspace(0, 0.3, 601); t = ts[int(np.argmax([((e[:, 0] < -c) == ytr).mean() for c in ts]))]
            feats = lambda v: np.c_[v[:, :2] * 4, np.arcsinh(v[:, :2] * np.sqrt(N))]
            lr = LogisticRegression(max_iter=2000).fit(feats(e), ytr)
            for s, d in tests.items():
                es = run(P, d["rho"], N, pinv, 2)
                res[f"{name}/T={T}/{s}"] = dict(zero=B.metrics(es[:, 0] < 0, d["label"]), tuned=B.metrics(es[:, 0] < -t, d["label"]),
                                                logreg=B.metrics(lr.predict(feats(es)) == 1, d["label"]), t=float(t))
            print("  T", T, " ".join(f"{s[5:]}: {100*res[f'{name}/T={T}/{s}']['zero']['acc']:.1f}/{100*res[f'{name}/T={T}/{s}']['tuned']['acc']:.1f}/{100*res[f'{name}/T={T}/{s}']['logreg']['acc']:.1f}" for s in TESTS), flush=True)
        json.dump(res, open("results/design_check.json", "w"), indent=1)
