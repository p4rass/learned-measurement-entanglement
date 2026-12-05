"""Baseline the joint-settings result must beat: tomography + PPT using k entangling (joint) settings.
For each setting the 4 outcome probabilities are linear in rho, so rho can be solved by least squares if the settings are
informationally complete (>= 5 generic joint settings give 15 numbers). Then PPT test on the reconstructed rho.
Settings: (a) random joint settings (g=3, generic -> informationally complete for k>=5), (b) our learned k=6 settings.
Runs on CPU. Usage: CUDA_VISIBLE_DEVICES="" python src/tomo_joint.py"""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import measure, baselines as B, dataset, joint

torch.set_default_device("cpu")


def total_unitary(params):
    """params (k, g+1, 2, 3) -> (k, 4, 4): circuit unitary (layers separated by CNOTs)."""
    U = joint.layer_unitary(params)
    out = U[:, 0]
    for l in range(1, params.shape[1]):
        out = U[:, l] @ joint.CX @ out
    return out


def design_matrix(params):
    """M (4k, 16) with p = M @ vec(rho) (row-major vec): p_{k,m} = tr(rho P_km), P_km = U^dag |m><m| U."""
    U = total_unitary(params)
    rows = []
    for k in range(U.shape[0]):
        for m in range(4):
            v = U[k, m, :].conj()                      # <m|U as a bra -> P = |v><v| with v = U[m,:]^dagger
            P = torch.outer(U[k, m, :].conj(), U[k, m, :])   # = U^dag|m><m|U
            rows.append(P.T.reshape(-1))               # tr(rho P) = sum_ij rho_ij P_ji
    return torch.stack(rows).numpy()


def tomography_ppt(freqs, M):
    """freqs (B,k,4) -> predicted entangled (B,) via least squares (trace-1 constraint included as an extra row)."""
    A = np.vstack([M, np.eye(4).reshape(1, -1) * 0 + np.eye(4).reshape(-1)[None, :]])     # trace row
    pinv = np.linalg.pinv(A)
    y = np.concatenate([freqs.reshape(len(freqs), -1), np.ones((len(freqs), 1))], 1)
    rho = (y @ pinv.T).reshape(-1, 4, 4)
    rho = 0.5 * (rho + rho.conj().transpose(0, 2, 1))   # Hermitian part
    return dataset.ppt_min_eig(rho) < -1e-9


if __name__ == "__main__":
    J = json.load(open("results_ref/joint_clean.json"))
    tests = {s: B.load(s) for s in ("test_id", "test_ood")}
    designs = {}
    for k in (5, 6):
        designs[f"random_g3/k={k}"] = joint.init_params(k, 3, 0)
    designs["learned_g1/k=6"] = torch.tensor(J["joint/g=1/k=6/seed=0/params"], dtype=torch.float64)
    designs["learned_g3/k=6"] = torch.tensor(J["joint/g=3/k=6/seed=0/params"], dtype=torch.float64)
    res = {}
    for name, par in designs.items():
        M = design_matrix(par)
        chk = joint.probs_joint(torch.from_numpy(tests['test_id']['rho'][:50]), par, noise=None).reshape(50, -1).numpy()
        assert np.abs(tests['test_id']['rho'][:50].reshape(50, -1) @ M.T - chk).max() < 1e-9, 'design matrix mismatch'
        rank = np.linalg.matrix_rank(np.vstack([M, np.eye(4).reshape(-1)[None, :]]), tol=1e-8)
        for N in (100, 1000, 10**4, 10**5):
            for s, d in tests.items():
                with torch.no_grad():
                    p = measure_probs = joint.probs_joint(torch.from_numpy(d["rho"]), par, noise=None)
                fr = measure.multinomial_freqs(p, N).numpy()
                res[f"{name}/N={N}/{s}"] = B.metrics(tomography_ppt(fr, M), d["label"])
        print(name, "rank", rank, {f"{s}@{N}": round(res[f"{name}/N={N}/{s}"]["acc"], 3) for N in (1000, 100000) for s in tests}, flush=True)
    json.dump(res, open("results/tomo_joint.json", "w"), indent=1)
