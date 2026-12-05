"""Step 3: baselines. (a) purity-only cheat check, (b) 9 Pauli settings + linear tomography + PPT.
Usage: python src/baselines.py"""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import measure, dataset

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SIG = [np.array(m) for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]


def load(name):
    d = np.load(Path("data") / f"{name}.npz")
    return {k: d[k] for k in d.files}


def metrics(pred, y):
    y = y.astype(bool); pred = pred.astype(bool)
    return dict(acc=float((pred == y).mean()), fp=float((pred & ~y).sum() / max((~y).sum(), 1)),
                fn=float((~pred & y).sum() / max(y.sum(), 1)))


def tomography_ppt(freqs):
    """freqs (B,9,4) from the 9 XYZ pairs (order XX,XY,..,ZZ; outcomes ++,+-,-+,--). Returns predicted entangled (B,)."""
    f = freqs.reshape(-1, 3, 3, 4)
    corr = f[..., 0] - f[..., 1] - f[..., 2] + f[..., 3]            # <a x b>   (B,3,3)
    ea = (f[..., 0] + f[..., 1] - f[..., 2] - f[..., 3]).mean(2)    # <a x I>   (B,3)
    eb = (f[..., 0] - f[..., 1] + f[..., 2] - f[..., 3]).mean(1)    # <I x b>
    rho = np.broadcast_to(np.eye(4, dtype=complex), (len(f), 4, 4)).copy()
    for a in range(3):
        rho += ea[:, a, None, None] * np.kron(SIG[a], np.eye(2))[None]
        rho += eb[:, a, None, None] * np.kron(np.eye(2), SIG[a])[None]
        for b in range(3):
            rho += corr[:, a, b, None, None] * np.kron(SIG[a], SIG[b])[None]
    return dataset.ppt_min_eig(rho / 4) < -1e-9


def sample_freqs(rho, angles, N, seed=0, bs=20000):
    g = torch.Generator(device=DEV).manual_seed(seed)
    out = []
    for i in range(0, len(rho), bs):
        r = torch.from_numpy(rho[i:i + bs]).to(DEV)
        out.append(measure.multinomial_freqs(measure.probs(r, angles.to(DEV)), N, g).cpu())
    return torch.cat(out).numpy()


if __name__ == "__main__":
    res = {}
    train, test = load("train"), {s: load(s) for s in ("test_id", "test_ood")}
    # (a) purity-only cheat: best single threshold learned on train, per test split
    from sklearn.tree import DecisionTreeClassifier
    t = DecisionTreeClassifier(max_depth=3).fit(train["purity"][:, None], train["label"])
    for s, d in test.items():
        res[f"purity_only/{s}"] = metrics(t.predict(d["purity"][:, None]), d["label"])
    # (b) tomography + PPT, all 9 settings, several copies per setting
    ang = measure.pauli_settings()
    for N in (10, 30, 100, 300, 1000, 10**4, 10**5):
        for s, d in test.items():
            fr = sample_freqs(d["rho"], ang, N)
            res[f"tomo_ppt/N={N}/{s}"] = metrics(tomography_ppt(fr), d["label"])
    for k, v in res.items():
        print(f"{k:32s} acc={v['acc']:.3f} fp={v['fp']:.3f} fn={v['fn']:.3f}")
    Path("results").mkdir(exist_ok=True)
    json.dump(res, open("results/baselines_step3.json", "w"), indent=1)
