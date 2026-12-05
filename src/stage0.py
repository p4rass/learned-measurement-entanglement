"""Stage 0 quick checks from the plan PDF (page 4).
A. Is the old 78.6% k=4 design really better? Freeze each old learned k=4 design (joint_k45 seeds 0,1,2) and the five
   4-setting subsets of MUB-5, retrain the same plain MLP from scratch (80 epochs), test with true multinomial sampling.
B. Gate-error sweep: MUB-5 (3 local + 2 one-CNOT settings) vs 9 local settings, hybrid network, trained and tested
   under the same noise (2-qubit gate error e in {0,1,2,3}%, single-qubit error e/10, no readout error), compared at
   equal TOTAL copies.
Each worker runs jobs[w::n] and writes results/stage0_w{w}.json after every run (resumable).
Usage: python src/stage0.py --worker 0 --nworkers 4 [--quick]"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))
import measure, baselines as B, train_mlp as T, joint, mub_learn as M

DEV = B.DEV
I2, (X, Y, Z) = np.eye(2, dtype=complex), B.SIG
K = lambda a, b: np.kron(a, b).astype(np.complex128)
PA = {"X": X, "Y": Y, "Z": Z}
TOTALS = [5000, 50000, 500000]


def unitaries(par):
    L = joint.layer_unitary(par); cx = joint.CX.to(par.device); out = L[:, 0]
    for l in range(1, par.shape[1]):
        out = L[:, l] @ cx @ out
    return out


def fit_params(triples, g, restarts=60):
    """Circuit angles (len(triples), g+1, 2, 3) whose readout basis diagonalises each triple of commuting Paulis."""
    out = []
    for s, tr in enumerate(triples):
        best, bl = None, 1e9
        for r in range(restarts):
            p = joint.init_params(1, g, 1000 * s + r).clone().requires_grad_(True)
            opt = torch.optim.LBFGS([p], max_iter=300, tolerance_grad=1e-12, tolerance_change=1e-16, line_search_fn="strong_wolfe")
            def loss_fn():
                opt.zero_grad(); U = unitaries(p)[0]; l = 0
                for A in tr:
                    V = U @ torch.as_tensor(A) @ U.conj().T
                    l = l + (V - torch.diag_embed(torch.diagonal(V))).abs().pow(2).sum()
                l.backward(); return l
            opt.step(loss_fn); l = loss_fn().item()
            if l < bl: best, bl = p.detach().clone(), l
            if bl < 1e-20: break
        assert bl < 1e-14, f"triple {s} g={g}: loss {bl}"
        out.append(best)
    return torch.cat(out)


def designs():
    local9 = [(K(PA[a], I2), K(I2, PA[b]), K(PA[a], PA[b])) for a in "XYZ" for b in "XYZ"]
    J = json.load(open("results_ref/joint_k45.json")); t64 = lambda x: torch.tensor(x, dtype=torch.float64)
    mloc, mgate = fit_params(M.TRIPLES[:3], 0), fit_params(M.TRIPLES[3:], 1)
    d = {"local9": [fit_params(local9, 0)], "mub5": [mloc, mgate]}
    for s in range(3):
        d[f"old4_s{s}"] = [t64(J[f"joint/g=1/k=4/seed={s}/params"])]
    for i in range(5):                                   # MUB-5 without setting i
        keep_l = [j for j in range(3) if j != i]; keep_g = [j - 3 for j in range(3, 5) if j != i]
        d[f"mub4_drop{i}"] = [p for p in (mloc[keep_l], mgate[keep_g]) if len(p)]
    return d


def probs_d(rho, design, noise):
    return torch.cat([joint.probs_joint(rho, p.to(rho.device), noise) for p in design], 1)


def pinv_d(design):
    v = torch.cat([unitaries(p) for p in design])
    rows = torch.einsum("kma,kmb->kmab", v, v.conj()).reshape(-1, 16)
    tr = torch.eye(4, dtype=rows.dtype).reshape(1, -1)
    return torch.linalg.pinv(torch.cat([rows, tr])).to(DEV)


def gate_noise(e):
    return None if e == 0 else dict(e01=[0.0, 0.0], e10=[0.0, 0.0], esx=[e / 10, e / 10], ecr=e)


@torch.no_grad()
def evaluate(model, design, pv, rho, y, Ns, noise, seed=123):
    gen = torch.Generator(device=DEV).manual_seed(seed); res = {}
    for N in Ns:
        pred = [model(measure.multinomial_freqs(probs_d(rho[i:i + 20000], design, noise), N, gen), N, pv) > 0
                for i in range(0, len(rho), 20000)]
        res[N] = B.metrics(torch.cat(pred).cpu().numpy(), y.cpu().numpy())
    return res


def train(design, hybrid, noise, epochs, seed, data, bs=1024, lr=1e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    (rtr, ytr), (rva, yva) = data["train"], data["val"]
    k = sum(p.shape[0] for p in design); pv = pinv_d(design); design = [p.to(DEV) for p in design]
    model = M.Net(k, hybrid).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * math.ceil(len(rtr) / bs))
    best, state, t0 = -1, None, time.time()
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(rtr), device=DEV)
        for i in range(0, len(rtr), bs):
            idx = perm[i:i + bs]; N = T.N_LIST[np.random.randint(len(T.N_LIST))]
            f = M.gaussian_multinomial(probs_d(rtr[idx], design, noise), N)
            loss = nn.functional.binary_cross_entropy_with_logits(model(f, N, pv), ytr[idx])
            assert torch.isfinite(loss), "non-finite loss"
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if ep == 0:
            print(f"    first epoch {time.time()-t0:.1f}s", flush=True)
        if ep % 10 == 9 or ep == epochs - 1:
            model.eval(); m = np.mean([r["acc"] for r in evaluate(model, design, pv, rva, yva, T.N_LIST, noise, seed=7).values()])
            print(f"    ep {ep+1} val {m:.4f} ({time.time()-t0:.0f}s)", flush=True)
            if m > best: best, state = m, {a: b.clone() for a, b in model.state_dict().items()}
    model.load_state_dict(state); model.eval()
    return model, pv, design


def job_list():
    jobs = []
    for name in ["old4_s0", "old4_s1", "old4_s2"]:
        for seed in (0, 1):
            jobs.append(dict(part="A", design=name, hybrid=False, err=0.0, seed=seed))
    for i in range(5):
        jobs.append(dict(part="A", design=f"mub4_drop{i}", hybrid=False, err=0.0, seed=0))
    for e in (0.0, 0.01, 0.02, 0.03):
        for name in ("mub5", "local9"):
            jobs.append(dict(part="B", design=name, hybrid=True, err=e, seed=0))
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--worker", type=int, default=0); ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=80); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    if a.quick: a.epochs = 1
    D = designs(); data = {}
    for s in ("train", "val", "test_id", "test_ood", "test_hard"):
        r, y = M.load(s)
        if a.quick: r, y = r[:3000], y[:3000]
        data[s] = (r, y)
    Path("results").mkdir(exist_ok=True)
    out = Path(f"results/stage0_w{a.worker}{'_quick' if a.quick else ''}.json"); res = json.load(open(out)) if out.exists() else {}
    jobs = job_list()[a.worker::a.nworkers]
    if a.quick:
        J = job_list(); jobs = [J[a.worker], J[7 + a.worker], J[-1 - a.worker], J[-3 - a.worker]]
    print(f"worker {a.worker}: {len(jobs)} jobs on {DEV}", flush=True)
    for j in jobs:
        key = f"{j['part']}/{j['design']}/{'hybrid' if j['hybrid'] else 'plain'}/err={j['err']}/seed={j['seed']}"
        if f"{key}/done" in res: continue
        t0 = time.time(); noise = gate_noise(j["err"]); print(f"start {key}", flush=True)
        model, pv, design = train(D[j["design"]], j["hybrid"], noise, a.epochs, j["seed"], data)
        k = sum(p.shape[0] for p in design)
        for s in ("test_id", "test_ood", "test_hard"):
            r, y = data[s]
            if j["part"] == "A":
                for N, m in evaluate(model, design, pv, r, y, T.N_LIST, noise).items(): res[f"{key}/N={N}/{s}"] = m
            else:
                for Tt in TOTALS:
                    res[f"{key}/T={Tt}/{s}"] = evaluate(model, design, pv, r, y, [Tt // k], noise)[Tt // k]
        res[f"{key}/k"] = k; res[f"{key}/cnots"] = sum(p.shape[0] * (p.shape[1] - 1) for p in design)
        res[f"{key}/seconds"] = time.time() - t0; res[f"{key}/done"] = True
        json.dump(res, open(out, "w"), indent=1)
        show = f"N=100000/test_id" if j["part"] == "A" else "T=500000/test_id"
        print(f"done {key} {time.time()-t0:.0f}s acc[{show}]={res[f'{key}/{show}']['acc']:.4f}", flush=True)
