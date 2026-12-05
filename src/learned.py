"""Step 6: learned measurement layer. Angles (k settings x 2 qubits x (theta,phi)) + MLP trained end to end.
Training: Gaussian shot noise (differentiable). Testing: true multinomial. One model per (k, seed), trained on a mix of N.
Usage: python src/learned.py [--ks 1 2 3 4 5 6] [--seeds 0 1] [--epochs 40]   (resumable, cooling pauses)"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))
import thermal, measure, baselines as B, train_mlp as T

DEV = B.DEV


def random_angles(k, seed):
    g = torch.Generator().manual_seed(1000 + seed)
    v = torch.randn(k, 2, 3, generator=g, dtype=torch.float64); v /= v.norm(dim=-1, keepdim=True)
    return torch.stack([torch.acos(v[..., 2]), torch.atan2(v[..., 1], v[..., 0])], -1)


def load_rho(split):
    d = B.load(split)
    return torch.from_numpy(d["rho"]).to(DEV), torch.from_numpy(d["label"]).float().to(DEV)


@torch.no_grad()
def evaluate(model, angles, rho, y, Ns=T.N_LIST, seed=123):
    g = torch.Generator(device=DEV).manual_seed(seed); res = {}
    for N in Ns:
        pred = []
        for i in range(0, len(rho), 20000):
            p = measure.probs(rho[i:i + 20000], angles)
            pred.append(model(measure.multinomial_freqs(p, N, g).float(), N) > 0)
        res[N] = B.metrics(torch.cat(pred).cpu().numpy(), y.cpu().numpy())
    return res


def train(k, seed, epochs=40, bs=1024, lr=1e-3, lr_ang=1e-2, init=None):
    torch.manual_seed(seed); np.random.seed(seed)
    rtr, ytr = load_rho("train"); rva, yva = load_rho("val")
    ang = nn.Parameter((random_angles(k, seed) if init is None else init.clone()).to(DEV))
    model = T.MLP(k, 512, 4).to(DEV)
    opt = torch.optim.AdamW([{"params": model.parameters(), "lr": lr, "weight_decay": 1e-4},
                             {"params": [ang], "lr": lr_ang, "weight_decay": 0}])
    steps = epochs * math.ceil(len(rtr) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, lr_ang], total_steps=steps)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(rtr), device=DEV)
        for i in range(0, len(rtr), bs):
            idx = perm[i:i + bs]; N = T.N_LIST[np.random.randint(len(T.N_LIST))]
            f = measure.gaussian_freqs(measure.probs(rtr[idx], ang), N).float()
            loss = nn.functional.binary_cross_entropy_with_logits(model(f, N), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        thermal.guard()
        if ep % 5 == 4 or ep == epochs - 1:
            model.eval(); v = evaluate(model, ang.detach(), rva, yva, seed=7); m = np.mean([r["acc"] for r in v.values()])
            print(f"  k={k} seed={seed} ep {ep+1} val {m:.4f}", flush=True)
            if m > best: best, best_state = m, ({a: b.clone() for a, b in model.state_dict().items()}, ang.detach().clone())
    model.load_state_dict(best_state[0]); model.eval()
    return model, best_state[1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--lr-ang", type=float, default=1e-2)
    ap.add_argument("--init", default="random", choices=["random", "pauli"]); ap.add_argument("--tag", default="step6"); ap.add_argument("--cool", type=int, default=30)
    a = ap.parse_args()
    OUT = Path(f"results/learned_{a.tag}.json")
    best = json.load(open("results/fixed_step5.json")) if a.init == "pauli" else None
    res = json.load(open(OUT)) if OUT.exists() else {}
    tests = {s: load_rho(s) for s in ("test_id", "test_ood")}
    for k in a.ks:
        for seed in a.seeds:
            key = f"learned/k={k}/seed={seed}"
            if f"{key}/N=10/test_id" in res: continue
            t0 = time.time(); init = measure.pauli_settings([('XYZ'[r_], 'XYZ'[c_]) for r_, c_ in best[f'best_subset/k={k}']]) if best else None
            model, ang = train(k, seed, a.epochs, lr_ang=a.lr_ang, init=init)
            for s, (r, y) in tests.items():
                for N, m in evaluate(model, ang, r, y).items(): res[f"{key}/N={N}/{s}"] = m
            res[f"{key}/angles"] = ang.cpu().tolist(); json.dump(res, open(OUT, "w"), indent=1)
            print(f"{key} done {time.time()-t0:.0f}s  id@1e5={res[f'{key}/N=100000/test_id']['acc']:.3f}", flush=True)
            time.sleep(a.cool)
