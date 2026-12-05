"""Does learning improve on the textbook design? Fixed MUB-5 vs learnable settings started AT MUB-5.
Both: same classifier, same epochs, same training noise (Gaussian with the exact multinomial covariance), tested with true multinomial.
Hybrid + learnable: the state estimate is rebuilt from the current settings at every step, so gradients reach the settings through it too.
All 5 settings use the g=1 circuit (1 CNOT each), so learnable = 5 CNOTs; fixed MUB-5 only needs 2 (3 settings are local).
Usage: python src/mub_learn.py [--epochs 80] [--seeds 0 1 2] [--tag mub_learn]    (results/<tag>.json, resumable)"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))
import thermal, measure, baselines as B, train_mlp as T, joint, design_check as D
torch.set_default_device("cpu")

DEV = B.DEV
TESTS = ("test_id", "test_ood", "test_hard")
I2, (X, Y, Z) = np.eye(2, dtype=complex), B.SIG
K = lambda a, b: np.kron(a, b).astype(np.complex128)
TRIPLES = [(K(X, I2), K(I2, X), K(X, X)), (K(Y, I2), K(I2, Y), K(Y, Y)), (K(Z, I2), K(I2, Z), K(Z, Z)),
           (K(X, Y), K(Y, Z), K(Z, X)), (K(Y, X), K(Z, Y), K(X, Z))]


def unitaries(par):
    """par (k, g+1, 2, 3) -> (k,4,4), differentiable, on par's device."""
    L = joint.layer_unitary(par); cx = joint.CX.to(par.device); out = L[:, 0]
    for l in range(1, par.shape[1]):
        out = L[:, l] @ cx @ out
    return out


def diag_weight(par):
    """(k,): 1 = this setting still measures its 3 MUB Paulis perfectly."""
    U = unitaries(par); out = []
    for s, tr in enumerate(TRIPLES):
        w = 0
        for A in tr:
            V = U[s] @ torch.as_tensor(A, device=par.device) @ U[s].conj().T
            w = w + (torch.diagonal(V).abs() ** 2).sum() / 4
        out.append(w / 3)
    return torch.stack(out)


def mub_params(g=1, restarts=40):
    """Find circuit angles whose readout basis is each MUB setting."""
    out = []
    for s in range(5):
        best, bl = None, 1e9
        for r in range(restarts):
            p = joint.init_params(1, g, 1000 * s + r).clone().requires_grad_(True)
            opt = torch.optim.LBFGS([p], max_iter=300, tolerance_grad=1e-12, tolerance_change=1e-16, line_search_fn="strong_wolfe")
            def loss_fn():
                opt.zero_grad(); U = unitaries(p)[0]; l = 0
                for A in TRIPLES[s]:
                    V = U @ torch.as_tensor(A) @ U.conj().T
                    l = l + (V - torch.diag_embed(torch.diagonal(V))).abs().pow(2).sum()
                l.backward(); return l
            opt.step(loss_fn); l = loss_fn().item()                     # step() returns the loss BEFORE optimising
            if l < bl: best, bl = p.detach().clone(), l
            if bl < 1e-20: break
        assert bl < 1e-14, f"setting {s}: loss {bl}"
        out.append(best)
    return torch.cat(out)


def pinv_of(par):
    """Least-squares map (16, 4k+1) from frequencies + trace row to the state, differentiable."""
    v = unitaries(par)
    rows = torch.einsum("kma,kmb->kmab", v, v.conj()).reshape(-1, 16)
    tr = torch.eye(4, dtype=rows.dtype, device=rows.device).reshape(1, -1)
    return torch.linalg.pinv(torch.cat([rows, tr]))


def amplification(par):
    pv = pinv_of(par)
    return float(par.shape[0] * (pv.abs() ** 2).sum())


def gaussian_multinomial(p, N):
    """Gaussian noise with the exact multinomial covariance (frequencies still sum to 1)."""
    z = torch.sqrt(p.clamp(min=1e-9)) * torch.randn_like(p)
    return p + (z - p * z.sum(-1, keepdim=True)) / math.sqrt(N)


class Net(nn.Module):
    def __init__(self, k, hybrid, hidden=512, depth=4):
        super().__init__()
        self.hybrid = hybrid; d = 4 * k + 1 + (8 if hybrid else 0); layers = []
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]; d = hidden
        self.net = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, f, N, pinv):
        """f: float64 frequencies (B,k,4)."""
        x = [((f.flatten(1) - 0.25) * 4).float(), torch.full((len(f), 1), math.log10(N) - 3, device=f.device, dtype=torch.float32)]
        if self.hybrid:
            y = torch.cat([f.reshape(len(f), -1), torch.ones(len(f), 1, dtype=torch.float64, device=f.device)], 1).to(torch.complex128)
            r = (y @ pinv.T).reshape(-1, 4, 4); r = 0.5 * (r + r.conj().transpose(-1, -2))
            pt = r.reshape(-1, 2, 2, 2, 2).permute(0, 1, 4, 3, 2).reshape(-1, 4, 4)
            e = torch.cat([torch.linalg.eigvalsh(pt[i:i + 1024]) for i in range(0, len(pt), 1024)])
            x += [(e * 4).float(), torch.asinh(e * math.sqrt(N)).float()]
        return self.net(torch.cat(x, 1)).squeeze(1)


@torch.no_grad()
def evaluate(model, par, rho, y, Ns=T.N_LIST, seed=123):
    gen = torch.Generator(device=DEV).manual_seed(seed); pv = pinv_of(par); res = {}
    for N in Ns:
        pred = [model(measure.multinomial_freqs(joint.probs_joint(rho[i:i + 20000], par, None), N, gen), N, pv) > 0 for i in range(0, len(rho), 20000)]
        res[N] = B.metrics(torch.cat(pred).cpu().numpy(), y.cpu().numpy())
    return res


def load(split):
    d = B.load(split)
    return torch.from_numpy(d["rho"]).to(DEV), torch.from_numpy(d["label"]).float().to(DEV)


def train(init, hybrid, learn, epochs, seed, bs=1024, lr=1e-3, lr_ang=3e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    rtr, ytr = load("train"); rva, yva = load("val")
    par = nn.Parameter(init.clone().to(DEV), requires_grad=learn); model = Net(init.shape[0], hybrid).to(DEV)
    groups = [{"params": model.parameters(), "lr": lr, "weight_decay": 1e-4}] + ([{"params": [par], "lr": lr_ang, "weight_decay": 0}] if learn else [])
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=epochs * math.ceil(len(rtr) / bs))
    best, state = -1, None; pv_fixed = pinv_of(par.detach())
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(rtr), device=DEV)
        for i in range(0, len(rtr), bs):
            idx = perm[i:i + bs]; N = T.N_LIST[np.random.randint(len(T.N_LIST))]
            pv = pinv_of(par) if learn and hybrid else pv_fixed
            f = gaussian_multinomial(joint.probs_joint(rtr[idx], par, None), N)
            loss = nn.functional.binary_cross_entropy_with_logits(model(f, N, pv), ytr[idx])
            assert torch.isfinite(loss), "non-finite loss"
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        thermal.guard()
        if ep % 10 == 9 or ep == epochs - 1:
            model.eval(); m = np.mean([r["acc"] for r in evaluate(model, par.detach(), rva, yva, seed=7).values()])
            print(f"  hybrid={hybrid} learn={learn} seed={seed} ep {ep+1} val {m:.4f} amp {amplification(par.detach()):.1f} weight {diag_weight(par.detach()).mean():.4f}", flush=True)
            if m > best: best, state = m, ({a: b.clone() for a, b in model.state_dict().items()}, par.detach().clone())
    model.load_state_dict(state[0]); model.eval()
    return model, state[1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=80); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="mub_learn"); ap.add_argument("--cool", type=int, default=45); a = ap.parse_args()
    init = mub_params()
    ref = D.design_A(D.mub5())
    print("MUB-5 circuit: amplification", round(amplification(init), 2), "weight", diag_weight(init).min().item(), "| direct", round(float(5 * (np.abs(np.linalg.pinv(ref)) ** 2).sum()), 2), flush=True)
    assert abs(amplification(init) - 75.56) < 0.05 and diag_weight(init).min() > 1 - 1e-9
    out = Path(f"results/{a.tag}.json"); res = json.load(open(out)) if out.exists() else {}
    tests = {s: load(s) for s in TESTS}
    for seed in a.seeds:
        for hybrid in (False, True):
            for learn in (False, True):
                key = f"{'hybrid' if hybrid else 'plain'}/{'learned' if learn else 'fixed'}/seed={seed}"
                if f"{key}/params" in res: continue
                thermal.guard(); t0 = time.time(); model, par = train(init, hybrid, learn, a.epochs, seed)
                for s, (r, y) in tests.items():
                    for N, m in evaluate(model, par, r, y).items(): res[f"{key}/N={N}/{s}"] = m
                res[f"{key}/params"] = par.cpu().tolist(); res[f"{key}/amp"] = amplification(par); res[f"{key}/weight"] = diag_weight(par).tolist()
                json.dump(res, open(out, "w"), indent=1)
                print(f"{key} done {time.time()-t0:.0f}s id@1e5={res[f'{key}/N=100000/test_id']['acc']:.4f} hard@1e5={res[f'{key}/N=100000/test_hard']['acc']:.4f} amp={res[f'{key}/amp']:.1f}", flush=True)
                time.sleep(a.cool)
