"""Step 9 (new decision 2026-11-05): measurement settings WITH entangling gates.
A setting = circuit of (g+1) single-qubit layers (3 angles per qubit, Rz-Ry-Rz) separated by g CNOTs, then read both qubits in the
standard (computational) basis -> 4 outcome probabilities. g=0: local only; g=3: any 2-qubit rotation. Cost = g CNOTs per setting.
Noise (optional, module measure.NOISE): depolarising error after each single-qubit layer (2 sx gates) and each CNOT (ecr error), + readout.
Usage: python src/joint.py --ks 1 2 3 6 --gs 1 2 3 --seeds 0 [--noise median] [--tag x]"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))
import thermal, measure, baselines as B, train_mlp as T, learned as L

DEV = B.DEV
CX = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=torch.complex128)


def _rz(t):
    return torch.diag_embed(torch.stack([torch.exp(-0.5j * t), torch.exp(0.5j * t)], -1))


def _ry(t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(torch.complex128)


def layer_unitary(p):
    """p (..., 2 qubits, 3 angles) -> (..., 4, 4) = U(qubit A) x U(qubit B)."""
    u = _rz(p[..., 0]) @ _ry(p[..., 1]) @ _rz(p[..., 2])             # (..., 2 qubits, 2, 2)
    return torch.einsum("...ij,...kl->...ikjl", u[..., 0, :, :], u[..., 1, :, :]).reshape(*p.shape[:-2], 4, 4)


def _depol_1q(rho, p, q):
    """single-qubit depolarising (prob p) on qubit q (0=A, 1=B) of rho (..., 4, 4)."""
    r = rho.reshape(*rho.shape[:-2], 2, 2, 2, 2)                      # indices a b a' b'
    I2 = torch.eye(2, dtype=rho.dtype, device=rho.device) / 2
    if q == 0:
        red = torch.einsum("...abad->...bd", r)                       # trace out A
        mix = torch.einsum("ac,...bd->...abcd", I2, red)
    else:
        red = torch.einsum("...abcb->...ac", r)                       # trace out B
        mix = torch.einsum("bd,...ac->...abcd", I2, red)
    return (1 - p) * rho + p * mix.reshape(rho.shape)


def probs_joint(rho, params, noise="default"):
    """rho (B,4,4); params (k, g+1, 2, 3) -> outcome probabilities (B,k,4), index 2a+b."""
    noise = measure.NOISE if noise == "default" else noise
    k, nl = params.shape[0], params.shape[1]
    U = layer_unitary(params).to(rho.device)                          # (k, nl, 4, 4)
    cx = CX.to(rho.device)
    r = rho.to(torch.complex128)[:, None].expand(-1, k, -1, -1)       # (B,k,4,4)
    for l in range(nl):
        Ul = U[:, l][None]
        r = Ul @ r @ Ul.conj().transpose(-1, -2)
        if noise is not None:
            for q in (0, 1):
                r = _depol_1q(r, 3.0 * noise["esx"][q], q)            # ~2 sx gates per layer, depol prob 1.5 * eps each
        if l < nl - 1:
            r = cx @ r @ cx.T
            if noise is not None:
                p2 = 4 / 3 * noise["ecr"]
                r = (1 - p2) * r + p2 * torch.eye(4, dtype=r.dtype, device=r.device) / 4
    p = torch.diagonal(r, dim1=-2, dim2=-1).real.clamp(min=0)         # (B,k,4)
    if noise is not None:                                            # readout confusion per qubit
        C = [torch.tensor([[1 - noise["e01"][q], noise["e10"][q]], [noise["e01"][q], 1 - noise["e10"][q]]], dtype=p.dtype, device=p.device) for q in (0, 1)]
        p = torch.einsum("ia,jb,nkab->nkij", C[0], C[1], p.reshape(-1, k, 2, 2)).reshape(-1, k, 4)
    return p


def init_params(k, g, seed):
    gen = torch.Generator().manual_seed(2000 + seed)
    return (torch.rand(k, g + 1, 2, 3, generator=gen, dtype=torch.float64) * 2 - 1) * math.pi


@torch.no_grad()
def evaluate(model, params, rho, y, Ns=T.N_LIST, seed=123, noise="default"):
    gen = torch.Generator(device=DEV).manual_seed(seed); res = {}
    for N in Ns:
        pred = [model(measure.multinomial_freqs(probs_joint(rho[i:i + 20000], params, noise), N, gen).float(), N) > 0
                for i in range(0, len(rho), 20000)]
        res[N] = B.metrics(torch.cat(pred).cpu().numpy(), y.cpu().numpy())
    return res


def train(k, g, seed, epochs=80, bs=1024, lr=1e-3, lr_ang=3e-3, verbose=True):
    """lr_ang=0 -> random FIXED joint settings (baseline: only the classifier is trained)."""
    torch.manual_seed(seed); np.random.seed(seed)
    rtr, ytr = L.load_rho("train"); rva, yva = L.load_rho("val")
    par = nn.Parameter(init_params(k, g, seed).to(DEV)); model = T.MLP(k, 512, 4).to(DEV)
    opt = torch.optim.AdamW([{"params": model.parameters(), "lr": lr, "weight_decay": 1e-4},
                             {"params": [par], "lr": lr_ang, "weight_decay": 0}])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, lr_ang], total_steps=epochs * math.ceil(len(rtr) / bs))
    best, best_state = -1, None
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(rtr), device=DEV)
        for i in range(0, len(rtr), bs):
            idx = perm[i:i + bs]; N = T.N_LIST[np.random.randint(len(T.N_LIST))]
            f = measure.gaussian_freqs(probs_joint(rtr[idx], par), N).float()
            loss = nn.functional.binary_cross_entropy_with_logits(model(f, N), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        thermal.guard()
        if ep % 10 == 9 or ep == epochs - 1:
            model.eval(); v = evaluate(model, par.detach(), rva, yva, seed=7); m = np.mean([r["acc"] for r in v.values()])
            if verbose:
                print(f"  k={k} g={g} seed={seed} ep {ep+1} val {m:.4f}", flush=True)
            if m > best:
                best, best_state = m, ({a: b.clone() for a, b in model.state_dict().items()}, par.detach().clone())
    model.load_state_dict(best_state[0]); model.eval()
    return model, best_state[1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 6]); ap.add_argument("--gs", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0]); ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--freeze", action="store_true", help="random fixed joint settings (no angle learning)")
    ap.add_argument("--noise", default=None); ap.add_argument("--tag", default="joint"); ap.add_argument("--cool", type=int, default=30)
    a = ap.parse_args(); measure.set_noise(a.noise)
    OUT = Path(f"results/{a.tag}.json"); res = json.load(open(OUT)) if OUT.exists() else {}
    tests = {s: L.load_rho(s) for s in ("test_id", "test_ood")}
    for k in a.ks:
        for g in a.gs:
            for seed in a.seeds:
                key = f"joint/g={g}/k={k}/seed={seed}"
                if f"{key}/N=10/test_id" in res:
                    continue
                thermal.guard(); t0 = time.time(); model, par = train(k, g, seed, a.epochs, lr_ang=0.0 if a.freeze else 3e-3)
                for s, (r, y) in tests.items():
                    for N, m in evaluate(model, par, r, y).items():
                        res[f"{key}/N={N}/{s}"] = m
                res[f"{key}/params"] = par.cpu().tolist(); json.dump(res, open(OUT, "w"), indent=1)
                print(f"{key} done {time.time()-t0:.0f}s id@1e5={res[f'{key}/N=100000/test_id']['acc']:.3f} "
                      f"ood@1e5={res[f'{key}/N=100000/test_ood']['acc']:.3f}", flush=True)
                time.sleep(a.cool)
