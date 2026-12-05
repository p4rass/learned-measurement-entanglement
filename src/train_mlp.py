"""Step 4/5: MLP classifier on measurement frequencies for a given set of (fixed) settings.
Input = k*4 frequencies + log10 N. Training sees a mix of copy budgets N; fresh shot noise every batch.
Usage: python src/train_mlp.py [--settings all9] [--epochs 40]"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))
import thermal, measure, baselines as B

DEV = B.DEV
N_LIST = [10, 30, 100, 300, 1000, 10**4, 10**5]


class MLP(nn.Module):
    def __init__(self, k, hidden=512, depth=4, scale="plain"):
        super().__init__()
        self.scale = scale
        layers, d = [], k * 4 + 1
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]; d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, f, N):
        c = math.sqrt(N) if self.scale == 'sqrtN' else 4.0
        x = torch.cat([(f.flatten(1) - 0.25) * c, torch.full((len(f), 1), math.log10(N) - 3, device=f.device, dtype=f.dtype)], 1)
        return self.net(x).squeeze(1)  # input scaled by sqrt(N): ~unit-variance noise at every budget


def precompute(split, angles):
    d = B.load(split)
    out = []
    for i in range(0, len(d["rho"]), 20000):
        r = torch.from_numpy(d["rho"][i:i + 20000]).to(DEV)
        out.append(measure.probs(r, angles.to(DEV)))
    return torch.cat(out), torch.from_numpy(d["label"]).float().to(DEV), d["family"]


@torch.no_grad()
def evaluate(model, probs, y, Ns=N_LIST, seed=123):
    g = torch.Generator(device=DEV).manual_seed(seed)
    res = {}
    for N in Ns:
        pred = torch.cat([model(measure.multinomial_freqs(probs[i:i + 20000], N, g).float(), N) > 0 for i in range(0, len(probs), 20000)])
        res[N] = B.metrics(pred.cpu().numpy(), y.cpu().numpy())
    return res


def train(angles, epochs=60, bs=1024, lr=1e-3, seed=0, verbose=True, hidden=512, depth=4, scale="plain"):
    torch.manual_seed(seed)
    Ptr, ytr, _ = precompute("train", angles)
    Pva, yva, _ = precompute("val", angles)
    k = angles.shape[0]
    model = MLP(k, hidden, depth, scale).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(Ptr) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Ptr), device=DEV)
        for i in range(0, len(Ptr), bs):
            idx = perm[i:i + bs]; N = N_LIST[np.random.randint(len(N_LIST))]
            f = measure.multinomial_freqs(Ptr[idx], N).float()
            loss = nn.functional.binary_cross_entropy_with_logits(model(f, N), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        thermal.guard()
        if ep % 5 == 4 or ep == epochs - 1:
            model.eval(); v = evaluate(model, Pva, yva, seed=7); m = np.mean([r["acc"] for r in v.values()])
            if verbose: print(f"ep {ep+1} loss {loss.item():.3f} val mean-acc {m:.4f}", flush=True)
            if m > best: best, best_state = m, {k_: v_.clone() for k_, v_ in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=60); a = ap.parse_args()
    angles = measure.pauli_settings()
    t0 = time.time(); model = train(angles, a.epochs)
    out = {}
    for s in ("test_id", "test_ood"):
        P, y, _ = precompute(s, angles)
        for N, r in evaluate(model, P, y).items():
            out[f"mlp9/N={N}/{s}"] = r
            print(f"{s:9s} N={N:<6d} acc={r['acc']:.3f} fp={r['fp']:.3f} fn={r['fn']:.3f}")
    json.dump(out, open("results/mlp9_step4.json", "w"), indent=1)
    print(f"{time.time()-t0:.0f}s")
