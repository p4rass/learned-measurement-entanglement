"""Stages P/B/C/D of the plan: train measurement settings theta + classifier w through the noisy simulator.
- Each batch: one random device snapshot from the noise library (train split) and a random copy budget N (log-uniform 10..1e5).
- Sampling: Gaussian with multinomial covariance; below 1000 copies, true multinomial forward + Gaussian gradient (straight-through).
- Schedule: warm-up (w only) -> joint (w every step, theta every `every` steps, own lr) -> freeze theta, retrain w from scratch.
- Hybrid features use a ridge least-squares state estimate rebuilt from the current theta.
- Test: held-out 2026 device snapshots (one snapshot per chunk of 1000 states), true multinomial, main budget B=40,000 total copies.
Fixed baselines = same script with learn=False.  Usage: python src/learn.py --plan pilot --worker 0 --nworkers 4 [--quick]"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))
import measure, baselines as B, joint, mub_learn as M, stage0 as S, noise_lib as NL

DEV = B.DEV
TESTS = ("test_id", "test_ood", "test_hard")


def ridge_pinv(design, lam=1e-6):
    v = torch.cat([S.unitaries(p) for p in design])
    rows = torch.einsum("kma,kmb->kmab", v, v.conj()).reshape(-1, 16)
    A = torch.cat([rows, torch.eye(4, dtype=rows.dtype, device=rows.device).reshape(1, -1)])
    AH = A.conj().T
    return torch.linalg.solve(AH @ A + lam * torch.eye(16, dtype=A.dtype, device=A.device), AH)


def sample_freqs(p, N, st=True):
    g = M.gaussian_multinomial(p, N)
    if st and N < 1000:
        m = measure.multinomial_freqs(p.detach().clamp(min=0), N)
        return g + (m - g).detach()
    return g


def rand_N(rng):
    return int(round(10 ** rng.uniform(1, 5)))


def make_init(name, k, seed, D0):
    if name.startswith("mub4_drop") or name in ("mub5", "local9"):
        return [p.clone() for p in D0[name]]
    if name.startswith("mubsub_"):                   # subset of MUB-5 settings, e.g. mubsub_034 (0-2 local, 3-4 one CNOT)
        idx = [int(c) for c in name[7:]]; loc, gate = D0["mub5"]
        return [p for p in (loc[[i for i in idx if i < 3]], gate[[i - 3 for i in idx if i >= 3]]) if len(p)]
    if name == "random_g1":
        return [joint.init_params(k, 1, seed)]
    if name == "random_mixed":                       # half local, half one-CNOT
        return [joint.init_params(k // 2, 0, seed), joint.init_params(k - k // 2, 1, seed + 100)]
    raise ValueError(name)


@torch.no_grad()
def evaluate(model, design, rho, y, Ns, split="test", seed=123, chunk=1000):
    rng = np.random.default_rng(seed); gen = torch.Generator(device=DEV).manual_seed(seed)
    pv = ridge_pinv(design); res = {}
    noises = [NL.sample(split, rng) if split else None for _ in range(0, len(rho), chunk)]
    for N in Ns:
        pred = []
        for c, i in enumerate(range(0, len(rho), chunk)):
            p = S.probs_d(rho[i:i + chunk], design, noises[c])
            pred.append(model(measure.multinomial_freqs(p, N, gen), N, pv) > 0)
        res[N] = B.metrics(torch.cat(pred).cpu().numpy(), y.cpu().numpy())
    return res


def fit(design, learn, hybrid, epochs, warm, every, seed, data, noisy=True, st=True, bs=1024, lr=1e-3, lr_ang=1e-3, log=""):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    (rtr, ytr), (rva, yva) = data["train"], data["val"]
    k = sum(p.shape[0] for p in design)
    par = [nn.Parameter(p.clone().to(DEV), requires_grad=learn) for p in design]
    model = M.Net(k, hybrid).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = math.ceil(len(rtr) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
    opt_a = torch.optim.Adam(par, lr=lr_ang) if learn else None
    best, state, t0, step = -1, None, time.time(), 0
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(rtr), device=DEV); lsum, ln = 0.0, 0
        move = learn and ep >= warm
        for i in range(0, len(rtr), bs):
            idx = perm[i:i + bs]; N = rand_N(rng); noise = NL.sample("train", rng) if noisy else None
            do_ang = move and step % every == 0
            pv = ridge_pinv(par) if (hybrid and do_ang) else ridge_pinv([p.detach() for p in par])
            f = sample_freqs(S.probs_d(rtr[idx], par if do_ang else [p.detach() for p in par], noise), N, st)
            loss = nn.functional.binary_cross_entropy_with_logits(model(f, N, pv), ytr[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at ep {ep} step {step}")
            opt.zero_grad()
            if do_ang: opt_a.zero_grad()
            loss.backward(); opt.step(); sched.step()
            if do_ang: opt_a.step()
            step += 1; lsum += loss.item(); ln += 1
        if ep == 0:
            print(f"    {log} first epoch {time.time()-t0:.1f}s", flush=True)
        if ep % 5 == 4 or ep == epochs - 1:
            model.eval(); d = [p.detach() for p in par]
            m = np.mean([r["acc"] for r in evaluate(model, d, rva, yva, [100, 1000, 10000], "val" if noisy else None, seed=7).values()])
            print(f"    {log} ep {ep+1} train_loss {lsum/ln:.4f} val_acc {m:.4f} ({time.time()-t0:.0f}s)", flush=True)
            if m > best: best, state = m, ({a: b.clone() for a, b in model.state_dict().items()}, d)
    model.load_state_dict(state[0]); model.eval()
    return model, state[1], best, time.time() - t0


PLANS = {
    # pilot: timing and run-to-run spread at the main setting k=4 (fixed MUB subset vs learned from it vs learned from random)
    "pilot": [dict(init=i, learn=l, seed=s, k=4) for s in (0, 1) for i, l in
              (("mub4_drop{best}", False), ("mub4_drop{best}", True), ("random_mixed", True), ("random_g1", True))],
    # main k=4 test (Stages B+C+D): fixed baselines vs learned; final classifier always trained `--retrain` epochs on frozen settings
    "main": [dict(init=f"mub4_drop{i}", learn=False, seed=s, k=4) for i in range(5) for s in (0, 1)]
            + [dict(init="random_mixed", learn=False, seed=s, k=4) for s in (0, 1)]
            + [dict(init="mub4_drop{best}", learn=True, seed=s, k=4) for s in range(10)]
            + [dict(init=f"mub4_drop{i}", learn=True, seed=s, k=4) for i in (0, 1) for s in (0, 1)]
            + [dict(init="random_mixed", learn=True, seed=s, k=4) for s in range(4)],
    # device-specific: train AND test on one known device snapshot (uneven readout / high gate error / typical) + extra fixed seeds
    "device": [dict(init=f"mub4_drop{d}", learn=l, seed=s, k=4, device=dev)
               for dev in ("uneven_readout", "high_gate", "typical") for d, seeds in (("{best}", (0, 1, 2)), (3, (0,)))
               for l in (False, True) for s in seeds]
              + [dict(init="mub4_drop{best}", learn=False, seed=s, k=4) for s in range(2, 10)],
    # k = 2, 3. Phase 1: every MUB-5 subset, fixed (brute-force best fixed design). Phase 2: learned vs best subset.
    "ksmall_fixed": [dict(init="mubsub_" + "".join(map(str, c)), learn=False, seed=0, k=len(c))
                     for r in (2, 3) for c in __import__("itertools").combinations(range(5), r)],
    "ksmall_learn": [dict(init=f"mubsub_{{best{k}}}", learn=l, seed=s, k=k) for k in (2, 3)
                     for l, seeds in ((True, range(5)), (False, range(1, 5))) for s in seeds]
                    + [dict(init=i, learn=True, seed=s, k=k) for k in (2, 3) for i in ("random_g1", "random_mixed") for s in (0, 1)],
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--plan", default="pilot"); ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--every", type=int, default=4); ap.add_argument("--retrain", type=int, default=20); ap.add_argument("--best_drop", type=int, default=0)
    ap.add_argument("--budget", type=int, default=40000); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--best2", default="34"); ap.add_argument("--best3", default="034")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); a = ap.parse_args()
    if a.quick: a.epochs, a.warm, a.retrain = 2, 1, 1
    D0 = S.designs(); data = {}
    for s in ("train", "val") + TESTS:
        r, y = M.load(s)
        if a.quick: r, y = r[:4000], y[:4000]
        data[s] = (r, y)
    Path("results").mkdir(exist_ok=True)
    sh = f"_s{a.shard}" if a.nshards > 1 else ""
    out = Path(f"results/learn_{a.plan}{sh}_w{a.worker}{'_quick' if a.quick else ''}.json"); res = json.load(open(out)) if out.exists() else {}
    jobs = [dict(j, init=j["init"].format(best=a.best_drop, best2=a.best2, best3=a.best3)) for j in PLANS[a.plan]]
    jobs = jobs[a.shard::a.nshards][a.worker::a.nworkers]
    if a.quick: jobs = jobs[:2]
    print(f"worker {a.worker}: {len(jobs)} jobs on {DEV}", flush=True)
    import pick_devices
    DEVICES = pick_devices.pick() if any("device" in j for j in jobs) else {}
    for j in jobs:
        dev = j.get("device")
        key = f"{a.plan}/{dev + '/' if dev else ''}k={j['k']}/{j['init']}/{'learned' if j['learn'] else 'fixed'}/seed={j['seed']}"
        if f"{key}/done" in res: continue
        NL.FIXED = DEVICES[dev] if dev else None
        if dev: res[f"{key}/snapshot"] = DEVICES[dev]
        print(f"start {key}", flush=True); t0 = time.time()
        design = make_init(j["init"], j["k"], j["seed"], D0); init = [p.clone() for p in design]
        ep_fit = a.epochs if (j["learn"] or not a.retrain) else a.retrain   # fixed designs: same classifier budget as the final retrain
        model, design, val, t_fit = fit(design, j["learn"], True, ep_fit, a.warm, a.every, j["seed"], data, log=key)
        if j["learn"] and a.retrain:                     # Stage D: freeze theta, retrain w from scratch with true sampling
            model, _, val, t_re = fit(design, False, True, a.retrain, 0, 1, j["seed"] + 1000, data, st=True, log=key + " retrain")
            res[f"{key}/t_retrain"] = t_re
        k = sum(p.shape[0] for p in design)
        for s in TESTS:
            r, y = data[s]
            ev = evaluate(model, design, r, y, sorted({100, 1000, 10000, a.budget // k}))
            for N, m in ev.items(): res[f"{key}/N={N}/{s}"] = m
            res[f"{key}/B={a.budget}/{s}"] = ev[a.budget // k]
        res[f"{key}/val"] = val; res[f"{key}/t_fit"] = t_fit; res[f"{key}/epochs"] = a.epochs
        res[f"{key}/moved"] = float(sum((p.cpu() - q).abs().max() for p, q in zip(design, init)))   # 0 for fixed designs
        res[f"{key}/params"] = [p.cpu().tolist() for p in design]; res[f"{key}/done"] = True
        json.dump(res, open(out, "w"), indent=1)
        print(f"done {key} {time.time()-t0:.0f}s B={a.budget}: id {res[f'{key}/B={a.budget}/test_id']['acc']:.4f} "
              f"ood {res[f'{key}/B={a.budget}/test_ood']['acc']:.4f} hard {res[f'{key}/B={a.budget}/test_hard']['acc']:.4f}", flush=True)
