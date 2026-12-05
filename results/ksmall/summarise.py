"""k=2,3: learned vs best fixed MUB subset (picked by val). B=40,000 total copies, 2026 device noise. Accuracy %, Welch 95% CI."""
import json, glob, os, collections
import numpy as np
from scipy import stats
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R = {}
for f in glob.glob("learn_ksmall_*.json"):
    R.update(json.load(open(f)))
TESTS = ("test_id", "test_ood", "test_hard")
BEST = {2: "mubsub_34", 3: "mubsub_234"}
G = collections.defaultdict(list)
for k in (x[:-5] for x in R if x.endswith("/done")):
    plan, init, kind, _ = k.split("/")
    kk = 2 if init in ("mubsub_34",) or (init.startswith("mubsub_") and len(init) == 9) else None
    kk = len(init) - 7 if init.startswith("mubsub_") else len(R[k + "/params"][0]) + (len(R[k + "/params"][1]) if len(R[k + "/params"]) > 1 else 0)
    if plan == "ksmall_fixed" and init != BEST.get(kk):
        continue
    G[(kk, init if init.startswith("random") else "best_mub", kind)].append(k)
acc = lambda k, s: 100 * R[f"{k}/B=40000/{s}"]["acc"]
v = lambda g, s: [acc(k, s) for k in G[g]]

def ci(x, y):
    d = np.mean(x) - np.mean(y); vx, vy = np.var(x, ddof=1) / len(x), np.var(y, ddof=1) / len(y)
    se = np.sqrt(vx + vy); df = se ** 4 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1)); h = stats.t.ppf(0.975, df) * se
    return d, d - h, d + h

print(f"{'k':>2s} {'start':13s} {'kind':8s} n  " + "  ".join(f"{s[5:]:>11s}" for s in TESTS) + "  moved")
for g in sorted(G):
    sd = lambda s: np.std(v(g, s), ddof=1) if len(G[g]) > 1 else 0
    print(f"{g[0]:2d} {g[1]:13s} {g[2]:8s} {len(G[g]):2d}  " + "  ".join(f"{np.mean(v(g, s)):5.1f}+/-{sd(s):3.1f}" for s in TESTS)
          + f"  {np.mean([R[k + '/moved'] for k in G[g]]):.3f}")
print("\nlearned - fixed (best MUB subset), 95% CI:")
for kk in (2, 3):
    for start in ("best_mub", "random_g1", "random_mixed"):
        a, b = (kk, start, "learned"), (kk, "best_mub", "fixed")
        if a in G and len(G[a]) > 1:
            print(f"  k={kk} {start:13s} " + "  ".join(f"{s[5:]} {d:+.2f} [{lo:+.2f},{hi:+.2f}]" for s in TESTS for d, lo, hi in [ci(v(a, s), v(b, s))]))
