"""Device-specific k=4 + main test redone with 10 fixed seeds. Accuracy %, B=40,000, mean +/- sd, Welch 95% CI of differences."""
import json, glob, os, collections
import numpy as np
from scipy import stats
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R = {}
for f in glob.glob("learn_device_w*.json"):
    R.update(json.load(open(f)))
M = {}
for f in glob.glob("../main_k4/learn_main_w*.json"):
    M.update(json.load(open(f)))
TESTS = ("test_id", "test_ood", "test_hard")
acc = lambda D, k, s: 100 * D[f"{k}/B=40000/{s}"]["acc"]
G = collections.defaultdict(list)
for k in (x[:-5] for x in R if x.endswith("/done")):
    p = k.split("/")
    dev = p[1] if len(p) == 5 else "general"
    G[(dev, p[-3], p[-2])].append(("R", k))
for k in (x[:-5] for x in M if x.endswith("/done")):
    _, init, kind, _s = k.split("/")
    if init == "mub4_drop2":
        G[("general", init, kind)].append(("M", k))
D = {"R": R, "M": M}
vals = lambda g, s: [acc(D[src], k, s) for src, k in G[g]]

def ci(x, y):
    d = np.mean(x) - np.mean(y); vx, vy = np.var(x, ddof=1) / len(x), np.var(y, ddof=1) / len(y)
    se = np.sqrt(vx + vy); v = se ** 4 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1)); h = stats.t.ppf(0.975, v) * se
    return d, d - h, d + h

print(f"{'device':15s} {'init':11s} {'kind':8s} n  " + "  ".join(f"{s[5:]:>11s}" for s in TESTS))
for g in sorted(G):
    print(f"{g[0]:15s} {g[1]:11s} {g[2]:8s} {len(G[g]):2d}  " + "  ".join(
        f"{np.mean(vals(g, s)):5.1f}+/-{(np.std(vals(g, s), ddof=1) if len(G[g]) > 1 else 0):3.1f}" for s in TESTS))
print("\nlearned - fixed (same device, MUB-4 drop2), 95% CI:")
for dev in ("general", "uneven_readout", "high_gate", "typical"):
    a, b = (dev, "mub4_drop2", "learned"), (dev, "mub4_drop2", "fixed")
    print(f"  {dev:15s} " + "  ".join(f"{s[5:]} {d:+.2f} [{lo:+.2f},{hi:+.2f}]" for s in TESTS for d, lo, hi in [ci(vals(a, s), vals(b, s))]))
print("\n1-CNOT design (drop3) vs 2-CNOT (drop2), single runs, test_id:")
for dev in ("uneven_readout", "high_gate", "typical"):
    print(f"  {dev:15s} fixed drop3 {np.mean(vals((dev,'mub4_drop3','fixed'),'test_id')):.1f}  learned drop3 {np.mean(vals((dev,'mub4_drop3','learned'),'test_id')):.1f}"
          f"  | fixed drop2 {np.mean(vals((dev,'mub4_drop2','fixed'),'test_id')):.1f}  learned drop2 {np.mean(vals((dev,'mub4_drop2','learned'),'test_id')):.1f}")
mv = {g: np.mean([D[src][k + "/moved"] for src, k in G[g]]) for g in G if g[2] == "learned"}
print("\nmax angle change (rad):", {f"{g[0]}/{g[1]}": round(v, 3) for g, v in mv.items()})
