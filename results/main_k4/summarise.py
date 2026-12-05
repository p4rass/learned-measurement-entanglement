"""Main k=4 test summary: B=40,000 total copies, 2026 device noise, true sampling. Accuracy %, mean +/- sd over seeds, 95% CI of differences."""
import json, glob, os, collections
import numpy as np
from scipy import stats
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R = {}
for f in glob.glob("learn_main_w*.json"):
    R.update(json.load(open(f)))
G = collections.defaultdict(list)
for k in (x[:-5] for x in R if x.endswith("/done")):
    _, init, kind, seed = k.split("/")
    G[f"{kind}:{init}"].append(k)
TESTS = ("test_id", "test_ood", "test_hard")
val = lambda k, s, f="acc": 100 * R[f"{k}/B=40000/{s}"][f] if f == "acc" else R[f"{k}/B=40000/{s}"][f]
print(f"{'group':26s} n  " + "  ".join(f"{s[5:]:>11s}" for s in TESTS) + "   FP/FN(id)   moved  min/run")
for g in sorted(G):
    ks = G[g]
    row = "  ".join(f"{np.mean([val(k, s) for k in ks]):5.1f}+/-{np.std([val(k, s) for k in ks], ddof=1) if len(ks) > 1 else 0:3.1f}" for s in TESTS)
    fp = np.mean([val(k, 'test_id', 'fp') for k in ks]); fn = np.mean([val(k, 'test_id', 'fn') for k in ks])
    mv = np.mean([R[k + "/moved"] for k in ks]); t = np.mean([(R[k + "/t_fit"] + R.get(k + "/t_retrain", 0)) / 60 for k in ks])
    print(f"{g:26s} {len(ks):2d}  {row}   {fp:.3f}/{fn:.3f}   {mv:6.3f}  {t:5.1f}")

def diff(a, b, s):
    x = [val(k, s) for k in G[a]]; y = [val(k, s) for k in G[b]]
    d = np.mean(x) - np.mean(y)
    se = np.sqrt(np.var(x, ddof=1) / len(x) + np.var(y, ddof=1) / len(y))
    v = se ** 4 / ((np.var(x, ddof=1) / len(x)) ** 2 / (len(x) - 1) + (np.var(y, ddof=1) / len(y)) ** 2 / (len(y) - 1))
    h = stats.t.ppf(0.975, v) * se
    return d, d - h, d + h

fixed = {g: np.mean([val(k, "test_id") for k in G[g]]) for g in G if g.startswith("fixed:")}
best_fixed = max(fixed, key=fixed.get)
print("\nbest fixed design (by test_id mean):", best_fixed)
for a in [g for g in G if g.startswith("learned:")]:
    for b in sorted({best_fixed, "fixed:mub4_drop2"}):
        print(f"{a:24s} - {b:20s}: " + "  ".join(f"{s[5:]} {d:+.2f} [{lo:+.2f},{hi:+.2f}]" for s in TESTS for d, lo, hi in [diff(a, b, s)]))
