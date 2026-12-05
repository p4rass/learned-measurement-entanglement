import json, glob, collections, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R = {}
for f in glob.glob("stage0_w*.json"):
    R.update(json.load(open(f)))
acc = lambda k: 100 * R[k]["acc"]
print("PART A: plain MLP, frozen 4-setting designs, test accuracy (%) at N copies per setting")
print(f"{'design':16s} {'seed':>4s} {'cnot':>4s} | {'id N=1e3':>8s} {'id N=1e4':>8s} {'id N=1e5':>8s} | {'ood 1e5':>7s} {'hard 1e5':>8s} | FP/FN id 1e5")
for k in sorted(x[:-5] for x in R if x.startswith("A/") and x.endswith("/done")):
    m = R[f"{k}/N=100000/test_id"]
    print(f"{k.split('/')[1]:16s} {k[-1]:>4s} {R[k+'/cnots']:>4d} | {acc(k+'/N=1000/test_id'):8.1f} {acc(k+'/N=10000/test_id'):8.1f} {acc(k+'/N=100000/test_id'):8.1f} | "
          f"{acc(k+'/N=100000/test_ood'):7.1f} {acc(k+'/N=100000/test_hard'):8.1f} | {m.get('fpr', float('nan')):.3f}/{m.get('fnr', float('nan')):.3f}")
print("\nPART B: hybrid net, gate error e (2q) and e/10 (1q), accuracy (%) at equal TOTAL copies")
print(f"{'design':8s} {'err':>5s} | " + " ".join(f"{s[5:]+' T='+str(t//1000)+'k':>13s}" for s in ("test_id", "test_hard") for t in (5000, 50000, 500000)))
for d in ("mub5", "local9"):
    for e in (0.0, 0.01, 0.02, 0.03):
        k = f"B/{d}/hybrid/err={e}/seed=0"
        print(f"{d:8s} {e:5.2f} | " + " ".join(f"{acc(f'{k}/T={t}/{s}'):13.1f}" for s in ("test_id", "test_hard") for t in (5000, 50000, 500000)))
print("\nseconds per run:", sorted(round(v) for k, v in R.items() if k.endswith("/seconds")))
print("metric keys:", list(R[next(k for k in R if k.endswith('N=100000/test_id'))].keys()))
