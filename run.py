"""One entry point for the whole project. Run from the repository root.

  python run.py data                  # build the state datasets in data/ (about a minute on a CPU)
  python run.py smoke                 # 2-3 minute end-to-end check on a CPU (tiny data, 2 epochs)
  python run.py main    --workers 4   # the main k=4 test (learned vs best fixed design)
  python run.py device  --workers 4   # device-specific k=4 test
  python run.py ksmall_fixed          # k=2,3: every subset of MUB-5, fixed
  python run.py ksmall_learn          # k=2,3: learned vs best fixed subset
  python run.py pilot | stage0        # earlier checks

Each experiment runs `--workers` processes in parallel (each takes every n-th job), writes results/<file>.json after every
finished run, and skips finished runs when restarted. Arguments are exactly those used for the reported Kaggle runs."""
import argparse, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LEARN = "src/learn.py"
EXPERIMENTS = {
    "pilot": (LEARN, ["--plan", "pilot", "--best_drop", "2"]),
    "main": (LEARN, ["--plan", "main", "--best_drop", "2", "--epochs", "40", "--retrain", "60"]),
    "device": (LEARN, ["--plan", "device", "--best_drop", "2", "--epochs", "40", "--retrain", "60"]),
    "ksmall_fixed": (LEARN, ["--plan", "ksmall_fixed", "--epochs", "40", "--retrain", "60"]),
    "ksmall_learn": (LEARN, ["--plan", "ksmall_learn", "--epochs", "40", "--retrain", "60", "--best2", "34", "--best3", "234"]),
    "stage0": ("src/stage0.py", []),
}
DATA = ["train", "val", "test_id", "test_ood", "test_hard"]


def make_data():
    missing = [s for s in DATA if not (ROOT / "data" / f"{s}.npz").exists()]
    if not missing:
        print("data/ already complete"); return
    print("building datasets:", ", ".join(missing), flush=True)
    subprocess.run([sys.executable, "src/dataset.py"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "src/hard_family.py"], cwd=ROOT, check=True)


def run_workers(script, args, workers):
    Path(ROOT / "results").mkdir(exist_ok=True); Path(ROOT / "logs").mkdir(exist_ok=True)
    t0 = time.time()

    def tee(p, w):
        with open(ROOT / "logs" / f"w{w}.log", "a") as fh:
            for line in p.stdout:
                fh.write(line); fh.flush(); print(f"[w{w}] {line}", end="", flush=True)

    procs = [subprocess.Popen([sys.executable, "-u", script, "--worker", str(w), "--nworkers", str(workers)] + args, cwd=ROOT,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for w in range(workers)]
    th = [threading.Thread(target=tee, args=(p, w)) for w, p in enumerate(procs)]
    for t in th: t.start()
    codes = [p.wait() for p in procs]
    for t in th: t.join()
    print(f"exit codes {codes}, {time.time() - t0:.0f}s. Results in results/, logs in logs/")
    return 1 if any(codes) else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["data", "smoke"] + list(EXPERIMENTS))
    ap.add_argument("--workers", type=int, default=1, help="parallel processes (4 fit on one 16 GB GPU)")
    a = ap.parse_args()
    if a.what == "data":
        make_data(); sys.exit(0)
    make_data()
    if a.what == "smoke":
        sys.exit(run_workers(LEARN, ["--plan", "main", "--quick", "--best_drop", "2"], 1))
    script, args = EXPERIMENTS[a.what]
    sys.exit(run_workers(script, args, a.workers))
