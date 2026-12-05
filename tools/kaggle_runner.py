# Kaggle runner: unpack the project dataset, run N worker processes of one script, save results + logs to /kaggle/working.
# Filled-in copies live in each job folder (SCRIPT / ARGS / WORKERS set at the top).
import glob, os, shutil, subprocess, sys, time, zipfile

SCRIPT, ARGS, WORKERS = 'src/learn.py', ['--plan', 'main', '--best_drop', '2', '--epochs', '40', '--retrain', '60'], 4

W = "/kaggle/working"
hits = glob.glob("/kaggle/input/**/ml/src/measure.py", recursive=True)
if hits:
    shutil.copytree(os.path.dirname(os.path.dirname(hits[0])), f"{W}/ml", dirs_exist_ok=True)
else:
    zipfile.ZipFile(glob.glob("/kaggle/input/**/ml.zip", recursive=True)[0]).extractall(W)
os.chdir(f"{W}/ml")
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout if shutil.which("nvidia-smi") else "no GPU", flush=True)
t0 = time.time()
import threading
def _tee(p, w):                      # copy each worker line to its log file AND to stdout (visible live via `kaggle kernels logs`)
    with open(f"{W}/w{w}.log", "w") as fh:
        for line in p.stdout:
            fh.write(line); fh.flush(); print(f"[w{w}] {line}", end="", flush=True)
procs = [subprocess.Popen([sys.executable, "-u", SCRIPT, "--worker", str(w), "--nworkers", str(WORKERS)] + ARGS,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for w in range(WORKERS)]
tees = [threading.Thread(target=_tee, args=(p, w)) for w, p in enumerate(procs)]
for t in tees: t.start()
codes = [p.wait() for p in procs]
for t in tees: t.join()
print("exit codes", codes, f"{time.time()-t0:.0f}s", flush=True)
os.makedirs(f"{W}/results", exist_ok=True)
for f in glob.glob("results/*.json"):
    shutil.copy(f, f"{W}/results/")
for w in range(WORKERS):
    print(f"==== w{w}.log (tail)\n" + "".join(open(f"{W}/w{w}.log").readlines()[-15:]), flush=True)
shutil.rmtree(f"{W}/ml")
if any(codes):
    sys.exit(1)
