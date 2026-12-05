# Stage A: noise library from the calibration snapshots shipped with Qiskit's fake IBM backends.
# One entry per (device, coupled qubit pair): readout errors, 1-qubit (sx) error, 2-qubit gate error, T1/T2, timings.
# Internet is on only to pip-install qiskit-ibm-runtime. Output: /kaggle/working/noise_library.json
import json, subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "qiskit-ibm-runtime"], check=True)
from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2

def g(fn, default=None):
    try:
        v = fn()
        return float(v) if v is not None else default
    except Exception:
        return default

lib, skipped = [], []
for b in FakeProviderForBackendV2().backends():
    name = b.name
    try:
        pr = b.properties()
        date = str(getattr(pr, "last_update_date", ""))
        tgt = b.target
        twoq = [op for op in ("ecr", "cz", "cx") if op in tgt.operation_names]
        if not twoq or b.num_qubits < 2:
            skipped.append((name, "no 2q gate")); continue
        op2 = twoq[0]
        def q(i):
            p = pr.qubit_property(i)
            return dict(e01=g(lambda: p["prob_meas1_prep0"][0]), e10=g(lambda: p["prob_meas0_prep1"][0]),
                        ro=g(lambda: pr.readout_error(i)), esx=g(lambda: pr.gate_error("sx", i)),
                        t1=g(lambda: pr.t1(i)), t2=g(lambda: pr.t2(i)), ro_len=g(lambda: pr.readout_length(i)))
        Q = {i: q(i) for i in range(b.num_qubits)}
        pairs = sorted({tuple(sorted(e)) for e in tgt[op2].keys() if len(e) == 2})
        for a, c in pairs:
            errs = [tgt[op2][d].error for d in ((a, c), (c, a)) if d in tgt[op2] and tgt[op2][d] is not None and tgt[op2][d].error is not None]
            durs = [tgt[op2][d].duration for d in ((a, c), (c, a)) if d in tgt[op2] and tgt[op2][d] is not None and tgt[op2][d].duration is not None]
            if not errs: continue
            lib.append(dict(device=name, date=date, n_qubits=b.num_qubits, gate2=op2, qubits=[a, c],
                            e2=min(errs), t2q=min(durs) if durs else None, q=[Q[a], Q[c]]))
        print(name, b.num_qubits, op2, date, len(pairs), flush=True)
    except Exception as ex:
        skipped.append((name, repr(ex)[:120]))
json.dump(dict(entries=lib, skipped=skipped, built=time.strftime("%Y-%m-%d")), open("/kaggle/working/noise_library.json", "w"))
print("entries", len(lib), "devices", len({e["device"] for e in lib}), "skipped", skipped)
