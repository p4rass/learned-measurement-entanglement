"""Noise library (Stage A): device snapshots from Qiskit's stored IBM calibrations (data/noise_library.json).
Split by date ("train on the past, test on the future"):
  test = 2026 snapshots (8 newest devices: unseen devices + drift), val = 4 named 2025 devices, train = the rest (2020-2025).
sample(split, rng) -> noise dict for joint.probs_joint: e01/e10/esx per qubit + 2-qubit gate error (key 'ecr').
Broken pairs (2-qubit error > 10% or readout error > 20%) are dropped."""
import json
import numpy as np

_LIB = None
VAL_DEVICES = {"fake_nighthawk", "fake_torino", "fake_kyiv", "fake_hanoi"}   # 2025 snapshots held out for model selection


def _load(path="data/noise_library.json"):
    global _LIB
    if _LIB is None:
        ent = json.load(open(path))["entries"]
        ok = lambda e: e["e2"] is not None and e["e2"] < 0.1 and all(
            q["e01"] is not None and q["e10"] is not None and q["e01"] < 0.2 and q["e10"] < 0.2 for q in e["q"])
        _LIB = {"train": [], "val": [], "test": []}
        for e in filter(ok, ent):
            d = e["date"][:7]
            s = "test" if d >= "2026-01" else ("val" if e["device"] in VAL_DEVICES else "train")
            _LIB[s].append(dict(e01=[q["e01"] for q in e["q"]], e10=[q["e10"] for q in e["q"]],
                                esx=[q["esx"] if q["esx"] is not None else 3e-4 for q in e["q"]], ecr=e["e2"],
                                device=e["device"]))
    return _LIB


def split(name):
    return _load()[name]


FIXED = None   # set to one snapshot dict for device-specific runs: every split then returns this snapshot


def sample(name, rng):
    if FIXED is not None:
        return FIXED
    s = split(name)
    return s[rng.integers(len(s))]


def summary():
    L = _load()
    return {k: dict(n=len(v), devices=len({e["device"] for e in v}), med_e2=float(np.median([e["ecr"] for e in v])),
                    med_ro=float(np.median([np.mean(e["e01"] + e["e10"]) for e in v]))) for k, v in L.items()}


if __name__ == "__main__":
    print(json.dumps(summary(), indent=1))
