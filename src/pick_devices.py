"""Pick single device snapshots for the device-specific experiment (uneven, known errors).
uneven_readout: biggest readout difference between the two qubits (2q error typical).
high_gate:      high 2-qubit gate error (readout typical).
typical:        median pair (control)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import noise_lib as NL


def pick():
    E = [e for s in ("train", "val", "test") for e in NL.split(s)]
    ro = lambda e, q: (e["e01"][q] + e["e10"][q]) / 2
    med2 = np.median([e["ecr"] for e in E])
    typ2 = [e for e in E if 0.5 * med2 < e["ecr"] < 2 * med2]
    uneven = max(typ2, key=lambda e: abs(ro(e, 0) - ro(e, 1)))
    lowro = [e for e in E if max(ro(e, 0), ro(e, 1)) < 0.03 and e["ecr"] < 0.06]
    high = max(lowro, key=lambda e: e["ecr"])
    score = lambda e: abs(np.log(e["ecr"] / med2)) + abs(np.log((ro(e, 0) + ro(e, 1)) / 2 / np.median([ro(x, 0) for x in E])))
    typical = min(E, key=score)
    return {"uneven_readout": uneven, "high_gate": high, "typical": typical}


if __name__ == "__main__":
    for n, e in pick().items():
        print(n, e["device"], "e2 %.4f" % e["ecr"], "e01", [round(x, 4) for x in e["e01"]], "e10", [round(x, 4) for x in e["e10"]],
              "esx", [round(x, 5) for x in e["esx"]])
