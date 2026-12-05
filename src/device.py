"""Extract per-qubit-pair noise parameters from IBM FakeSherbrooke -> data/device_noise.json (run once; needs qiskit).
Per qubit: e01 = P(read 1 | prepared 0), e10 = P(read 0 | prepared 1), esx = sx gate error.
Profiles: 'median' = coupled pair with median combined error, 'worst' = worst coupled pair."""
import json, numpy as np
from qiskit_ibm_runtime.fake_provider import FakeSherbrooke
b = FakeSherbrooke(); pr = b.properties()
q = {i: dict(e01=pr.qubit_property(i)['prob_meas1_prep0'][0], e10=pr.qubit_property(i)['prob_meas0_prep1'][0],
             esx=pr.gate_error('sx', i)) for i in range(b.num_qubits)}
score = lambda i: q[i]['e01'] + q[i]['e10'] + 10 * q[i]['esx']
ok = lambda i: q[i]['e01'] < 0.2 and q[i]['e10'] < 0.2  # drop broken qubits
pairs = sorted({tuple(sorted(e)) for e in b.coupling_map.get_edges() if ok(e[0]) and ok(e[1])}, key=lambda p: score(p[0]) + score(p[1]))
prof = {'median': pairs[len(pairs) // 2], 'worst': pairs[-1], 'best': pairs[0]}
def ecr_err(p):  # error of the 2-qubit gate on this coupled pair (either direction)
    return min(pr.gate_error('ecr', list(d)) for d in (p, p[::-1]) if b.target.instruction_supported('ecr', d))
out = {n: dict(qubits=list(p), params=[q[i] for i in p], ecr=ecr_err(p)) for n, p in prof.items()}
json.dump(out, open('data/device_noise.json', 'w'), indent=1); print(json.dumps(out, indent=1))
