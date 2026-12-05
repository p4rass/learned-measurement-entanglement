"""Validate device-noise simulator against Qiskit Aer (density-matrix sim with FakeSherbrooke noise model)."""
import sys, json, numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import measure, dataset
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeSherbrooke
from qiskit.quantum_info import DensityMatrix

b = FakeSherbrooke(); full = NoiseModel.from_backend(b)


def two_qubit_noise_model(qb):
    """Copy the backend noise model's sx/x gate errors and readout errors of physical qubits qb onto virtual qubits 0,1."""
    nm = NoiseModel(basis_gates=["rz", "sx", "x"])
    for inst in ("sx", "x"):
        for j, q in enumerate(qb):
            nm.add_quantum_error(full._local_quantum_errors[inst][(q,)], inst, [j])
    for j, q in enumerate(qb):
        nm.add_readout_error(full._local_readout_errors[(q,)], [j])
    return nm
dev = json.load(open("data/device_noise.json"))
rng = np.random.default_rng(0)
rho = dataset.gen_hs_full(rng, 6)
ang = torch.cat([measure.pauli_settings([("X", "Z"), ("Y", "Y"), ("Z", "Z")]), (torch.rand(5, 2, 2, dtype=torch.float64) * 3)])
shots = 400000
for prof in ("best", "median", "worst"):
    qb = dev[prof]["qubits"]; measure.set_noise(prof)
    sim = AerSimulator(method="density_matrix", noise_model=two_qubit_noise_model(qb))
    mine = measure.probs(torch.from_numpy(rho), ang).numpy()           # (6, k, 4)
    errs = []
    for bi in range(2):
        for ki in range(len(ang)):
            rot = QuantumCircuit(2)
            for j in range(2):
                th, ph = ang[ki, j].tolist()                           # rotate direction n -> Z axis: Rz(-ph), Ry(-th)
                rot.rz(-ph, j); rot.ry(-th, j)
            rot = transpile(rot, basis_gates=['rz', 'sx', 'x'], optimization_level=0)
            qc = QuantumCircuit(2, 2)
            qc.set_density_matrix(DensityMatrix(rho[bi].reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)))  # qubit order: qiskit qubit 0 = our qubit A
            qc.compose(rot, inplace=True)
            qc.measure([0, 1], [0, 1])
            tqc = qc
            cnt = sim.run(tqc, shots=shots).result().get_counts()
            # qiskit bitstring 'c1 c0' (clbit1 = qubit B, clbit0 = qubit A); our order: (A,B) -> index 2*a+b
            p = np.zeros(4)
            for s, c in cnt.items():
                p[2 * int(s[1]) + int(s[0])] += c / shots
            errs.append(np.abs(p - mine[bi, ki]).max())
            if bi == 0 and ki < 3: print('   ', prof, 'setting', ki, 'ours', np.round(mine[bi, ki], 4), 'aer', np.round(p, 4))
    print(f"{prof:7s} max abs prob difference vs Aer: {max(errs):.4f}  mean {np.mean(errs):.4f}", flush=True)
