"""Qiskit Aer (checked on 0.18.4): readout errors pile up when one classical bit is written by
several measurements and Aer takes its 'measure sampling' shortcut.

A readout error is a mistake in the recorded result of ONE measurement. If a later measurement
overwrites the same bit, the earlier mistake is gone. So for a qubit in |0> measured k times
into the same bit with a 10% readout error, the bit should read 1 exactly 10% of the time.

Aer gives 17.9% for k = 2 and 24.3% for k = 3 (the flips are XORed together) whenever it samples
all measurements at the end. Putting any gate on the qubit between the measurements switches
the shortcut off, and the answer goes back to 10%.

Why it matters for dynamic circuits: re-measuring into the same bit is normal there
(syndrome rounds, repeat-until-success, our optimizer's outputs), so noisy fidelities from
Aer can be wrong for some circuits and right for others, depending only on whether Aer
decided to sample. bench_run.py works around it (fresh_bits).
"""
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError

nm = NoiseModel()
nm.add_all_qubit_readout_error(ReadoutError([[0.9, 0.1], [0.1, 0.9]]))
SHOTS = 40000

print("qubit in |0>, measured k times into the same bit, 10% readout error; correct P(bit=1) = 0.100")
for k in (1, 2, 3):
    for gate_between in (False, True):
        qc = QuantumCircuit(1, 1)
        for j in range(k):
            qc.measure(0, 0)
            if gate_between and j < k - 1:
                qc.id(0)                      # a no-op that switches off measure sampling
        for method in ("stabilizer", "statevector", "density_matrix"):
            r = AerSimulator(noise_model=nm, method=method, seed_simulator=7).run(qc, shots=SHOTS).result()
            p1 = r.get_counts().get("1", 0) / SHOTS
            flag = "" if abs(p1 - 0.1) < 0.01 else "   <-- wrong"
            print(f"  k={k} {'id between' if gate_between else 'plain     '} {method:14} "
                  f"P(1)={p1:.3f}  measure_sampling={r.results[0].metadata.get('measure_sampling')}{flag}")
