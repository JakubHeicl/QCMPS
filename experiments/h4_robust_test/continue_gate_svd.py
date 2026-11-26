"""Continue the 0-6 SVD experiment, recording every completed sweep."""
import json
import sys
from pathlib import Path

import numpy as np
from qiskit import qpy
from qiskit.quantum_info import Operator, Statevector

from experiments.h4_robust_test.one_gate_svd_experiment import energy, gate_environment
from experiments.h4_robust_test.screen_layer_insertions import build_problem
from qcmps import Observable

OUT = Path(__file__).resolve().parent / "output_svd"
SOURCE = OUT / "h4_0_6_svd.qpy"
CHECKPOINT = OUT / "h4_0_6_svd_long.qpy"
RESULTS = OUT / "h4_0_6_svd_long.json"
SWEEPS = 100


def main():
    _, _, observable = build_problem()
    resume = len(sys.argv) > 1 and sys.argv[1] == "--resume"
    source = CHECKPOINT if resume else SOURCE
    with source.open("rb") as file:
        circuit = qpy.load(file)[0]
    indices = [i for i, item in enumerate(circuit.data)
               if len(item.qubits) == 2 and item.operation.name != "swap"]
    assert len(indices) == 40, len(indices)
    history = json.loads(RESULTS.read_text(encoding="utf-8"))["history"] if resume else [{"sweep": 2, "energy": energy(circuit, observable)}]
    start_sweep = history[-1]["sweep"]
    assert abs(energy(circuit, observable) - history[-1]["energy"]) < 1e-9
    print(f"starting sweep={start_sweep}: {history[-1]['energy']:.12f}", flush=True)

    for sweep in range(start_sweep + 1, start_sweep + SWEEPS + 1):
        accepted = 0
        largest_change = 0.0
        for index in indices:
            old = np.real_if_close(Operator(circuit.data[index].operation).data).real
            k, gram, shift = gate_environment(circuit, index, observable)
            vector = old.reshape(-1)
            actual = energy(circuit, observable)
            predicted = float(vector @ k @ vector + observable.constant)
            if abs(predicted - actual) > 1e-8:
                raise ValueError(f"Environment mismatch: {predicted} vs {actual}")
            env = ((k - shift * gram) @ vector).reshape(4, 4)
            left, _, right = np.linalg.svd(-env)
            correction = np.eye(4)
            correction[-1, -1] = np.linalg.det(left @ right)
            new = left @ correction @ right
            assert np.allclose(new.T @ new, np.eye(4), atol=1e-10)
            assert abs(np.linalg.det(new) - 1.0) < 1e-10
            candidate = circuit.copy()
            candidate.data[index] = candidate.data[index].replace(operation=Operator(new).to_instruction())
            proposed = energy(candidate, observable)
            if proposed < actual - 1e-12:
                circuit = candidate
                accepted += 1
                largest_change = max(largest_change, float(np.linalg.norm(new - old)))

        value = energy(circuit, observable)
        history.append({"sweep": sweep, "energy": value, "accepted": accepted,
                        "largest_gate_change": largest_change})
        state = Statevector.from_instruction(circuit)
        number = Observable.particle_number(observable.qubits)
        n = state.expectation_value(number.operator, qargs=number.qubits)
        n2 = state.expectation_value(number.operator @ number.operator, qargs=number.qubits)
        e = state.expectation_value(observable.operator, qargs=observable.qubits)
        e2 = state.expectation_value(observable.operator @ observable.operator, qargs=observable.qubits)
        results = {"source": SOURCE.name, "history": history,
                   "energy_variance": float(np.real(e2 - e * e)),
                   "particle_number": float(np.real(n)) + number.constant,
                   "particle_number_variance": float(np.real(n2 - n * n))}
        with CHECKPOINT.open("wb") as file:
            qpy.dump(circuit, file)
        RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"sweep={sweep:3d} E={value:.12f} drop={(history[-2]['energy']-value)*1000:.6f} mHa accepted={accepted}", flush=True)
        if accepted == 0:
            break


if __name__ == "__main__":
    main()
