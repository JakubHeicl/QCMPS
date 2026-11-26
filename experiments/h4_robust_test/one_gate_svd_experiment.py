"""Classical statevector test of MERA-style single-gate SVD updates."""
import json
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, qpy
from qiskit.quantum_info import Operator, Statevector

from experiments.h4_robust_test.screen_layer_insertions import build_problem
from qcmps import BrickWallLayerType, SO4Gate, Observable


OUT = Path(__file__).resolve().parent / "output_svd"


def gate_environment(circuit, index, observable):
    entry = circuit.data[index]
    qubits = [circuit.find_bit(q).index for q in entry.qubits]
    prefix = QuantumCircuit(circuit.num_qubits)
    suffix = QuantumCircuit(circuit.num_qubits)
    for item in circuit.data[:index]:
        prefix.append(item.operation, [circuit.find_bit(q).index for q in item.qubits])
    for item in circuit.data[index + 1:]:
        suffix.append(item.operation, [circuit.find_bit(q).index for q in item.qubits])
    start = Statevector.from_instruction(prefix)
    states = []
    for a in range(4):
        for b in range(4):
            basis = np.zeros((4, 4))
            basis[a, b] = 1.0
            states.append(start.evolve(Operator(basis), qargs=qubits).evolve(suffix).data)
    states = np.column_stack(states)
    acted = np.column_stack([
        Statevector(states[:, j]).evolve(observable.operator, qargs=observable.qubits).data
        for j in range(16)
    ])
    gram = states.conj().T @ states
    k = np.real(states.conj().T @ acted)
    # A certified upper bound for the Pauli Hamiltonian makes H - shift I <= 0.
    shift = float(np.sum(np.abs(observable.operator.coeffs))) + 1.0
    return (k + k.T) / 2, np.real(gram), shift


def energy(circuit, observable):
    return float(np.real(Statevector.from_instruction(circuit).expectation_value(
        observable.operator, qargs=observable.qubits))) + observable.constant


def main():
    ansatz, qcmps, h = build_problem()
    qcmps.insert_layers(2, [BrickWallLayerType(SO4Gate)])
    ansatz.rebuild()
    circuit = ansatz.bound_circuit()
    gate_indices = [i for i, item in enumerate(circuit.data)
                    if item.operation.name.startswith("circuit-") and len(item.qubits) == 2]
    initial = energy(circuit, h)
    assert abs(initial - h(ansatz)) < 1e-9
    print(f"initial={initial:.12f} gates={len(gate_indices)}", flush=True)
    history = [initial]
    validations = []
    for sweep in range(2):
        accepted = 0
        for index in gate_indices:
            old = np.real_if_close(Operator(circuit.data[index].operation).data).real
            k, gram, shift = gate_environment(circuit, index, h)
            u = old.reshape(-1)
            predicted = float(u @ k @ u + h.constant)
            actual = energy(circuit, h)
            assert abs(predicted - actual) < 1e-8, (predicted, actual)
            # E'(U)=u^T (K-shift*G)u. Its half-gradient is the environment.
            env = ((k - shift * gram) @ u).reshape(4, 4)
            left, _, right = np.linalg.svd(-env)
            correction = np.eye(4)
            correction[-1, -1] = np.linalg.det(left @ right)
            new = left @ correction @ right
            assert np.allclose(new.T @ new, np.eye(4), atol=1e-10)
            assert abs(np.linalg.det(new) - 1.0) < 1e-10
            candidate = circuit.copy()
            candidate.data[index] = candidate.data[index].replace(operation=Operator(new).to_instruction())
            proposed = energy(candidate, h)
            if proposed < actual - 1e-12:
                circuit = candidate
                accepted += 1
            if sweep == 0 and index == gate_indices[0]:
                validations.append({"actual": actual, "predicted": predicted,
                                    "proposed": proposed, "shift": shift})
                print(f"first gate: predicted={predicted:.12f} proposed={proposed:.12f}", flush=True)
        value = energy(circuit, h)
        history.append(value)
        print(f"sweep={sweep + 1} energy={value:.12f} accepted={accepted}", flush=True)
    state = Statevector.from_instruction(circuit)
    n = Observable.particle_number(h.qubits)
    nmean = float(np.real(state.expectation_value(n.operator, qargs=n.qubits))) + n.constant
    e = state.expectation_value(h.operator, qargs=h.qubits)
    e2 = state.expectation_value(h.operator @ h.operator, qargs=h.qubits)
    variance = float(np.real(e2 - e * e))
    OUT.mkdir(exist_ok=True)
    with (OUT / "h4_0_6_svd.qpy").open("wb") as f:
        qpy.dump(circuit, f)
    (OUT / "h4_0_6_svd.json").write_text(json.dumps({"history": history,
        "first_gate_validation": validations, "energy_variance": variance,
        "particle_number": nmean, "n_gates": len(gate_indices)}, indent=2), encoding="utf-8")
    print(f"variance={variance:.12f} particle_number={nmean:.12f}", flush=True)


if __name__ == "__main__":
    main()
