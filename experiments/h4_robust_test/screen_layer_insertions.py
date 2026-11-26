from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from scipy.optimize import minimize

from experiments._common import H4_FCIDUMP_PATH
from qcmps import (
    Ansatz,
    FCIDumpLoader,
    GlobalQCMPS,
    HFPreset,
    Observable,
    SO4Gate,
    StarLayerType,
    TwoSiteOptimizer,
)
from qcmps.layers import BrickWallLayerType, LUBondConnectedLayerType, LayerType


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "output_test" / "h4_connected_star_0_6_check.json"
RESULTS = ROOT / "output_expand" / "h4_0_6_layer_screen.json"


class EdgeLayerType(LayerType):
    """Layer with an explicit gate order, used only by this experiment."""

    def __init__(self, edges: list[tuple[int, int]]):
        super().__init__(SO4Gate)
        self.edges = edges

    def _build(self, n_qubits: int, parameters: list[float]) -> QuantumCircuit:
        circuit = QuantumCircuit(n_qubits)
        gate_size = self.gate_type.n_parameters()
        offset = 0
        for left, right in self.edges:
            if left >= n_qubits or right >= n_qubits:
                raise ValueError("Edge contains a qubit outside the layer.")
            circuit.append(
                self.gate_type(parameters[offset : offset + gate_size]),
                [left, right],
            )
            offset += gate_size
        return circuit

    def _n_parameters(self, n_qubits: int) -> int:
        return self.gate_type.n_parameters() * len(self.edges)


@dataclass(frozen=True)
class Candidate:
    name: str
    position: int
    layer: LayerType


def build_problem() -> tuple[Ansatz, GlobalQCMPS, Observable]:
    loader = FCIDumpLoader(H4_FCIDUMP_PATH)
    loader.interleave_spin_orbitals()

    n_phys = loader.n_spin_orbitals
    n_bond = 2
    n_qubits = n_phys + n_bond

    qcmps = GlobalQCMPS(
        n_phys,
        n_bond,
        [
            StarLayerType(SO4Gate, center_qubit=0, target_qubits=[1]),
            LUBondConnectedLayerType(SO4Gate, bond_qubits=[1, 2]),
            StarLayerType(SO4Gate, center_qubit=0, target_qubits=[2]),
        ],
    )

    ansatz = Ansatz(n_qubits)
    ansatz.add_component(HFPreset(n_phys, loader.hf_occupancy()), list(range(n_bond, n_qubits)))
    ansatz.add_component(qcmps, list(range(n_qubits)))
    ansatz.load_checkpoint(CHECKPOINT)

    hamiltonian = Observable(
        loader.hamiltonian,
        list(range(n_phys)),
        constant=loader.nuclear_repulsion,
        label="Total energy",
    )
    return ansatz, qcmps, hamiltonian


def screen_candidate(candidate: Candidate, epsilon: float = 1e-4) -> tuple[dict, np.ndarray]:
    ansatz, qcmps, hamiltonian = build_problem()
    initial_energy = hamiltonian(ansatz)

    qcmps.insert_layers(candidate.position, [candidate.layer])
    ansatz.rebuild()

    groups = qcmps.layer_parameter_groups(candidate.position)
    active = np.concatenate(groups)
    objective = ansatz.objective(hamiltonian, qcmps, parameter_groups=active)
    zero = np.zeros(len(active))

    gradient = np.empty(len(active))
    for index in range(len(active)):
        displacement = zero.copy()
        displacement[index] = epsilon
        gradient[index] = (
            objective(displacement) - objective(-displacement)
        ) / (2.0 * epsilon)

    gradient_norm = float(np.linalg.norm(gradient))
    best_energy = float(objective(zero))
    best_step = 0.0
    best_parameters = zero.copy()
    line_search_energies = {"0.0": best_energy}

    if gradient_norm > 0.0:
        direction = -gradient / np.sqrt(np.mean(gradient**2))
        for step in (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1):
            energy = float(objective(step * direction))
            line_search_energies[str(step)] = energy
            if energy < best_energy:
                best_energy = energy
                best_step = step
                best_parameters = step * direction

    objective(zero)
    return {
        "name": candidate.name,
        "position": candidate.position,
        "n_parameters": len(active),
        "initial_energy": float(initial_energy),
        "gradient_norm": gradient_norm,
        "gradient_rms": float(gradient_norm / np.sqrt(len(active))),
        "line_search_step": best_step,
        "line_search_energy": best_energy,
        "line_search_improvement": float(initial_energy - best_energy),
        "line_search_energies": line_search_energies,
    }, best_parameters


def optimize_candidate(candidate: Candidate, initial_parameters: np.ndarray) -> dict:
    ansatz, qcmps, hamiltonian = build_problem()
    initial_energy = hamiltonian(ansatz)
    qcmps.insert_layers(
        candidate.position,
        [candidate.layer],
        initializer=lambda n: initial_parameters.copy(),
    )
    ansatz.rebuild()

    active = np.concatenate(qcmps.layer_parameter_groups(candidate.position))
    objective = ansatz.objective(hamiltonian, qcmps, parameter_groups=active)
    result = minimize(
        objective,
        initial_parameters,
        method="COBYLA",
        options={"maxiter": 150, "rhobeg": 0.03, "tol": 1e-7},
    )
    return {
        "short_optimization_energy": float(result.fun),
        "short_optimization_improvement": float(initial_energy - result.fun),
        "short_optimization_nfev": int(result.nfev),
    }


def main() -> None:
    candidates = [
        Candidate("physical-bond-1 between connector and final star", 2, StarLayerType(SO4Gate, 0, [1])),
        Candidate("physical-bond-2 between first star and connector", 1, StarLayerType(SO4Gate, 0, [2])),
        Candidate("reverse star between first star and connector", 1, StarLayerType(SO4Gate, 0, [2, 1])),
        Candidate("reverse star between connector and final star", 2, StarLayerType(SO4Gate, 0, [2, 1])),
        Candidate("forward star at end", 3, StarLayerType(SO4Gate, 0, [1, 2])),
        Candidate("brick wall between connector and final star", 2, BrickWallLayerType(SO4Gate)),
        Candidate("brick wall at end", 3, BrickWallLayerType(SO4Gate)),
        Candidate("bond connector at start", 0, LUBondConnectedLayerType(SO4Gate, [1, 2])),
        Candidate("bond connector at end", 3, LUBondConnectedLayerType(SO4Gate, [1, 2])),
        Candidate("triangle order 02-01-12 in middle", 2, EdgeLayerType([(0, 2), (0, 1), (1, 2)])),
        Candidate("triangle order 02-12-01 after first star", 1, EdgeLayerType([(0, 2), (1, 2), (0, 1)])),
    ]

    screened: list[tuple[Candidate, dict, np.ndarray]] = []
    for candidate in candidates:
        result, initial_parameters = screen_candidate(candidate)
        screened.append((candidate, result, initial_parameters))
        print(
            f"{candidate.name:55s} "
            f"|grad|={result['gradient_norm']:.6e} "
            f"line drop={1e3 * result['line_search_improvement']:.6f} mHa"
        )

    screened.sort(key=lambda item: item[1]["line_search_energy"])
    for candidate, result, initial_parameters in screened[:3]:
        print(f"Short optimization: {candidate.name}")
        result.update(optimize_candidate(candidate, initial_parameters))
        print(
            f"  drop={1e3 * result['short_optimization_improvement']:.6f} mHa, "
            f"nfev={result['short_optimization_nfev']}"
        )

    serializable = [result for _, result, _ in screened]
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    print(f"Results written to {RESULTS}")


if __name__ == "__main__":
    main()
