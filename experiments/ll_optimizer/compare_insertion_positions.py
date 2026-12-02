"""Compare identity BrickWall insertions at all positions in connected H4."""
import json
import sys
import time
from pathlib import Path

import numpy as np

from experiments.h4_robust_test.screen_layer_insertions import build_problem
from qcmps import BrickWallLayerType, LocalLinearizationOptimizer, Observable, SO4Gate


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "layer_insertion_positions"


def main(name: str) -> None:
    if name not in ("0_1", "0_6"):
        raise ValueError("Expected 0_1 or 0_6")
    OUT.mkdir(exist_ok=True)
    output = OUT / f"h4_{name}_positions.json"
    if output.exists():
        raise FileExistsError(output)
    results = []

    for position in range(4):
        checkpoint = OUT / f"h4_{name}_position_{position}.json"
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        ansatz, qcmps, hamiltonian = build_problem()
        ansatz.load_checkpoint(ROOT / "connecting_layer" / f"h4_connected_star_{name}.json")
        baseline = float(hamiltonian(ansatz))
        qcmps.insert_layers(position, [BrickWallLayerType(SO4Gate)])
        ansatz.rebuild()
        inserted = float(hamiltonian(ansatz))
        if abs(baseline - inserted) > 1e-10:
            raise ValueError("Identity insertion did not preserve energy.")

        initial_parameters = qcmps.current_parameters()
        groups = qcmps.layer_parameter_groups(position)
        active = np.concatenate(groups)
        frozen = np.ones(qcmps.n_parameters, dtype=bool)
        frozen[active] = False
        optimizer = LocalLinearizationOptimizer(max_sweeps=10, tolerance=None)
        started = time.perf_counter()
        layer_result = optimizer.optimize(ansatz, hamiltonian, qcmps, active_parameters=groups)
        if not np.array_equal(initial_parameters[frozen], qcmps.current_parameters()[frozen]):
            raise ValueError("Old parameters changed in the layer-only stage.")
        layer_energy = float(hamiltonian(ansatz))
        print(f"{name} position={position} layer-only={layer_energy:.12f}", flush=True)

        full_result = LocalLinearizationOptimizer(max_sweeps=5, tolerance=None).optimize(
            ansatz, hamiltonian, qcmps
        )
        number = Observable.particle_number(hamiltonian.qubits)
        result = {
            "position": position,
            "baseline_energy": baseline,
            "inserted_energy": inserted,
            "layer_history": layer_result.fun_values_history,
            "full_history": full_result.fun_values_history,
            "energy_variance": float(hamiltonian.var(ansatz)),
            "particle_number": float(number(ansatz)),
            "particle_number_variance": float(number.var(ansatz)),
            "elapsed_seconds": time.perf_counter() - started,
            "checkpoint": checkpoint.name,
        }
        ansatz.save_checkpoint(checkpoint)
        results.append(result)
        output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(
            f"{name} position={position} full={full_result.final_value:.12f} "
            f"drop={(baseline-full_result.final_value)*1000:.6f} mHa", flush=True
        )


if __name__ == "__main__":
    main(sys.argv[1])
