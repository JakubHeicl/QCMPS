"""Optimize only a new identity BrickWall layer in two connected H4 states."""
import json
import time
from pathlib import Path

import numpy as np

from experiments.h4_robust_test.screen_layer_insertions import build_problem
from qcmps import BrickWallLayerType, LocalLinearizationOptimizer, Observable, SO4Gate


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "layer_expansion_test"
SWEEPS = 100


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)

    for name in ("0_1", "0_6"):
        checkpoint = OUTPUT / f"h4_{name}_expanded.json"
        results_path = OUTPUT / f"h4_{name}_history.json"
        if checkpoint.exists() or results_path.exists():
            raise FileExistsError(f"Experiment output for {name} already exists: {OUTPUT}")

        ansatz, qcmps, hamiltonian = build_problem()
        ansatz.load_checkpoint(ROOT / "connecting_layer" / f"h4_connected_star_{name}.json")
        initial_energy = hamiltonian(ansatz)
        initial_variance = hamiltonian.var(ansatz)
        initial_state = ansatz.statevector()

        qcmps.insert_layers(2, [BrickWallLayerType(SO4Gate)])
        ansatz.rebuild()
        inserted_energy = hamiltonian(ansatz)
        if not np.isclose(inserted_energy, initial_energy, atol=1e-10, rtol=0):
            raise ValueError("Identity layer changed the initial energy.")

        active_groups = qcmps.layer_parameter_groups(2)
        active = np.concatenate(active_groups)
        frozen = np.ones(qcmps.n_parameters, dtype=bool)
        frozen[active] = False
        initial_parameters = qcmps.current_parameters()
        number = Observable.particle_number(hamiltonian.qubits)
        optimizer = LocalLinearizationOptimizer(max_sweeps=1, tolerance=None)
        history = [initial_energy]
        started = time.perf_counter()

        for sweep in range(1, SWEEPS + 1):
            result = optimizer.optimize(ansatz, hamiltonian, qcmps, active_parameters=active_groups)
            history.append(result.final_value)
            if not np.array_equal(initial_parameters[frozen], qcmps.current_parameters()[frozen]):
                raise ValueError("Frozen parameters were modified.")

            if sweep % 10 == 0 or sweep == SWEEPS:
                state = ansatz.statevector()
                results = {
                    "source": name,
                    "initial_energy": initial_energy,
                    "inserted_energy": inserted_energy,
                    "initial_energy_variance": initial_variance,
                    "energy_variance": hamiltonian.var(ansatz),
                    "particle_number": number(ansatz),
                    "particle_number_variance": number.var(ansatz),
                    "full_state_fidelity": float(abs(np.vdot(initial_state.data, state.data)) ** 2),
                    "active_parameters": len(active),
                    "frozen_parameters": int(frozen.sum()),
                    "elapsed_seconds": time.perf_counter() - started,
                    "energy_history": history,
                }
                ansatz.save_checkpoint(checkpoint)
                results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
                print(
                    f"{name} sweep {sweep:3d}: E={result.final_value:.12f}, "
                    f"drop={(initial_energy-result.final_value)*1000:.6f} mHa, "
                    f"last={(history[-2]-history[-1])*1000:.6f} mHa",
                    flush=True,
                )


if __name__ == "__main__":
    main()
