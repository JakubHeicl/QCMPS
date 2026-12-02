"""Briefly relax all gates after optimizing the inserted H4 layer."""
import json
import time
from pathlib import Path

import numpy as np

from experiments.h4_robust_test.screen_layer_insertions import build_problem
from qcmps import BrickWallLayerType, LocalLinearizationOptimizer, Observable, SO4Gate


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "layer_expansion_test"
SWEEPS = 20


def main() -> None:
    for name in ("0_1", "0_6"):
        for suffix in ("full_relaxed.json", "full_relaxed_history.json"):
            path = OUTPUT / f"h4_{name}_{suffix}"
            if path.exists():
                raise FileExistsError(f"Experiment output already exists: {path}")

    for name in ("0_1", "0_6"):
        ansatz, qcmps, hamiltonian = build_problem()
        qcmps.insert_layers(2, [BrickWallLayerType(SO4Gate)])
        ansatz.rebuild()
        ansatz.load_checkpoint(OUTPUT / f"h4_{name}_expanded.json")

        initial_energy = hamiltonian(ansatz)
        initial_variance = hamiltonian.var(ansatz)
        initial_state = ansatz.statevector()
        initial_parameters = qcmps.current_parameters()
        active = np.concatenate(qcmps.layer_parameter_groups(2))
        old_mask = np.ones(qcmps.n_parameters, dtype=bool)
        old_mask[active] = False
        number = Observable.particle_number(hamiltonian.qubits)
        optimizer = LocalLinearizationOptimizer(max_sweeps=1, tolerance=None)
        history = [initial_energy]
        started = time.perf_counter()

        print(f"{name} start E={initial_energy:.12f}, var={initial_variance:.12f}", flush=True)
        for sweep in range(1, SWEEPS + 1):
            result = optimizer.optimize(ansatz, hamiltonian, qcmps)
            history.append(result.final_value)

            if sweep % 5 == 0 or sweep == SWEEPS:
                state = ansatz.statevector()
                params = qcmps.current_parameters()
                results = {
                    "source": f"h4_{name}_expanded.json",
                    "initial_energy": initial_energy,
                    "initial_energy_variance": initial_variance,
                    "energy_variance": hamiltonian.var(ansatz),
                    "particle_number": number(ansatz),
                    "particle_number_variance": number.var(ansatz),
                    "full_state_fidelity": float(abs(np.vdot(initial_state.data, state.data)) ** 2),
                    "old_parameter_change_norm": float(np.linalg.norm(params[old_mask] - initial_parameters[old_mask])),
                    "new_parameter_change_norm": float(np.linalg.norm(params[active] - initial_parameters[active])),
                    "elapsed_seconds": time.perf_counter() - started,
                    "energy_history": history,
                }
                ansatz.save_checkpoint(OUTPUT / f"h4_{name}_full_relaxed.json")
                (OUTPUT / f"h4_{name}_full_relaxed_history.json").write_text(
                    json.dumps(results, indent=2), encoding="utf-8"
                )
                print(
                    f"{name} sweep {sweep:2d}: E={result.final_value:.12f}, "
                    f"drop={(initial_energy-result.final_value)*1000:.6f} mHa, "
                    f"last={(history[-2]-history[-1])*1000:.6f} mHa",
                    flush=True,
                )


if __name__ == "__main__":
    main()
