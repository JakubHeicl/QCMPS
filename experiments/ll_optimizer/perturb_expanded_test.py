"""Test small reproducible perturbations of the continued 0-6 checkpoint."""
import json
import sys
import time
from pathlib import Path

import numpy as np

from experiments.h4_robust_test.screen_layer_insertions import build_problem
from qcmps import BrickWallLayerType, LocalLinearizationOptimizer, Observable, SO4Gate


ROOT = Path(__file__).resolve().parent / "layer_expansion_test"
SWEEPS = 30
TRIALS = {"small": (0.001, 1801), "medium": (0.005, 1802)}


def main(trial: str) -> None:
    strength, seed = TRIALS[trial]
    output = ROOT / f"h4_0_6_perturb_{trial}.json"
    history_path = ROOT / f"h4_0_6_perturb_{trial}_history.json"
    if output.exists() or history_path.exists():
        raise FileExistsError(f"Perturbation output already exists for {trial}.")

    ansatz, qcmps, hamiltonian = build_problem()
    qcmps.insert_layers(2, [BrickWallLayerType(SO4Gate)])
    ansatz.rebuild()
    ansatz.load_checkpoint(ROOT / "h4_0_6_full_continued.json")
    baseline = hamiltonian(ansatz)
    rng = np.random.default_rng(seed)
    qcmps.update_parameters(qcmps.current_parameters() + rng.uniform(-strength, strength, qcmps.n_parameters))
    initial_energy = hamiltonian(ansatz)
    optimizer = LocalLinearizationOptimizer(max_sweeps=1, tolerance=None)
    number = Observable.particle_number(hamiltonian.qubits)
    history = [initial_energy]
    started = time.perf_counter()
    print(f"{trial}: baseline={baseline:.12f} perturbed={initial_energy:.12f}", flush=True)

    for sweep in range(1, SWEEPS + 1):
        result = optimizer.optimize(ansatz, hamiltonian, qcmps)
        history.append(result.final_value)
        if sweep % 5 == 0:
            data = {
                "source": "h4_0_6_full_continued.json",
                "strength": strength,
                "seed": seed,
                "baseline_energy": baseline,
                "initial_energy": initial_energy,
                "energy_variance": hamiltonian.var(ansatz),
                "particle_number": number(ansatz),
                "particle_number_variance": number.var(ansatz),
                "elapsed_seconds": time.perf_counter() - started,
                "energy_history": history,
            }
            ansatz.save_checkpoint(output)
            history_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(
                f"{trial}: sweep {sweep:2d} E={result.final_value:.12f}, "
                f"vs baseline={(baseline-result.final_value)*1000:.6f} mHa",
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1])
