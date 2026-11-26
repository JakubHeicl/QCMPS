from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.h4_robust_test.screen_layer_insertions import build_problem
from qcmps import SO4Gate, TwoSiteOptimizer
from qcmps.layers import BrickWallLayerType


ROOT = Path(__file__).resolve().parent
MULTISTART_RESULTS = ROOT / "output_expand" / "h4_connected_star_0_6_new_layer_multistart.json"
RESULTS = ROOT / "output_expand" / "h4_connected_star_0_6_multistart_relaxed.json"
CHECKPOINT = ROOT / "output_expand" / "h4_connected_star_0_6_multistart_relaxed_check.json"


def main() -> None:
    trials = json.loads(MULTISTART_RESULTS.read_text(encoding="utf-8"))
    best = min(trials, key=lambda item: item["final_energy"])
    new_parameters = np.asarray(best["parameters"], dtype=float)

    ansatz, qcmps, hamiltonian = build_problem()
    baseline_energy = float(hamiltonian(ansatz))
    qcmps.insert_layers(
        2,
        [BrickWallLayerType(SO4Gate)],
        initializer=lambda n: new_parameters.copy(),
    )
    ansatz.rebuild()
    start_energy = float(hamiltonian(ansatz))
    print(f"Baseline energy: {baseline_energy:.12f}")
    print(f"Selected multistart energy: {start_energy:.12f}")

    optimizer = TwoSiteOptimizer(
        logger=None,
        log_every_n_steps=None,
        max_sweeps=3,
        local_maxiter=10,
        tolerance=1e-9,
    )
    result = optimizer.optimize(ansatz, hamiltonian, qcmps)
    final_energy = float(hamiltonian(ansatz))
    print(f"Sweep history: {result.fun_values_history}")
    print(f"Final energy: {final_energy:.12f}")
    print(f"Improvement from baseline: {1e3 * (baseline_energy - final_energy):.6f} mHa")

    ansatz.save_checkpoint(CHECKPOINT)
    RESULTS.write_text(
        json.dumps(
            {
                "source_seed": best["seed"],
                "source_scale": best["scale"],
                "baseline_energy": baseline_energy,
                "start_energy": start_energy,
                "sweep_history": result.fun_values_history,
                "final_energy": final_energy,
                "improvement": baseline_energy - final_energy,
                "nfev": int(result.n_function_evaluations),
                "energy_variance": float(hamiltonian.var(ansatz)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
