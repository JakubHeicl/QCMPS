from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from experiments.h4_robust_test.screen_layer_insertions import build_problem
from qcmps import SO4Gate
from qcmps.layers import BrickWallLayerType


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "output_expand" / "h4_connected_star_0_6_new_layer_multistart.json"


def run_trial(seed: int, scale: float) -> dict:
    ansatz, qcmps, hamiltonian = build_problem()
    baseline_energy = float(hamiltonian(ansatz))

    rng = np.random.default_rng(seed)
    n_new = qcmps.n_phys_qubits * BrickWallLayerType(SO4Gate).n_parameters(qcmps.block_entries)
    start = rng.uniform(-scale, scale, n_new)

    qcmps.insert_layers(2, [BrickWallLayerType(SO4Gate)], initializer=lambda n: start)
    ansatz.rebuild()
    active = np.concatenate(qcmps.layer_parameter_groups(2))
    objective = ansatz.objective(hamiltonian, qcmps, parameter_groups=active)
    start_energy = float(objective(start))

    result = minimize(
        objective,
        start,
        method="COBYLA",
        options={"maxiter": 2000, "rhobeg": 0.05, "tol": 1e-8},
    )
    return {
        "seed": seed,
        "scale": scale,
        "baseline_energy": baseline_energy,
        "start_energy": start_energy,
        "final_energy": float(result.fun),
        "improvement": float(baseline_energy - result.fun),
        "nfev": int(result.nfev),
        "parameters": result.x.tolist(),
    }


def main() -> None:
    trials = [
        (3101, 0.02), (3102, 0.02),
        (3201, 0.05), (3202, 0.05),
        (3301, 0.10), (3302, 0.10),
        (3401, 0.20), (3402, 0.20),
    ]
    results = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(run_trial, seed, scale): (seed, scale) for seed, scale in trials}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"seed={result['seed']} scale={result['scale']:.2f} "
                f"start={result['start_energy']:.12f} final={result['final_energy']:.12f} "
                f"drop={1e3 * result['improvement']:.6f} mHa",
                flush=True,
            )

    results.sort(key=lambda item: item["final_energy"])
    RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")
    best = results[0]
    print(
        f"Best: seed={best['seed']} scale={best['scale']:.2f}, "
        f"energy={best['final_energy']:.12f}, "
        f"drop={1e3 * best['improvement']:.6f} mHa"
    )


if __name__ == "__main__":
    main()
