from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from experiments.h4_robust_test.screen_layer_insertions import build_problem
from qcmps import SO4Gate
from qcmps.layers import BrickWallLayerType


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "output_expand" / "h4_connected_star_0_6_adaptive_scan.json"


def main() -> None:
    ansatz, qcmps, hamiltonian = build_problem()
    initial_energy = float(hamiltonian(ansatz))
    qcmps.insert_layers(2, [BrickWallLayerType(SO4Gate)])
    ansatz.rebuild()

    active = np.concatenate(qcmps.layer_parameter_groups(2))
    objective = ansatz.objective(hamiltonian, qcmps, parameter_groups=active)
    zero = np.zeros(len(active))
    angles = (-np.pi / 2, -1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0, np.pi / 2)
    candidates = []

    for parameter in range(len(active)):
        for angle in angles:
            values = zero.copy()
            values[parameter] = angle
            energy = float(objective(values))
            candidates.append(
                {
                    "parameter": parameter,
                    "component_parameter": int(active[parameter]),
                    "block": parameter // 12,
                    "gate": "physical-bond" if parameter % 12 < 6 else "bond-bond",
                    "gate_parameter": parameter % 6,
                    "angle": float(angle),
                    "energy": energy,
                    "improvement": initial_energy - energy,
                }
            )

    candidates.sort(key=lambda item: item["energy"])
    print(f"Initial energy: {initial_energy:.12f}")
    print("Best individual new-layer rotations:")
    for item in candidates[:20]:
        print(
            f"block={item['block']} gate={item['gate']:13s} p={item['gate_parameter']} "
            f"angle={item['angle']: .6f} energy={item['energy']:.12f} "
            f"drop={1e3 * item['improvement']:.6f} mHa"
        )

    best = candidates[0]
    sparse_start = zero.copy()
    sparse_start[best["parameter"]] = best["angle"]
    local_result = minimize(
        objective,
        sparse_start,
        method="COBYLA",
        options={"maxiter": 1000, "rhobeg": 0.05, "tol": 1e-8},
    )
    print(
        f"After optimizing full new layer from sparse start: {local_result.fun:.12f} "
        f"(drop={1e3 * (initial_energy - local_result.fun):.6f} mHa)"
    )

    RESULTS.write_text(
        json.dumps(
            {
                "initial_energy": initial_energy,
                "candidates": candidates,
                "local_energy": float(local_result.fun),
                "local_nfev": int(local_result.nfev),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
