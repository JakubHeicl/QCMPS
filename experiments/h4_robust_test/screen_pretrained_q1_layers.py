from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.h4_robust_test.screen_layer_insertions import build_problem
from qcmps import SO4Gate, StarLayerType


ROOT = Path(__file__).resolve().parent
Q1_OUTPUT = ROOT / "output"
RESULTS = ROOT / "output_expand" / "h4_connected_star_0_6_q1_layer_screen.json"


def load_q1_parameters(run: int) -> np.ndarray:
    path = Q1_OUTPUT / f"h4_{run}_check.json"
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    component = next(item for item in checkpoint["components"] if item["type"] == "GlobalQCMPS")
    parameters = np.asarray(component["parameters_values"], dtype=float)
    return parameters.reshape(8, SO4Gate.n_parameters()).reshape(-1)


def main() -> None:
    library = [load_q1_parameters(run) for run in range(10)]
    scales = (
        -1.0, -0.5, -0.25, -0.1, -0.03, -0.01, -0.003, -0.001,
        0.001, 0.003, 0.01, 0.03, 0.1, 0.25, 0.5, 1.0,
    )
    results = []

    for target in (1, 2):
        for position in range(4):
            ansatz, qcmps, hamiltonian = build_problem()
            initial_energy = float(hamiltonian(ansatz))
            qcmps.insert_layers(position, [StarLayerType(SO4Gate, 0, [target])])
            ansatz.rebuild()
            active = np.concatenate(qcmps.layer_parameter_groups(position))
            objective = ansatz.objective(hamiltonian, qcmps, parameter_groups=active)

            for run, parameters in enumerate(library):
                for scale in scales:
                    energy = float(objective(scale * parameters))
                    results.append(
                        {
                            "run": run,
                            "target": target,
                            "position": position,
                            "scale": scale,
                            "energy": energy,
                            "improvement": initial_energy - energy,
                        }
                    )

    results.sort(key=lambda item: item["energy"])
    print("Best pretrained q=1 layer candidates:")
    for item in results[:20]:
        print(
            f"run={item['run']} target={item['target']} position={item['position']} "
            f"scale={item['scale']:5.2f} energy={item['energy']:.12f} "
            f"drop={1e3 * item['improvement']:.6f} mHa"
        )

    RESULTS.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
