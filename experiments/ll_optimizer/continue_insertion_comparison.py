"""Compare a no-layer control and the best end-insertion candidate."""
import json
import sys
from pathlib import Path

import numpy as np

from experiments.h4_robust_test.screen_layer_insertions import build_problem
from qcmps import BrickWallLayerType, LocalLinearizationOptimizer, Observable, SO4Gate


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "layer_insertion_positions"


def main(name: str) -> None:
    if name not in ("0_1", "0_6"):
        raise ValueError("Expected 0_1 or 0_6")
    output = OUT / f"h4_{name}_control_and_end.json"
    checkpoint = OUT / f"h4_{name}_end_continued.json"
    if output.exists() or checkpoint.exists():
        raise FileExistsError(output)

    ansatz, qcmps, hamiltonian = build_problem()
    ansatz.load_checkpoint(ROOT / "connecting_layer" / f"h4_connected_star_{name}.json")
    baseline = hamiltonian(ansatz)
    control = LocalLinearizationOptimizer(max_sweeps=5, tolerance=None).optimize(
        ansatz, hamiltonian, qcmps
    )
    print(f"{name} control 5 sweeps E={control.final_value:.12f}", flush=True)

    qcmps.insert_layers(3, [BrickWallLayerType(SO4Gate)])
    ansatz.rebuild()
    ansatz.load_checkpoint(OUT / f"h4_{name}_position_3.json")
    prior = json.loads((OUT / f"h4_{name}_positions.json").read_text(encoding="utf-8"))[-1]
    if not np.isclose(hamiltonian(ansatz), prior["full_history"][-1], atol=1e-10, rtol=0):
        raise ValueError("End-insertion checkpoint does not match screening result.")
    optimizer = LocalLinearizationOptimizer(max_sweeps=1, tolerance=None)
    history = [hamiltonian(ansatz)]
    number = Observable.particle_number(hamiltonian.qubits)

    for sweep in range(1, 31):
        result = optimizer.optimize(ansatz, hamiltonian, qcmps)
        history.append(result.final_value)
        if sweep % 10 == 0:
            data = {
                "baseline_energy": baseline,
                "control_history": control.fun_values_history,
                "screening_layer_history": prior["layer_history"],
                "screening_full_history": prior["full_history"],
                "continuation_history": history,
                "energy_variance": hamiltonian.var(ansatz),
                "particle_number": number(ansatz),
                "particle_number_variance": number.var(ansatz),
            }
            ansatz.save_checkpoint(checkpoint)
            output.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(f"{name} end continuation={sweep} E={result.final_value:.12f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
