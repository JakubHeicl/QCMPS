"""Continue the expanded H4 states with full local linearization sweeps."""
import json
import sys
import time
from pathlib import Path

import numpy as np

from experiments.h4_robust_test.screen_layer_insertions import build_problem
from qcmps import BrickWallLayerType, LocalLinearizationOptimizer, Observable, SO4Gate


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "layer_expansion_test"
SWEEPS = 100


def main(name: str) -> None:
    if name not in ("0_1", "0_6"):
        raise ValueError("Expected 0_1 or 0_6.")
    checkpoint = OUTPUT / f"h4_{name}_full_continued.json"
    results_path = OUTPUT / f"h4_{name}_full_continued_history.json"
    if checkpoint.exists() or results_path.exists():
        raise FileExistsError(f"Continuation output already exists for {name}.")

    ansatz, qcmps, hamiltonian = build_problem()
    qcmps.insert_layers(2, [BrickWallLayerType(SO4Gate)])
    ansatz.rebuild()
    ansatz.load_checkpoint(OUTPUT / f"h4_{name}_full_relaxed.json")
    initial_energy = hamiltonian(ansatz)
    initial_variance = hamiltonian.var(ansatz)
    initial_state = ansatz.statevector()
    number = Observable.particle_number(hamiltonian.qubits)
    optimizer = LocalLinearizationOptimizer(max_sweeps=1, tolerance=None)
    history = [initial_energy]
    started = time.perf_counter()
    print(f"{name}: start E={initial_energy:.12f}", flush=True)

    for sweep in range(1, SWEEPS + 1):
        result = optimizer.optimize(ansatz, hamiltonian, qcmps)
        history.append(result.final_value)

        if sweep % 10 == 0 or sweep == SWEEPS:
            state = ansatz.statevector()
            data = {
                "source": f"h4_{name}_full_relaxed.json",
                "initial_energy": initial_energy,
                "initial_energy_variance": initial_variance,
                "energy_variance": hamiltonian.var(ansatz),
                "particle_number": number(ansatz),
                "particle_number_variance": number.var(ansatz),
                "full_state_fidelity": float(abs(np.vdot(initial_state.data, state.data)) ** 2),
                "elapsed_seconds": time.perf_counter() - started,
                "energy_history": history,
            }
            ansatz.save_checkpoint(checkpoint)
            results_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(
                f"{name}: sweep {sweep:3d} E={result.final_value:.12f}, "
                f"drop={(initial_energy-result.final_value)*1000:.6f} mHa, "
                f"last={(history[-2]-history[-1])*1000:.6f} mHa",
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1])
