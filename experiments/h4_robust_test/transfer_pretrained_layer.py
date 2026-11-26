from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from experiments.h4_robust_test.screen_layer_insertions import build_problem
from experiments._common import H4_FCIDUMP_PATH
from qcmps import (
    Ansatz,
    FCIDumpLoader,
    GlobalQCMPS,
    HFPreset,
    Observable,
    SO4Gate,
    StarLayerType,
    TwoSiteOptimizer,
)
from qcmps.layers import BrickWallLayerType, LUBondConnectedLayerType


ROOT = Path(__file__).resolve().parent
SOURCE_CHECKPOINT = ROOT / "output_expand" / "h4_connected_star_0_1_expanded_check.json"
OUTPUT_CHECKPOINT = ROOT / "output_expand" / "h4_connected_star_0_6_pretrained_layer_check.json"
OUTPUT_RESULTS = ROOT / "output_expand" / "h4_connected_star_0_6_pretrained_layer.json"


def load_pretrained_layer() -> np.ndarray:
    loader = FCIDumpLoader(H4_FCIDUMP_PATH)
    loader.interleave_spin_orbitals()
    n_phys = loader.n_spin_orbitals
    n_bond = 2
    n_qubits = n_phys + n_bond

    qcmps = GlobalQCMPS(
        n_phys,
        n_bond,
        [
            StarLayerType(SO4Gate, 0, [1]),
            LUBondConnectedLayerType(SO4Gate, [1, 2]),
            BrickWallLayerType(SO4Gate),
            StarLayerType(SO4Gate, 0, [2]),
        ],
    )
    ansatz = Ansatz(n_qubits)
    ansatz.add_component(HFPreset(n_phys, loader.hf_occupancy()), list(range(n_bond, n_qubits)))
    ansatz.add_component(qcmps, list(range(n_qubits)))
    ansatz.load_checkpoint(SOURCE_CHECKPOINT)

    indices = np.concatenate(qcmps.layer_parameter_groups(2))
    return qcmps.current_parameters()[indices]


def main() -> None:
    pretrained = load_pretrained_layer()
    ansatz, qcmps, hamiltonian = build_problem()
    initial_energy = float(hamiltonian(ansatz))

    qcmps.insert_layers(2, [BrickWallLayerType(SO4Gate)])
    ansatz.rebuild()
    active_groups = qcmps.layer_parameter_groups(2)
    active = np.concatenate(active_groups)
    objective = ansatz.objective(hamiltonian, qcmps, parameter_groups=active)

    scales = np.array([-1.0, -0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25])
    scale_energies = [float(objective(scale * pretrained)) for scale in scales]
    best_index = int(np.argmin(scale_energies))
    best_scale = float(scales[best_index])
    best_parameters = best_scale * pretrained

    print(f"Initial 0-6 energy: {initial_energy:.12f}")
    print(f"Pretrained layer RMS: {np.sqrt(np.mean(pretrained**2)):.6f}")
    for scale, energy in zip(scales, scale_energies, strict=True):
        print(f"scale={scale:5.2f}: {energy:.12f} (drop={1e3 * (initial_energy - energy):.6f} mHa)")

    local_result = minimize(
        objective,
        best_parameters,
        method="COBYLA",
        options={"maxiter": 1000, "rhobeg": 0.02, "tol": 1e-8},
    )
    objective(local_result.x)
    local_energy = float(hamiltonian(ansatz))
    print(f"After pretrained-layer optimization: {local_energy:.12f}")

    full_optimizer = TwoSiteOptimizer(
        logger=None,
        log_every_n_steps=None,
        max_sweeps=3,
        local_maxiter=10,
        tolerance=1e-9,
    )
    full_result = full_optimizer.optimize(ansatz, hamiltonian, qcmps)
    final_energy = float(hamiltonian(ansatz))
    print(f"After full two-site optimization: {final_energy:.12f}")

    ansatz.save_checkpoint(OUTPUT_CHECKPOINT)
    OUTPUT_RESULTS.write_text(
        json.dumps(
            {
                "initial_energy": initial_energy,
                "pretrained_layer_rms": float(np.sqrt(np.mean(pretrained**2))),
                "scales": scales.tolist(),
                "scale_energies": scale_energies,
                "best_scale": best_scale,
                "local_energy": local_energy,
                "local_nfev": int(local_result.nfev),
                "final_energy": final_energy,
                "full_nfev": int(full_result.n_function_evaluations),
                "full_sweep_history": full_result.fun_values_history,
                "energy_variance": float(hamiltonian.var(ansatz)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
