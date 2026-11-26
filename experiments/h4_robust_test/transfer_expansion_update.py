from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from experiments.h4_robust_test.screen_layer_insertions import build_problem
from experiments._common import H4_FCIDUMP_PATH
from qcmps import Ansatz, FCIDumpLoader, GlobalQCMPS, HFPreset, SO4Gate, StarLayerType
from qcmps.layers import BrickWallLayerType, LUBondConnectedLayerType


ROOT = Path(__file__).resolve().parent
BASE_01 = ROOT / "output_test" / "h4_connected_star_0_1_check.json"
EXPANDED_01 = ROOT / "output_expand" / "h4_connected_star_0_1_expanded_check.json"
RESULTS = ROOT / "output_expand" / "h4_connected_star_0_6_expansion_update.json"


def load_parameters(path: Path, expanded: bool) -> tuple[GlobalQCMPS, np.ndarray]:
    loader = FCIDumpLoader(H4_FCIDUMP_PATH)
    loader.interleave_spin_orbitals()
    n_phys = loader.n_spin_orbitals
    n_bond = 2
    n_qubits = n_phys + n_bond
    layers = [
        StarLayerType(SO4Gate, 0, [1]),
        LUBondConnectedLayerType(SO4Gate, [1, 2]),
    ]
    if expanded:
        layers.append(BrickWallLayerType(SO4Gate))
    layers.append(StarLayerType(SO4Gate, 0, [2]))

    qcmps = GlobalQCMPS(n_phys, n_bond, layers)
    ansatz = Ansatz(n_qubits)
    ansatz.add_component(HFPreset(n_phys, loader.hf_occupancy()), list(range(n_bond, n_qubits)))
    ansatz.add_component(qcmps, list(range(n_qubits)))
    ansatz.load_checkpoint(path)
    return qcmps, qcmps.current_parameters()


def main() -> None:
    base_qcmps, base_values = load_parameters(BASE_01, expanded=False)
    expanded_qcmps, expanded_values = load_parameters(EXPANDED_01, expanded=True)

    base_blocks = base_values.reshape(base_qcmps.n_phys_qubits, base_qcmps.num_block_params)
    expanded_blocks = expanded_values.reshape(
        expanded_qcmps.n_phys_qubits,
        expanded_qcmps.num_block_params,
    )

    expanded_old = np.concatenate(
        [expanded_blocks[:, :12], expanded_blocks[:, 24:30]], axis=1
    )
    old_update = expanded_old - base_blocks
    new_layer = expanded_blocks[:, 12:24]

    ansatz, target_qcmps, hamiltonian = build_problem()
    initial_energy = float(hamiltonian(ansatz))
    target_base = target_qcmps.current_parameters().reshape(8, 18)
    target_qcmps.insert_layers(2, [BrickWallLayerType(SO4Gate)])
    ansatz.rebuild()

    def parameters_at(scale: float) -> np.ndarray:
        old = target_base + scale * old_update
        return np.concatenate(
            [old[:, :12], scale * new_layer, old[:, 12:18]], axis=1
        ).reshape(-1)

    def energy_at(scale: float) -> float:
        target_qcmps.update_parameters(parameters_at(scale))
        return float(hamiltonian(ansatz))

    scales = np.array([-1.0, -0.5, -0.25, -0.1, -0.03, 0.0, 0.03, 0.1, 0.25, 0.5, 1.0])
    energies = [energy_at(float(scale)) for scale in scales]
    print(f"Initial energy: {initial_energy:.12f}")
    print(f"Old-update RMS: {np.sqrt(np.mean(old_update**2)):.6f}")
    print(f"New-layer RMS: {np.sqrt(np.mean(new_layer**2)):.6f}")
    for scale, energy in zip(scales, energies, strict=True):
        print(f"scale={scale:6.2f}: {energy:.12f} (drop={1e3 * (initial_energy - energy):.6f} mHa)")

    scalar_result = minimize_scalar(
        energy_at,
        bounds=(-0.1, 0.1),
        method="bounded",
        options={"xatol": 1e-7, "maxiter": 100},
    )
    print(f"Best scalar update: scale={scalar_result.x:.8f}, energy={scalar_result.fun:.12f}")

    RESULTS.write_text(
        json.dumps(
            {
                "initial_energy": initial_energy,
                "old_update_rms": float(np.sqrt(np.mean(old_update**2))),
                "new_layer_rms": float(np.sqrt(np.mean(new_layer**2))),
                "scales": scales.tolist(),
                "energies": energies,
                "best_scale": float(scalar_result.x),
                "best_energy": float(scalar_result.fun),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
