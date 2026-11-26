from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from experiments._common import H4_FCIDUMP_PATH
from qcmps import (
    Ansatz,
    FCIDumpLoader,
    GlobalQCMPS,
    HFPreset,
    Observable,
    OneSiteOptimizer,
    SO4Gate,
    StarLayerType,
    TwoSiteOptimizer,
)
from qcmps.layers import BrickWallLayerType, LUBondConnectedLayerType


ROOT = Path(__file__).resolve().parent
BASE_DIR = ROOT / "output_test"
OUTPUT_DIR = ROOT / "output_beam"
RESULTS = OUTPUT_DIR / "beam_expansion_results.json"

BASES = {
    "0-1": BASE_DIR / "h4_connected_star_0_1_check.json",
    "0-6": BASE_DIR / "h4_connected_star_0_6_check.json",
    "6-7": BASE_DIR / "h4_connected_star_6_7_check.json",
}


def build_problem(checkpoint: Path) -> tuple[Ansatz, GlobalQCMPS, Observable]:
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
            StarLayerType(SO4Gate, 0, [2]),
        ],
    )
    ansatz = Ansatz(n_qubits)
    ansatz.add_component(HFPreset(n_phys, loader.hf_occupancy()), list(range(n_bond, n_qubits)))
    ansatz.add_component(qcmps, list(range(n_qubits)))
    ansatz.load_checkpoint(checkpoint)

    hamiltonian = Observable(
        loader.hamiltonian,
        list(range(n_phys)),
        constant=loader.nuclear_repulsion,
        label="Total energy",
    )
    return ansatz, qcmps, hamiltonian


def initializer(kind: str, n_parameters: int, seed: int) -> np.ndarray:
    if kind == "identity":
        return np.zeros(n_parameters)
    scale = {"noise-0.005": 0.005, "noise-0.02": 0.02}[kind]
    return np.random.default_rng(seed).uniform(-scale, scale, n_parameters)


def screen_trial(base: str, kind: str, seed: int) -> dict:
    ansatz, qcmps, hamiltonian = build_problem(BASES[base])
    base_energy = float(hamiltonian(ansatz))
    n_new = qcmps.n_phys_qubits * BrickWallLayerType(SO4Gate).n_parameters(qcmps.block_entries)
    new_values = initializer(kind, n_new, seed)

    qcmps.insert_layers(2, [BrickWallLayerType(SO4Gate)], initializer=lambda n: new_values.copy())
    ansatz.rebuild()
    start_energy = float(hamiltonian(ansatz))
    active = qcmps.layer_parameter_groups(2)

    optimizer = OneSiteOptimizer(
        logger=None,
        log_every_n_steps=None,
        max_sweeps=1,
        local_maxiter=5,
        tolerance=0.0,
    )
    result = optimizer.optimize(
        ansatz,
        hamiltonian,
        qcmps,
        active_parameters=active,
    )
    return {
        "base": base,
        "initializer": kind,
        "seed": seed,
        "base_energy": base_energy,
        "start_energy": start_energy,
        "screen_energy": float(result.final_value),
        "screen_nfev": int(result.n_function_evaluations),
        "parameters": qcmps.current_parameters().tolist(),
    }


def relax_trial(trial: dict) -> dict:
    ansatz, qcmps, hamiltonian = build_problem(BASES[trial["base"]])
    qcmps.insert_layers(2, [BrickWallLayerType(SO4Gate)])
    ansatz.rebuild()
    qcmps.update_parameters(np.asarray(trial["parameters"], dtype=float))

    optimizer = TwoSiteOptimizer(
        logger=None,
        log_every_n_steps=None,
        max_sweeps=1,
        local_maxiter=5,
        tolerance=0.0,
    )
    result = optimizer.optimize(ansatz, hamiltonian, qcmps)
    return {
        **trial,
        "relaxed_energy": float(result.final_value),
        "relax_nfev": int(result.n_function_evaluations),
        "energy_variance": float(hamiltonian.var(ansatz)),
        "parameters": qcmps.current_parameters().tolist(),
    }


def save_checkpoint(result: dict, rank: int) -> None:
    ansatz, qcmps, _ = build_problem(BASES[result["base"]])
    qcmps.insert_layers(2, [BrickWallLayerType(SO4Gate)])
    ansatz.rebuild()
    qcmps.update_parameters(np.asarray(result["parameters"], dtype=float))
    path = OUTPUT_DIR / f"rank_{rank}_{result['base'].replace('-', '_')}_{result['initializer']}.json"
    ansatz.save_checkpoint(path)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    trial_specs = []
    for base_index, base in enumerate(BASES):
        for init_index, kind in enumerate(("identity", "noise-0.005", "noise-0.02")):
            trial_specs.append((base, kind, 5100 + 10 * base_index + init_index))

    screened = []
    with ProcessPoolExecutor(max_workers=3) as executor:
        futures = {
            executor.submit(screen_trial, base, kind, seed): (base, kind)
            for base, kind, seed in trial_specs
        }
        for future in as_completed(futures):
            result = future.result()
            screened.append(result)
            print(
                f"SCREEN base={result['base']} init={result['initializer']:11s} "
                f"energy={result['screen_energy']:.12f}",
                flush=True,
            )

    screened.sort(key=lambda item: item["screen_energy"])
    finalists = screened[:2]
    print("Selected finalists:", flush=True)
    for trial in finalists:
        print(
            f"  base={trial['base']} init={trial['initializer']} "
            f"energy={trial['screen_energy']:.12f}",
            flush=True,
        )

    relaxed = []
    with ProcessPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(relax_trial, trial) for trial in finalists]
        for future in as_completed(futures):
            result = future.result()
            relaxed.append(result)
            print(
                f"RELAX base={result['base']} init={result['initializer']:11s} "
                f"energy={result['relaxed_energy']:.12f} "
                f"variance={result['energy_variance']:.8f}",
                flush=True,
            )

    relaxed.sort(key=lambda item: item["relaxed_energy"])
    for rank, result in enumerate(relaxed, start=1):
        save_checkpoint(result, rank)

    serializable_screened = [
        {key: value for key, value in result.items() if key != "parameters"}
        for result in screened
    ]
    serializable_relaxed = [
        {key: value for key, value in result.items() if key != "parameters"}
        for result in relaxed
    ]
    RESULTS.write_text(
        json.dumps(
            {
                "beam_width": 2,
                "screened": serializable_screened,
                "relaxed": serializable_relaxed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    best = relaxed[0]
    print(
        f"BEST base={best['base']} init={best['initializer']} "
        f"energy={best['relaxed_energy']:.12f} variance={best['energy_variance']:.8f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
