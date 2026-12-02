"""Dense two-site MPS reference in the exact qubit basis used by QCMPS.

Intended for H4 only: the full 2**8 Hamiltonian is formed in memory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from qcmps import FCIDumpLoader


DIRECTORY = Path(__file__).resolve().parent
FCIDUMP = DIRECTORY / "H4_FCIDUMP"
OUTPUT = DIRECTORY / "H4_spin_qubit_dmrg_reference.json"


def random_mps(n: int, bond: int, rng: np.random.Generator) -> list[np.ndarray]:
    dims = [min(bond, 2**i, 2**(n-i)) for i in range(n + 1)]
    return [rng.normal(size=(dims[i], 2, dims[i + 1])) for i in range(n)]


def canonicalize(mps: list[np.ndarray], position: int) -> None:
    """Put the orthogonality center on the two sites at position, position+1."""
    for i in range(position):
        left, _, right = mps[i].shape
        q, r = np.linalg.qr(mps[i].reshape(left * 2, right, order="F"), mode="reduced")
        mps[i] = q.reshape(left, 2, q.shape[1], order="F")
        mps[i + 1] = np.einsum("ab,bsc->asc", r, mps[i + 1])

    for i in range(len(mps) - 1, position + 1, -1):
        left, _, right = mps[i].shape
        mat = mps[i].reshape(left, 2 * right, order="F")
        q, r = np.linalg.qr(mat.T, mode="reduced")
        mps[i] = q.T.reshape(q.shape[1], 2, right, order="F")
        mps[i - 1] = np.einsum("asb,bc->asc", mps[i - 1], r.T)


def bases(mps: list[np.ndarray], position: int) -> tuple[np.ndarray, np.ndarray]:
    left = np.ones((1, 1))
    for tensor in mps[:position]:
        left = np.einsum("xa,asb->xsb", left, tensor).reshape(-1, tensor.shape[2], order="F")

    right = np.ones((1, 1))
    for tensor in reversed(mps[position + 2:]):
        right = np.einsum("asb,yb->sya", tensor, right).reshape(-1, tensor.shape[0], order="F")
    return left, right


def statevector(mps: list[np.ndarray]) -> np.ndarray:
    state = np.ones((1, 1))
    for tensor in mps:
        state = np.einsum("xa,asb->xsb", state, tensor).reshape(-1, tensor.shape[2], order="F")
    return state[:, 0]


def update_pair(mps: list[np.ndarray], position: int, hamiltonian: np.ndarray, bond: int) -> float:
    canonicalize(mps, position)
    previous_pair = (mps[position].copy(), mps[position + 1].copy())
    previous_state = statevector(mps)
    previous_energy = float(
        (previous_state @ hamiltonian @ previous_state) / (previous_state @ previous_state)
    )
    left, right = bases(mps, position)
    embedding = np.kron(right, np.kron(np.eye(4), left))
    if not np.allclose(embedding.T @ embedding, np.eye(embedding.shape[1]), atol=1e-10):
        raise RuntimeError("Local MPS basis is not orthonormal.")

    effective = embedding.T @ hamiltonian @ embedding
    effective = (effective + effective.T) / 2
    _, vector = eigh(effective, subset_by_index=[0, 0])
    tensor = vector[:, 0].reshape(left.shape[1], 2, 2, right.shape[1], order="F")
    matrix = tensor.reshape(left.shape[1] * 2, 2 * right.shape[1], order="F")
    u, singular_values, vh = np.linalg.svd(matrix, full_matrices=False)
    keep = min(bond, len(singular_values))
    mps[position] = u[:, :keep].reshape(left.shape[1], 2, keep, order="F")
    mps[position + 1] = (singular_values[:keep, None] * vh[:keep]).reshape(
        keep, 2, right.shape[1], order="F"
    )
    state = statevector(mps)
    energy = float((state @ hamiltonian @ state) / (state @ state))
    if energy > previous_energy:
        mps[position], mps[position + 1] = previous_pair
        return previous_energy
    return energy


def run(seed: int, hamiltonian: np.ndarray, bond: int, max_sweeps: int, tolerance: float) -> tuple[dict, np.ndarray]:
    mps = random_mps(8, bond, np.random.default_rng(seed))
    history = []
    best_energy = np.inf
    best_state = None
    best_restart = None
    best_sweep = 0
    for sweep in range(max_sweeps):
        for position in list(range(7)) + list(range(5, -1, -1)):
            update_pair(mps, position, hamiltonian, bond)
        state = statevector(mps)
        state /= np.linalg.norm(state)
        energy = float(state @ hamiltonian @ state)
        history.append(energy)
        if energy < best_energy:
            best_energy = energy
            best_state = state.copy()
            best_sweep = sweep + 1
        print(f"seed={seed} sweep={sweep + 1} electronic_energy={energy:.12f}", flush=True)
        if len(history) > 1 and abs(history[-1] - history[-2]) < tolerance:
            break
    return {"seed": seed, "best_sweep": best_sweep, "energies_electronic": history}, best_state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bond", type=int, default=4)
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--max-sweeps", type=int, default=40)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--overwrite", action="store_true", help="Replace the specified output file.")
    args = parser.parse_args()
    if args.bond < 1 or args.restarts < 1 or args.max_sweeps < 1 or args.tolerance <= 0:
        parser.error("Bond dimension, restarts, sweeps and tolerance must be positive.")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {args.output}")

    loader = FCIDumpLoader(FCIDUMP)
    loader.interleave_spin_orbitals()
    if loader.n_spin_orbitals != 8:
        raise ValueError("This dense reference is intended for eight H4 spin qubits.")
    matrix = loader.hamiltonian.to_matrix()
    if not np.allclose(matrix.imag, 0, atol=1e-12, rtol=0):
        raise ValueError("The dense reference currently supports a real Hamiltonian only.")
    hamiltonian = matrix.real
    exact_values, _ = eigh(hamiltonian, subset_by_index=[0, 0])
    results = []
    best_energy = np.inf
    best_state = None
    for seed in range(args.restarts):
        result, state = run(seed, hamiltonian, args.bond, args.max_sweeps, args.tolerance)
        results.append(result)
        energy = result["energies_electronic"][result["best_sweep"] - 1]
        if energy < best_energy:
            best_energy = energy
            best_state = state
            best_restart = seed

    probabilities = best_state**2
    number = np.array([i.bit_count() for i in range(256)])
    alpha = np.array([sum((i >> (2 * j)) & 1 for j in range(4)) for i in range(256)])
    beta = number - alpha
    mean_n = float(probabilities @ number)
    expectation = float(best_state @ hamiltonian @ best_state)
    variance = float(np.linalg.norm(hamiltonian @ best_state) ** 2 - expectation ** 2)
    metadata = {
        "system": "H4",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "fcidump": FCIDUMP.name,
        "fcidump_sha256": hashlib.sha256(FCIDUMP.read_bytes()).hexdigest(),
        "method": "dense two-site MPS sweeps over exact QCMPS qubit Hamiltonian; reject energy-increasing truncations",
        "qubit_mapping": "FCIDumpLoader.interleave_spin_orbitals; Jordan-Wigner then qubit permutation",
        "sites": 8,
        "site_dimension": 2,
        "bond_dimension": args.bond,
        "sector_constraint": "none; particle number and N_alpha=N_beta=2 checked after optimization; total spin not checked",
        "max_sweeps": args.max_sweeps,
        "tolerance_hartree": args.tolerance,
        "energy_hartree": best_energy + loader.nuclear_repulsion,
        "best_restart": best_restart,
        "exact_global_energy_hartree": float(exact_values[0]) + loader.nuclear_repulsion,
        "energy_variance": variance,
        "particle_number": mean_n,
        "particle_number_variance": float(probabilities @ number**2 - mean_n**2),
        "target_sector_probability": float(probabilities[(alpha == 2) & (beta == 2)].sum()),
        "attempts": results,
        "note": "Variational numerical result, not a proof of the global optimum at this bond dimension.",
    }
    args.output.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Best total energy: {metadata['energy_hartree']:.12f}", flush=True)
    print(f"Target sector probability: {metadata['target_sector_probability']:.12f}", flush=True)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
