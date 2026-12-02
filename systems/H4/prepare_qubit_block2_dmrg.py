"""Run Block2 Pauli-mode DMRG on the exact H4 QCMPS qubit Hamiltonian."""
import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes


DIRECTORY = Path(__file__).resolve().parent
INPUT = DIRECTORY / "H4_qubit_hamiltonian.json"
OUTPUT = DIRECTORY / "H4_qubit_block2_dmrg_reference.json"


def number_terms(sites: list[int], n_sites: int) -> tuple[list[tuple[str, float]], float]:
    terms = []
    for i in sites:
        label = ["I"] * n_sites
        label[i] = "Z"
        terms.append(("".join(label), -0.5))
    return terms, len(sites) / 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--bonds", nargs="+", type=int, default=[4, 16])
    parser.add_argument("--restarts", type=int, default=5)
    parser.add_argument("--sweeps", type=int, default=60)
    parser.add_argument("--refine-sweeps", type=int, default=80)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    source = json.loads(INPUT.read_text(encoding="utf-8"))
    n = source["n_sites"]
    if n != 8:
        raise ValueError("Expected 8 qubits for H4.")
    terms = [(label, coeff) for label, coeff in source["pauli_terms"]]
    if any(label.count("Y") % 2 for label, _ in terms):
        raise ValueError("Real Pauli-mode requires an even number of Y operators per term.")
    results = []
    with tempfile.TemporaryDirectory(prefix="qcmps_h4_block2_") as scratch:
        driver = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SGB, n_threads=1, stack_mem=1 << 30)
        driver.initialize_system(n_sites=n, pauli_mode=True)
        mpo = driver.get_mpo_any_pauli(terms, ecore=source["nuclear_repulsion"], iprint=0)
        n_terms, n_constant = number_terms(list(range(n)), n)
        number_mpo = driver.get_mpo_any_pauli(n_terms, ecore=n_constant, iprint=0)
        n2_terms = []
        for i in range(n):
            label = ["I"] * n
            label[i] = "Z"
            n2_terms.append(("".join(label), -n / 2))
            for j in range(i + 1, n):
                label = ["I"] * n
                label[i] = label[j] = "Z"
                n2_terms.append(("".join(label), 0.5))
        n2_constant = (n * n + n) / 4
        number_squared_mpo = driver.get_mpo_any_pauli(n2_terms, ecore=n2_constant, iprint=0)
        na_terms, na_constant = number_terms(list(range(0, n, 2)), n)
        nb_terms, nb_constant = number_terms(list(range(1, n, 2)), n)
        alpha_mpo = driver.get_mpo_any_pauli(na_terms, ecore=na_constant, iprint=0)
        beta_mpo = driver.get_mpo_any_pauli(nb_terms, ecore=nb_constant, iprint=0)

        for bond in args.bonds:
            for seed in range(args.restarts):
                driver.bw.b.Random.rand_seed(seed)
                ket = driver.get_random_mps(tag=f"M{bond}R{seed}", bond_dim=bond, dot=2)
                energy = float(np.asarray(driver.dmrg(
                    mpo, ket, n_sweeps=args.sweeps, tol=1e-10,
                    bond_dims=[bond] * args.sweeps,
                    noises=[1e-4] * 4 + [1e-5] * 4 + [0.0] * max(0, args.sweeps - 8),
                    thrds=[1e-12] * args.sweeps, cutoff=0.0, iprint=0,
                )).reshape(-1)[0])
                # In this Block2 version expectation on a two-site MPS omits
                # the MPO constant; on a one-site MPS it includes it.
                actual = float(np.real(driver.expectation(ket, mpo, ket))) + source["nuclear_repulsion"]
                two_site_energy = actual
                if args.refine_sweeps:
                    energy = float(np.asarray(driver.dmrg(
                        mpo, ket, n_sweeps=args.refine_sweeps, tol=1e-12,
                        bond_dims=[bond] * args.refine_sweeps, noises=[0.0] * args.refine_sweeps,
                        thrds=[1e-13] * args.refine_sweeps, cutoff=0.0,
                        twosite_to_onesite=1, iprint=0,
                    )).reshape(-1)[0])
                constant_factor = 1 if ket.dot == 2 else 0
                actual = float(np.real(driver.expectation(ket, mpo, ket))) + constant_factor * source["nuclear_repulsion"]
                if ket.dot == 1 and abs(actual - energy) > 1e-7:
                    raise ValueError("Refined state energy disagrees with Block2 DMRG output.")
                number = float(np.real(driver.expectation(ket, number_mpo, ket))) + constant_factor * n_constant
                number_squared = float(np.real(driver.expectation(ket, number_squared_mpo, ket))) + constant_factor * n2_constant
                entry = {
                    "bond_dimension": bond,
                    "seed": seed,
                    "energy_hartree": actual,
                    "two_site_state_energy_hartree": two_site_energy,
                    "dmrg_reported_energy_hartree": energy,
                    "particle_number": number,
                    "particle_number_variance": number_squared - number**2,
                    "alpha_number": float(np.real(driver.expectation(ket, alpha_mpo, ket))) + constant_factor * na_constant,
                    "beta_number": float(np.real(driver.expectation(ket, beta_mpo, ket))) + constant_factor * nb_constant,
                }
                results.append(entry)
                print(f"D={bond} seed={seed} energy={actual:.12f} N={entry['particle_number']:.9f}", flush=True)

    args.output.write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "Block2 two-site DMRG followed by one-site refinement, SGB Pauli mode",
        "input": INPUT.name,
        "fcidump_sha256": source["fcidump_sha256"],
        "site_order": source["site_order"],
        "n_sites": n,
        "local_dimension": 2,
        "sector_constraint": "none; Pauli mode does not enforce quantum numbers",
        "exact_global_energy_hartree": source["exact_global_energy"],
        "restarts": args.restarts,
        "max_sweeps": args.sweeps,
        "refinement_sweeps": args.refine_sweeps,
        "results": results,
    }, indent=2), encoding="utf-8")
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
