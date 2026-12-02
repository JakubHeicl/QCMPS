"""Compute H6 D=2 qubit-MPS references using Block2 Pauli mode."""
import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes


DIRECTORY = Path(__file__).resolve().parent
INPUT = DIRECTORY / "H6_qubit_dmrg_input.json"
OUTPUT = DIRECTORY / "H6_qubit_dmrg_reference.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restarts", type=int, default=8)
    parser.add_argument("--sweeps", type=int, default=60)
    parser.add_argument("--refine-sweeps", type=int, default=80)
    parser.add_argument("--hf-start", action="store_true")
    parser.add_argument("--penalty", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    source = json.loads(INPUT.read_text(encoding="utf-8"))
    if args.penalty != 1.0:
        hamiltonian = source["operators"]["hamiltonian"]
        penalty = source["operators"]["penalty"]
        coefficients = {}
        for label, coefficient in hamiltonian["terms"]:
            coefficients[label] = coefficients.get(label, 0.0) + coefficient
        for label, coefficient in penalty["terms"]:
            coefficients[label] = coefficients.get(label, 0.0) + args.penalty * coefficient
        source["operators"]["objective"] = {
            "terms": [[label, value] for label, value in coefficients.items() if abs(value) > 1e-12],
            "constant": hamiltonian["constant"] + args.penalty * penalty["constant"],
        }
    results = []

    with tempfile.TemporaryDirectory(prefix="qcmps_h6_block2_") as scratch:
        driver = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SGB, n_threads=1, stack_mem=1 << 30)
        driver.initialize_system(n_sites=source["n_sites"], pauli_mode=True)
        mpos = {}

        for name, operator in source["operators"].items():
            terms = [(label, coefficient) for label, coefficient in operator["terms"]]
            if any(label.count("Y") % 2 for label, _ in terms):
                raise ValueError(f"Operator {name} has a term with an odd number of Y operators.")
            print(f"Building MPO: {name}, {len(terms)} Pauli terms", flush=True)
            mpos[name] = driver.get_mpo_any_pauli(terms, ecore=operator["constant"], iprint=0)

        if args.hf_start:
            bias_terms = []
            for site in range(source["n_sites"]):
                label = ["I"] * source["n_sites"]
                label[site] = "Z"
                bias_terms.append(("".join(label), 5.0 if site < 6 else -5.0))
            mpos["hf_bias"] = driver.get_mpo_any_pauli(bias_terms, ecore=60.0, iprint=0)

        def expectation(ket, name):
            if ket.dot != 1:
                raise ValueError("Measurements require the validated one-site MPS form.")
            return float(np.real(driver.expectation(ket, mpos[name], ket)))

        for target in ("hamiltonian", "objective"):
            starts = list(range(args.restarts)) + (["hf"] if args.hf_start else [])
            for seed in starts:
                if seed == "hf":
                    driver.bw.b.Random.rand_seed(1234)
                    ket = driver.get_random_mps(tag=f"{target[0].upper()}HF", bond_dim=2, dot=2)
                    driver.dmrg(
                        mpos["hf_bias"], ket, n_sweeps=10, tol=1e-12,
                        bond_dims=[2] * 10, noises=[0.0] * 10,
                        thrds=[1e-13] * 10, cutoff=0.0, iprint=0,
                    )
                    initial_energy = float(np.real(driver.expectation(ket, mpos["hamiltonian"], ket)))
                    initial_number = float(np.real(driver.expectation(ket, mpos["number"], ket)))
                    print(f"{target} HF starting energy={initial_energy:.12f} N={initial_number:.8f} dot={ket.dot}", flush=True)
                    if abs(initial_energy + 2.368421284282598) > 1e-8:
                        raise ValueError("HF starting determinant did not reproduce HF energy.")
                else:
                    driver.bw.b.Random.rand_seed(seed)
                    ket = driver.get_random_mps(tag=f"{target[0].upper()}{seed}", bond_dim=2, dot=2)
                driver.dmrg(
                    mpos[target], ket, n_sweeps=args.sweeps, tol=1e-10,
                    bond_dims=[2] * args.sweeps,
                    noises=[1e-4] * 4 + [1e-5] * 4 + [0.0] * max(0, args.sweeps - 8),
                    thrds=[1e-12] * args.sweeps, cutoff=0.0, iprint=0,
                )
                energy = float(np.asarray(driver.dmrg(
                    mpos[target], ket, n_sweeps=args.refine_sweeps, tol=1e-12,
                    bond_dims=[2] * args.refine_sweeps, noises=[0.0] * args.refine_sweeps,
                    thrds=[1e-13] * args.refine_sweeps, cutoff=0.0,
                    twosite_to_onesite=1, iprint=0,
                )).reshape(-1)[0])
                measured = expectation(ket, target)
                if abs(measured - energy) > 1e-7:
                    raise ValueError("Measured target disagrees with Block2 DMRG output.")
                number = expectation(ket, "number")
                entry = {
                    "target": target,
                    "seed": seed,
                    "energy": expectation(ket, "hamiltonian"),
                    "objective": expectation(ket, "objective"),
                    "penalty": expectation(ket, "penalty"),
                    "particle_number": number,
                    "particle_number_variance": expectation(ket, "number_squared") - number ** 2,
                    "alpha": expectation(ket, "alpha"),
                    "beta": expectation(ket, "beta"),
                    "spin_squared": expectation(ket, "spin_squared"),
                }
                if abs(entry["objective"] - entry["energy"] - args.penalty * entry["penalty"]) > 1e-7:
                    raise ValueError("Objective does not match energy plus penalty.")
                results.append(entry)
                print(f"{target} seed={seed} E={entry['energy']:.12f} F={entry['objective']:.12f} S2={entry['spin_squared']:.8f}", flush=True)

    args.output.write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "Block2 qubit MPS, two-site sweeps and one-site refinement",
        "bond_dimension": 2,
        "site_order": source["site_order"],
        "fcidump_sha256": source["fcidump_sha256"],
        "penalty_strength": args.penalty,
        "sector_constraint": "none; objective uses penalties but does not enforce exact symmetries",
        "restarts": args.restarts,
        "sweeps": args.sweeps,
        "refine_sweeps": args.refine_sweeps,
        "results": results,
    }, indent=2), encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
