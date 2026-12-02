"""Export H6 qubit operators in physical-qubit order for Block2."""
import hashlib
import json
from pathlib import Path

import numpy as np

from qcmps import FCIDumpLoader, Observable


DIRECTORY = Path(__file__).resolve().parent
FCIDUMP = DIRECTORY / "H6_FCIDUMP"
OUTPUT = DIRECTORY / "H6_qubit_dmrg_input.json"


def export_observable(observable):
    operator = observable.operator.simplify(atol=1e-12, rtol=0)
    constant = float(observable.constant)
    terms = []

    for label, coefficient in operator.to_list():
        if abs(coefficient.imag) > 1e-10:
            raise ValueError("Expected real Pauli coefficients.")
        if set(label) == {"I"}:
            constant += float(coefficient.real)
        else:
            terms.append([label[::-1], float(coefficient.real)])

    return {"terms": terms, "constant": constant}


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")

    loader = FCIDumpLoader(FCIDUMP)
    loader.interleave_spin_orbitals()
    qubits = list(range(loader.n_spin_orbitals))
    hamiltonian = Observable(loader.hamiltonian, qubits, loader.nuclear_repulsion)
    number = Observable.particle_number(qubits)
    alpha = Observable.alpha_particle_number(qubits)
    beta = Observable.beta_particle_number(qubits)
    spin_squared = Observable.spin_squared(qubits)
    penalty = (alpha - 3) ** 2 + (beta - 3) ** 2 + spin_squared

    operators = {
        "hamiltonian": hamiltonian,
        "penalty": penalty,
        "objective": hamiltonian + penalty,
        "number": number,
        "number_squared": number ** 2,
        "alpha": alpha,
        "beta": beta,
        "spin_squared": spin_squared,
    }
    payload = {
        "fcidump_sha256": hashlib.sha256(FCIDUMP.read_bytes()).hexdigest(),
        "n_sites": len(qubits),
        "site_order": "QCMPS physical qubits 0..11, interleaved alpha/beta",
        "penalty_strength": 1.0,
        "operators": {name: export_observable(op) for name, op in operators.items()},
    }
    OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Exported H6 operators to {OUTPUT}")


if __name__ == "__main__":
    main()
