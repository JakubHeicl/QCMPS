"""Export the H4 qubit Hamiltonian used by QCMPS for the WSL Block2 run."""
import hashlib
import json
from pathlib import Path

import numpy as np

from qcmps import FCIDumpLoader


DIRECTORY = Path(__file__).resolve().parent
FCIDUMP = DIRECTORY / "H4_FCIDUMP"
OUTPUT = DIRECTORY / "H4_qubit_hamiltonian.json"


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    loader = FCIDumpLoader(FCIDUMP)
    loader.interleave_spin_orbitals()
    terms = []
    for label, coefficient in loader.hamiltonian.to_list():
        if abs(coefficient.imag) > 1e-12:
            raise ValueError("The Hamiltonian has a complex Pauli coefficient.")
        # Qiskit labels run from highest to lowest qubit; Block2 strings run site 0 first.
        terms.append([label[::-1], float(coefficient.real)])
    exact_energy = float(np.linalg.eigvalsh(loader.hamiltonian.to_matrix())[0]) + loader.nuclear_repulsion
    OUTPUT.write_text(json.dumps({
        "fcidump_sha256": hashlib.sha256(FCIDUMP.read_bytes()).hexdigest(),
        "n_sites": loader.n_spin_orbitals,
        "site_order": "QCMPS physical qubits 0..7; Pauli strings left-to-right are sites 0..7",
        "nuclear_repulsion": loader.nuclear_repulsion,
        "exact_global_energy": exact_energy,
        "pauli_terms": terms,
    }, indent=2), encoding="utf-8")
    print(f"Exported {len(terms)} Pauli terms to {OUTPUT}")
    print(f"Exact total energy: {exact_energy:.12f}")


if __name__ == "__main__":
    main()
