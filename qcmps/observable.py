from __future__ import annotations
from .ansatz import Ansatz

from qiskit.quantum_info import SparsePauliOp
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.properties import AngularMomentum
import numpy as np

class Observable:
    def __init__(self, operator: SparsePauliOp, qubits: list[int], constant: float = 0.0, label: str = "Observable"):

        if not isinstance(operator, SparsePauliOp):
            raise TypeError("operator must be an instance of SparsePauliOp.")
        
        if not isinstance(qubits, list) or not all(isinstance(q, int) for q in qubits):
            raise TypeError("qubits must be a list of integers.")
        
        if not isinstance(constant, (int, float)):
            raise TypeError("constant must be a numeric type.")
        
        if not qubits:
            raise ValueError("At least one qubit must be specified.")
        
        if len(set(qubits)) != len(qubits):
            raise ValueError("Duplicate qubit indices are not allowed.")
        
        if operator.num_qubits != len(qubits):
            raise ValueError("The number of operator qubits must match the number of target qubits.")
        
        self.operator = operator
        self.qubits = qubits
        self.constant = constant
        self.label = label
        
    def __add__(self, other: Observable | float | int) -> Observable:
        if isinstance(other, Observable):
            if self.qubits != other.qubits:
                raise ValueError("Cannot add observables with different qubit targets.")
            new_operator = self.operator + other.operator
            new_constant = self.constant + other.constant
            if other == 0:
                new_label = self.label
            else:
                new_label = f"{self.label} + {other.label}"
            return Observable(new_operator, self.qubits, new_constant, new_label)
        elif isinstance(other, (int, float)):
            new_constant = self.constant + other
            new_label = f"{self.label} + {other}"
            return Observable(self.operator, self.qubits, new_constant, new_label)
        else:
            raise TypeError("Unsupported type for addition. Must be Observable or numeric type.")
    
    def __sub__(self, other: Observable | float | int) -> Observable:
        if isinstance(other, Observable):
            if self.qubits != other.qubits:
                raise ValueError("Cannot subtract observables with different qubit targets.")
            new_operator = self.operator - other.operator
            new_constant = self.constant - other.constant
            if other == 0:
                new_label = self.label
            else:
                new_label = f"{self.label} - {other.label}"
            return Observable(new_operator, self.qubits, new_constant, new_label)
        elif isinstance(other, (int, float)):
            new_constant = self.constant - other
            new_label = f"{self.label} - {other}"
            return Observable(self.operator, self.qubits, new_constant, new_label)
        else:
            raise TypeError("Unsupported type for subtraction. Must be Observable or numeric type.")
    
    def __radd__(self, other: float | int) -> Observable:
        return self + other

    def __rsub__(self, other: float | int) -> Observable:
        return -1 * self + other

    def __mul__(self, other: Observable | float | int) -> Observable:
        if isinstance(other, Observable):
            if self.qubits != other.qubits:
                raise ValueError("Cannot multiply observables with different qubit targets.")
            new_operator = (
                self.operator @ other.operator
                + other.constant * self.operator
                + self.constant * other.operator
            ).simplify(atol=0, rtol=0)
            new_constant = self.constant * other.constant
            new_label = f"({self.label})@({other.label})"
            return Observable(new_operator, self.qubits, new_constant, new_label)
        elif isinstance(other, (int, float)):
            new_operator = self.operator * other
            new_constant = self.constant * other
            if other == 1:
                new_label = self.label
            else:
                new_label = f"({self.label})*{other}"
            return Observable(new_operator, self.qubits, new_constant, new_label)
        else:
            raise TypeError("Unsupported type for multiplication. Must be Observable or numeric type.")

    def __rmul__(self, other: float | int) -> Observable:
        return self * other
    
    def __pow__(self, exponent: int, mod=None):
        if not isinstance(exponent, int):
            raise TypeError("Exponent must be an integer.")
        
        if exponent < 0:
            raise ValueError("Exponent must be a non-negative integer.")

        if exponent == 0:
            zero_operator = SparsePauliOp("I" * len(self.qubits), coeffs=[0.0])
            return Observable(zero_operator, self.qubits, 1.0, f"({self.label}) ** 0")
        
        result = self
        original_exponent = exponent
        exponent -= 1
        
        while exponent > 0:
            result = result * self
            exponent -= 1
            
        result.label = f"({self.label})**{original_exponent}"
            
        return result

    def __call__(self, ansatz: Ansatz) -> float:
        return self.exp(ansatz) 
        
    def exp(self, ansatz: Ansatz) -> float:
        
        state = ansatz.statevector()
        expectation_value = state.expectation_value(self.operator, qargs = self.qubits)
        
        return float(np.real_if_close(expectation_value)) + self.constant
    
    def var(self, ansatz: Ansatz) -> float:

        if np.any(np.abs(np.imag(self.operator.coeffs)) > 1e-12):
            if np.any(np.abs(np.imag(self.operator.simplify(atol=1e-12, rtol=0).coeffs)) > 1e-12):
                raise ValueError("Variance requires a Hermitian observable.")

        state = ansatz.statevector()

        n_qubits = state.num_qubits
        physical_axes = [n_qubits - 1 - q for q in reversed(self.qubits)]
        other_axes = [axis for axis in range(n_qubits) if axis not in physical_axes]
        axes = physical_axes + other_axes

        tensor = state.data.reshape([2] * n_qubits).transpose(axes)
        columns = tensor.reshape(2 ** len(self.qubits), -1)
        h_columns = self.operator.to_matrix(sparse=True) @ columns

        energy = np.vdot(columns, h_columns)
        energy = float(np.real_if_close(energy))
        residual = h_columns - energy * columns

        return float(np.vdot(residual, residual).real)
    
    @staticmethod
    def particle_number(qubits: list[int]) -> Observable:
        
        n_qubits = len(qubits)
        operator = SparsePauliOp.from_sparse_list([("Z", [i], -0.5) for i in range(n_qubits)], num_qubits=n_qubits)
        
        return Observable(operator=operator, qubits=qubits, constant = 0.5 * n_qubits, label = "N")

    @staticmethod
    def alpha_particle_number(qubits: list[int]) -> Observable:

        Observable._split_interleaved_spin_qubits(qubits)
        operator = SparsePauliOp.from_sparse_list(
            [("Z", [i], -0.5) for i in range(0, len(qubits), 2)],
            num_qubits=len(qubits),
        )
        return Observable(operator, qubits, constant=len(qubits) / 4, label="N_a")

    @staticmethod
    def beta_particle_number(qubits: list[int]) -> Observable:

        Observable._split_interleaved_spin_qubits(qubits)
        operator = SparsePauliOp.from_sparse_list(
            [("Z", [i], -0.5) for i in range(1, len(qubits), 2)],
            num_qubits=len(qubits),
        )
        return Observable(operator, qubits, constant=len(qubits) / 4, label="N_b")

    @staticmethod
    def spin_imbalance(qubits: list[int]) -> Observable:

        Observable._split_interleaved_spin_qubits(qubits)
        n_qubits = len(qubits)

        operator = SparsePauliOp.from_sparse_list([("Z", [index], -0.5 if index % 2 == 0 else 0.5) for index in range(n_qubits)], num_qubits=n_qubits)

        return Observable(operator=operator, qubits=qubits, label="Spin Imbalance (2Sz)")

    @staticmethod
    def spin_z_squared(qubits: list[int]) -> Observable:

        spin_z = 0.5 * Observable.spin_imbalance(qubits)
        observable = spin_z ** 2
        observable.label = "(S_z)**2"
        
        return observable
    
    @staticmethod
    def spin_squared(qubits: list[int]) -> Observable:

        Observable._split_interleaved_spin_qubits(qubits)
        n_qubits = len(qubits)
        n_orbitals = n_qubits // 2

        fermionic_spin = AngularMomentum(n_orbitals).second_q_ops()["AngularMomentum"]
        mapped_spin = JordanWignerMapper().map(fermionic_spin)

        # Match FCIDumpLoader: map in alpha-then-beta order, then permute qubits.
        permutation = [2 * i for i in range(n_orbitals)] + [2 * i + 1 for i in range(n_orbitals)]
        terms = []

        for label, coefficient in mapped_spin.to_list():
            permuted = ["I"] * n_qubits
            for old_qubit, new_qubit in enumerate(permutation):
                permuted[n_qubits - 1 - new_qubit] = label[n_qubits - 1 - old_qubit]
            terms.append(("".join(permuted), coefficient))

        operator = SparsePauliOp.from_list(terms).simplify()
        return Observable(operator=operator, qubits=qubits, label="S**2")
    
    @staticmethod
    def _split_interleaved_spin_qubits(qubits: list[int]) -> tuple[list[int], list[int]]:
        
        if not isinstance(qubits, list) or not all(isinstance(qubit, int) for qubit in qubits):
            raise TypeError("qubits must be a list of integers.")

        if not qubits:
            raise ValueError("At least one alpha/beta qubit pair must be specified.")

        if len(set(qubits)) != len(qubits):
            raise ValueError("Duplicate qubit indices are not allowed.")

        if len(qubits) % 2 != 0:
            raise ValueError("Interleaved spin-orbital qubits must contain complete alpha/beta pairs.")

        return qubits[::2], qubits[1::2]
    
    @staticmethod
    def zero_state_infidelity(qubits: list[int]) -> ZeroStateInfidelity:
        
        return ZeroStateInfidelity(qubits)
    
class ZeroStateInfidelity:
    def __init__(self, qubits: list[int]):
        
        if not isinstance(qubits, list) or not all(isinstance(q, int) for q in qubits):
            raise TypeError("qubits must be a list of integers.")
        
        if not qubits:
            raise ValueError("At least one qubit must be specified.")
        
        if len(set(qubits)) != len(qubits):
            raise ValueError("Duplicate qubit indices are not allowed.")
        
        self.qubits = qubits
        self.label = "Zero State Infidelity"
        
    def __call__(self, ansatz: Ansatz) -> float:
        return self.exp(ansatz)
        
    def exp(self, ansatz: Ansatz) -> float:
        probabilities = ansatz.statevector().probabilities(qargs=self.qubits)
        
        return 1.0 - float(probabilities[0]) 
    
    def var(self, ansatz: Ansatz) -> float:
        infidelity = self(ansatz)
        return infidelity * (1.0 - infidelity)
