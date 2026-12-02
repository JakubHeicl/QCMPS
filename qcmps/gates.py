from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import RYGate
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Operator
from scipy.optimize import least_squares

class Gate(QuantumCircuit, ABC):
    
    def __init__(self, parameters: ParameterVector, n_qubits: int):
        n_params = self.n_parameters()

        if len(parameters) != n_params:
            raise ValueError(f"Expected {n_params} parameters, got {len(parameters)}.")
        
        super().__init__(n_qubits)
        
    def to_matrix(self, parameter_values: np.ndarray) -> np.ndarray:
        
        if len(parameter_values) != self.n_parameters():
            raise ValueError(f"Expected {self.n_parameters()} parameters, got {len(parameter_values)}.")
        
        bound_gate = self.assign_parameters(dict(zip(self.parameters, parameter_values)))
        
        return Operator(bound_gate).data
        
    @staticmethod
    @abstractmethod
    def n_parameters() -> int:
        pass

class UGate(Gate):
    def __init__(self, parameters: ParameterVector):
        super().__init__(parameters, 1)
        
        theta, phi, lam = parameters
        
        self.u(theta, phi, lam, 0)
        
    @staticmethod
    def n_parameters() -> int:
        return 3

class CUGate(Gate):
    def __init__(self, parameters: ParameterVector):
        super().__init__(parameters, 2)

        theta, phi, lam = parameters
        
        self.cu(theta, phi, lam, 0.0, 0, 1)
        
    @staticmethod
    def n_parameters() -> int:
        return 3
    
class XYZGate(Gate):
    def __init__(self, parameters: ParameterVector):
        super().__init__(parameters, 1)
        
        alpha, beta, gamma = parameters
        
        self.rx(alpha, 0)
        self.ry(beta, 0)
        self.rz(gamma, 0)
        
    @staticmethod
    def n_parameters() -> int:
        return 3
    
class XYZEntanglingGate(Gate):
    def __init__(self, parameters: ParameterVector):
        super().__init__(parameters, 2)
        
        alpha, beta, gamma = parameters
        
        self.rxx(alpha, 0, 1)
        self.ryy(beta, 0, 1)
        self.rzz(gamma, 0, 1)
        
    @staticmethod
    def n_parameters() -> int:
        return 3

class OneParameterGate(Gate):
    def __init__(self, parameters: ParameterVector):
        super().__init__(parameters, 1)
        
        self.ry(parameters[0], 0)
        
    @staticmethod
    def n_parameters() -> int:
        return 1
    
class OneParameterEntanglingGate(Gate):
    def __init__(self, parameters: ParameterVector):
        super().__init__(parameters, 2)
        
        self.rxx(parameters[0], 0, 1)
        
    @staticmethod
    def n_parameters() -> int:
        return 1

class DoubleExcitationGate(Gate):
    def __init__(self, parameters: ParameterVector):
        super().__init__(parameters, 4)

        theta = parameters[0]
        
        self.cx(0, 1)
        self.cx(0, 2)
        self.cx(0, 3)
        
        gate = RYGate(-2*theta).control(3, ctrl_state='110')
        self.append(gate, [1, 2, 3, 0])
        
        self.cx(0, 3)
        self.cx(0, 2)
        self.cx(0, 1)
        
    @staticmethod
    def n_parameters() -> int:
        return 1
    
class SO4Gate(Gate):
    def __init__(self, parameters: ParameterVector):
        super().__init__(parameters, 2)

        p01, p02, p03, p12, p13, p23 = parameters

        # Rotace |00> <-> |01>
        self.cry(2 * p01, control_qubit=1, target_qubit=0, ctrl_state=0)

        # Rotace |00> <-> |10>
        self.cry(2 * p02, control_qubit=0, target_qubit=1, ctrl_state=0)

        # Po změně báze:
        # |00> <-> |11>
        # |01> <-> |10>
        self.cx(0, 1)
        self.cry(2 * p03, control_qubit=1, target_qubit=0, ctrl_state=0)
        self.cry(2 * p12, control_qubit=1, target_qubit=0, ctrl_state=1)
        self.cx(0, 1)

        # Rotace |01> <-> |11>
        self.cry(2 * p13, control_qubit=0, target_qubit=1, ctrl_state=1)

        # Rotace |10> <-> |11>
        self.cry(2 * p23, control_qubit=1, target_qubit=0, ctrl_state=1)

    @staticmethod
    def n_parameters() -> int:
        return 6
    """
    @staticmethod
    def to_parameters(matrix: np.ndarray) -> np.ndarray:
        """#Numerically decompose a real SO(4) matrix into this gate's rotations.

        #Angles are not unique; the reconstructed matrix is the invariant result.
    """
        matrix = np.asarray(matrix)
        if matrix.shape != (4, 4):
            raise ValueError("Input matrix must be 4x4.")
        if not np.all(np.isfinite(matrix)) or not np.allclose(matrix.imag, 0, atol=1e-10, rtol=0):
            raise ValueError("Input matrix must be real and finite.")
        target = np.asarray(matrix.real, dtype=float)
        if not np.allclose(target.T @ target, np.eye(4), atol=1e-10, rtol=0):
            raise ValueError("Input matrix must be orthogonal.")
        if not np.isclose(np.linalg.det(target), 1.0, atol=1e-10, rtol=0):
            raise ValueError("Input matrix must have determinant +1.")

        # Obtain each generator from the actual circuit, preserving its qubit
        # convention and signs. Qiskit applies the first rotation on the right.
        generators = []
        for i in range(6):
            angles = np.zeros(6)
            angles[i] = np.pi / 2
            rotation = Operator(SO4Gate(angles)).data.real
            generators.append((rotation - rotation.T) / 2)
        squares = [generator @ generator for generator in generators]
        identity = np.eye(4)

        def residual(angles: np.ndarray) -> np.ndarray:
            result = identity
            for angle, generator, square in zip(angles, generators, squares, strict=True):
                rotation = identity + np.sin(angle) * generator + (1 - np.cos(angle)) * square
                result = rotation @ result
            return (result - target).ravel()

        rng = np.random.default_rng(0)
        starts = [np.zeros(6), *rng.uniform(-np.pi, np.pi, size=(12, 6))]
        for start in starts:
            result = least_squares(residual, start, ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=300)
            if np.linalg.norm(residual(result.x)) < 1e-9:
                return (result.x + np.pi) % (2 * np.pi) - np.pi
        raise ValueError("Could not decompose the SO(4) matrix to the requested accuracy.")
    """
    @staticmethod
    def to_parameters(matrix: np.ndarray) -> np.ndarray:

        matrix = np.asarray(matrix)

        if matrix.shape != (4, 4):
            raise ValueError("Input matrix must be 4x4.")

        if not np.all(np.isfinite(matrix)):
            raise ValueError("Input matrix must be finite.")

        if not np.allclose(matrix.imag, 0.0, atol=1e-10, rtol=0):
            raise ValueError("Input matrix must be real.")

        matrix = np.asarray(matrix.real, dtype=float).copy()

        if not np.allclose(matrix.T @ matrix, np.eye(4), atol=1e-10, rtol=0):
            raise ValueError("Input matrix must be orthogonal.")

        if not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-10, rtol=0):
            raise ValueError("Input matrix must have determinant +1.")

        parameters = np.zeros(6)

        def remove_rotation(
            parameter_index: int,
            row_i: int,
            row_j: int,
            column: int,
            orientation: int = 1,
        ) -> None:

            x = matrix[row_i, column]
            y = matrix[row_j, column]

            if np.hypot(x, y) < 1e-12:
                angle = 0.0
            else:
                angle = orientation * np.arctan2(-x, y)

            parameters[parameter_index] = angle

            cosine = np.cos(orientation * angle)
            sine = np.sin(orientation * angle)

            old_i = matrix[row_i, :].copy()
            old_j = matrix[row_j, :].copy()

            matrix[row_i, :] = cosine * old_i + sine * old_j
            matrix[row_j, :] = -sine * old_i + cosine * old_j

        # Odstraňujeme rotace od poslední aplikované.
        remove_rotation(5, 2, 3, 3)                  # p23
        remove_rotation(4, 1, 3, 3)                  # p13
        remove_rotation(3, 1, 2, 2, orientation=-1)  # p12
        remove_rotation(2, 0, 3, 3)                  # p03
        remove_rotation(1, 0, 2, 2)                  # p02

        # Zůstává G01.
        parameters[0] = np.arctan2(matrix[1, 0], matrix[0, 0])

        return parameters
    
