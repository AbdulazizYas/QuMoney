"""QuantumBanknote: serial + a preparation circuit for n qubits.

A banknote's physical state is |psi> = (X) over i of |psi_{b_i, x_i}>, where
(b_i, x_i) are the bank's secret basis and bit choices. We represent this by
storing the circuit that *prepares* that state from |0...0>. The qubits handed
to the holder are conceptually the output of that circuit; in simulation we
just re-run the prep whenever we need them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from qiskit import QuantumCircuit

from quantum_money.utils import BASIS_X, BASIS_Z


def build_prep_circuit(bases: list[int], bits: list[int]) -> QuantumCircuit:
    """Return an n-qubit circuit that prepares the Wiesner state for (bases, bits).

    Encoding (no measurement appended):
      (Z, 0) -> |0>     : identity
      (Z, 1) -> |1>     : X
      (X, 0) -> |+>     : H
      (X, 1) -> |->     : X then H
    """
    if len(bases) != len(bits):
        raise ValueError(f"bases/bits length mismatch: {len(bases)} vs {len(bits)}")
    n = len(bases)
    qc = QuantumCircuit(n, name="prep")
    for i, (b, x) in enumerate(zip(bases, bits, strict=True)):
        if b not in (BASIS_Z, BASIS_X):
            raise ValueError(f"invalid basis at index {i}: {b}")
        if x not in (0, 1):
            raise ValueError(f"invalid bit at index {i}: {x}")
        if x == 1:
            qc.x(i)
        if b == BASIS_X:
            qc.h(i)
    return qc


@dataclass(frozen=True)
class QuantumBanknote:
    """An individual banknote. ``bases`` and ``bits`` are the bank's secret.

    The holder, in reality, only sees ``serial`` and the physical qubits.
    For simulation we keep the prep data attached so verification can rebuild
    the circuit; the Bank never reads bases/bits off the banknote object,
    only from its own registry (see ``bank.py``).
    """

    serial: str
    bases: list[int]
    bits: list[int]
    n: int = field(init=False)

    def __post_init__(self) -> None:
        if len(self.bases) != len(self.bits):
            raise ValueError("bases and bits must have equal length")
        object.__setattr__(self, "n", len(self.bases))

    def prep_circuit(self) -> QuantumCircuit:
        """Build a fresh preparation circuit (no measurement)."""
        return build_prep_circuit(self.bases, self.bits)
