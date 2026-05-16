"""Forger strategies against Wiesner's quantum money.

A forger receives only the physical qubits (modeled here as a prep
``QuantumCircuit``) and the serial. They do NOT know the bank's secret
``bases``/``bits``. The sim convention is strict: forger code may run the
prep circuit on a simulator and inspect measurement outcomes, but must
NEVER read bases/bits off the circuit or the banknote object.

A successful forge means producing two banknote-prep circuits that BOTH pass
``Bank.verify()``. We model the two copies as the same prep-circuit data
duplicated — that's what a forger who learned a classical guess and built
two identical state preparations would have. The bank then verifies each
copy with an independent (destructive) measurement.

This independence matters for the bound. The Molina-Vidick-Watrous (3/4)^n
bound is for a SINGLE-copy forge attempt. For both copies to pass under
independent verification, the per-qubit success is 5/8, not 3/4:

  - Z-basis qubit: forger learned the bit perfectly -> both copies pass
    deterministically (prob 1).
  - X-basis qubit: forger resends |0> or |1>. Bank's verification measures
    in the X basis, giving each copy a 50/50 outcome INDEPENDENTLY. Both
    copies pass with prob 1/2 * 1/2 = 1/4.

Average over the bank's random basis choice: (1 + 1/4) / 2 = 5/8 per qubit
-> (5/8)^n total. We report the (3/4)^n curve alongside as a reference.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

from quantum_money.banknote import build_prep_circuit
from quantum_money.utils import BASIS_X, BASIS_Z


@runtime_checkable
class ForgerStrategy(Protocol):
    """A forger that turns one banknote's qubits into two claimed copies."""

    name: str

    def forge(
        self,
        prep_circuit: QuantumCircuit,
        rng: np.random.Generator,
    ) -> tuple[QuantumCircuit, QuantumCircuit]:
        """Return two prep circuits claimed to verify against the same serial."""
        ...


def _measure_in_bases(
    prep_circuit: QuantumCircuit,
    bases: list[int],
    simulator: AerSimulator,
) -> list[int]:
    """Run ``prep`` then measure each qubit in the basis listed by ``bases``.

    Returns the n measurement outcomes (qubit-0 first). The forger gets these
    bits and forgets the original qubits (Wiesner verification is destructive
    anyway). ``bases`` is the forger's CHOICE, not the bank's secret.
    """
    n = prep_circuit.num_qubits
    qc = QuantumCircuit(n, n)
    qc.compose(prep_circuit, inplace=True)
    for i, b in enumerate(bases):
        if b == BASIS_X:
            qc.h(i)  # rotate X-eigenstates back to Z so we can measure
    qc.measure(range(n), range(n))
    result = simulator.run(qc, shots=1).result()
    counts = result.get_counts()
    bitstring = next(iter(counts.keys())).replace(" ", "")
    # Qiskit reports little-endian: rightmost char is qubit 0.
    return [int(c) for c in reversed(bitstring)]


class MeasureResendFixed:
    """Strategy 1: measure every qubit in the computational (Z) basis, resend.

    Per-qubit single-copy success vs the bank:
      - Z-basis bank qubit -> forger learns the bit, single-copy pass prob 1.
      - X-basis bank qubit -> Z measurement collapses |+>/|-> uniformly;
        forger resends |0> or |1>; bank verifies in X with prob 1/2.
      -> Single-copy bound (Molina-Vidick-Watrous): (3/4)^n.

    For both copies to pass independent verifications:
      - Z-basis qubit: both pass (prob 1).
      - X-basis qubit: each copy passes independently with prob 1/2, so
        both pass with prob 1/4.
      -> Both-copies bound: (5/8)^n.
    """

    name = "measure_resend_fixed_z"

    def __init__(self, simulator: AerSimulator | None = None) -> None:
        self._simulator = simulator or AerSimulator()

    def forge(
        self,
        prep_circuit: QuantumCircuit,
        rng: np.random.Generator,  # noqa: ARG002 — deterministic given the prep
    ) -> tuple[QuantumCircuit, QuantumCircuit]:
        n = prep_circuit.num_qubits
        guessed_bases = [BASIS_Z] * n
        outcomes = _measure_in_bases(prep_circuit, guessed_bases, self._simulator)
        # Resend qubits the forger believes are |m_i> in the Z basis.
        copy = build_prep_circuit(bases=guessed_bases, bits=outcomes)
        return copy, copy.copy()


class MeasureResendRandom:
    """Strategy 2: for each qubit, flip a coin between Z and X, then resend.

    Per-qubit single-copy success:
      - Correct basis guess (prob 1/2): pass with prob 1.
      - Wrong basis guess  (prob 1/2): pass with prob 1/2.
      -> Single-copy: 3/4. Same (3/4)^n single-copy bound as the fixed strategy.

    Both-copies success (independent verifications):
      - Correct basis: both pass with prob 1.
      - Wrong basis  : both pass with prob 1/2 * 1/2 = 1/4.
      -> Average: 1/2 * 1 + 1/2 * 1/4 = 5/8 per qubit -> (5/8)^n total.
    """

    name = "measure_resend_random"

    def __init__(self, simulator: AerSimulator | None = None) -> None:
        self._simulator = simulator or AerSimulator()

    def forge(
        self,
        prep_circuit: QuantumCircuit,
        rng: np.random.Generator,
    ) -> tuple[QuantumCircuit, QuantumCircuit]:
        n = prep_circuit.num_qubits
        guessed_bases = rng.integers(0, 2, size=n, dtype=np.int64).tolist()
        outcomes = _measure_in_bases(prep_circuit, guessed_bases, self._simulator)
        copy = build_prep_circuit(bases=guessed_bases, bits=outcomes)
        return copy, copy.copy()


__all__ = [
    "ForgerStrategy",
    "MeasureResendFixed",
    "MeasureResendRandom",
]
