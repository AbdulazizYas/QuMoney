"""Bank: mints Wiesner banknotes and verifies them via inverse-prep + measure.

Verification protocol (per held qubit i with bank's secret (b_i, x_i)):
  1. If b_i == X, apply H.
  2. Measure in computational basis.
  3. If x_i == 1, flip the recorded measurement bit (equivalent to applying X
     before measuring). We instead compare to ``bits`` directly, which is
     equivalent and avoids an extra gate.

Acceptance rule:
  - Noiseless (default ``threshold=None``): accept iff measured == bits for all i.
  - Noisy: accept iff number of matches >= threshold (set by the experiment).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

from quantum_money.banknote import QuantumBanknote
from quantum_money.utils import (
    BASIS_X,
    hamming_matches,
    make_rng,
    new_serial,
    random_bases,
    random_bits,
)


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of a single verification attempt."""

    accepted: bool
    matches: int
    n: int
    measured_bits: list[int]


class Bank:
    """Trusted issuer + verifier of Wiesner banknotes.

    The Bank holds the secret registry mapping ``serial -> (bases, bits)``.
    External callers receive only ``QuantumBanknote`` objects; the registry
    is the authoritative source of truth used at verification time.
    """

    def __init__(
        self,
        seed: int | None = None,
        noise_model: NoiseModel | None = None,
    ) -> None:
        self._registry: dict[str, tuple[list[int], list[int]]] = {}
        self._rng = make_rng(seed)
        self._noise_model = noise_model
        self._simulator = AerSimulator(noise_model=noise_model)

    @property
    def num_minted(self) -> int:
        return len(self._registry)

    def mint(self, n: int) -> QuantumBanknote:
        """Issue a fresh n-qubit banknote and record its secrets."""
        if n <= 0:
            raise ValueError(f"n must be positive, got {n}")
        bases = random_bases(n, self._rng)
        bits = random_bits(n, self._rng)
        serial = new_serial()
        while serial in self._registry:  # vanishingly rare, but be safe
            serial = new_serial()
        self._registry[serial] = (bases, bits)
        return QuantumBanknote(serial=serial, bases=bases, bits=bits)

    def verify(
        self,
        serial: str,
        prep_circuit: QuantumCircuit,
        *,
        threshold: int | None = None,
        shots: int = 1,
    ) -> VerificationResult:
        """Verify that the qubits described by ``prep_circuit`` match ``serial``.

        ``prep_circuit`` is the circuit the holder/forger uses to reconstruct
        the qubits they're presenting. In a real setting the bank would just
        receive the physical qubits; in simulation we receive a circuit that
        produces them.

        ``threshold`` is the minimum number of matching positions required to
        accept. ``None`` (default) means strict equality (all positions).
        """
        if serial not in self._registry:
            raise KeyError(f"unknown serial: {serial}")
        if shots != 1:
            # Wiesner verification is single-shot: each banknote is verified
            # once, destroying it. Multi-shot would re-prepare the state per
            # shot which is a different (easier) measurement model.
            raise ValueError("Wiesner verification uses shots=1; got shots={shots}")

        bases, bits = self._registry[serial]
        n = len(bases)
        if prep_circuit.num_qubits != n:
            raise ValueError(
                f"qubit count mismatch: serial expects {n}, got {prep_circuit.num_qubits}"
            )

        circuit = _build_verification_circuit(prep_circuit, bases)
        # Wiesner circuits are single-qubit gates on independent qubits — no
        # 2-qubit ops, so no coupling-map constraints. Skip transpile entirely:
        # it's pure overhead and its default coupling map caps width at 29.
        result = self._simulator.run(circuit, shots=1).result()
        counts = result.get_counts()
        # Single shot, single outcome.
        bitstring = next(iter(counts.keys()))
        measured = _bitstring_to_list(bitstring, n)

        matches = hamming_matches(measured, bits)
        threshold = n if threshold is None else threshold
        accepted = matches >= threshold
        return VerificationResult(
            accepted=accepted,
            matches=matches,
            n=n,
            measured_bits=measured,
        )

    def secret_for(self, serial: str) -> tuple[list[int], list[int]]:
        """Return ``(bases, bits)`` for a minted serial. Intended for tests."""
        return self._registry[serial]


def _build_verification_circuit(prep: QuantumCircuit, bases: list[int]) -> QuantumCircuit:
    """Compose the prep with the inverse-basis change and per-qubit measurement.

    Inverse of preparation (per qubit):
      - If basis == X: apply H to rotate back to Z.
      - If basis == Z: nothing.
    Then measure all qubits.
    """
    n = prep.num_qubits
    qc = QuantumCircuit(n, n)
    qc.compose(prep, inplace=True)
    for i, b in enumerate(bases):
        if b == BASIS_X:
            qc.h(i)
    qc.measure(range(n), range(n))
    return qc


def _bitstring_to_list(bitstring: str, n: int) -> list[int]:
    """Convert Qiskit's right-to-left bitstring to a length-n list [q0, q1, ...]."""
    # Qiskit reports counts in little-endian order: rightmost char is qubit 0.
    cleaned = bitstring.replace(" ", "")
    if len(cleaned) != n:
        raise ValueError(f"expected {n} bits, got {len(cleaned)}: {bitstring!r}")
    return [int(c) for c in reversed(cleaned)]


# Re-export for callers that want to reach in (mostly for tests / experiments).
__all__ = [
    "Bank",
    "VerificationResult",
    "_bitstring_to_list",
    "_build_verification_circuit",
    "np",
]
