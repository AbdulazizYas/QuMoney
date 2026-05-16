"""Depolarizing noise model factory + transmission-channel helper.

Used by exp3 to study how Wiesner verification degrades under realistic
single-qubit noise and how the verification threshold must be relaxed
to compensate.
"""

from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit_aer.noise import NoiseModel, depolarizing_error


def depolarizing_noise(p: float) -> NoiseModel:
    """Return a 1-qubit depolarizing noise model with per-gate error rate ``p``.

    Applied to the single-qubit gate set used by prep and verification
    circuits (id, x, h, and Qiskit's generic ``u``/``u1``/``u2``/``u3``
    rotations). exp3 sweeps ``p`` and tunes the acceptance threshold tau.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0,1], got {p}")
    model = NoiseModel()
    if p == 0.0:
        return model
    err = depolarizing_error(p, 1)
    model.add_all_qubit_quantum_error(err, ["id", "x", "h", "u", "u1", "u2", "u3"])
    return model


def add_transmission_channel(circuit: QuantumCircuit, depth: int = 1) -> QuantumCircuit:
    """Append ``depth`` identity gates to every qubit in ``circuit``.

    The id gates are no-ops under a noiseless simulator but pick up
    depolarizing error under the model returned by ``depolarizing_noise``.
    This lets us add explicit "transmission" noise between mint and verify.

    A returned-copy is used so we don't mutate the caller's circuit.
    """
    if depth < 0:
        raise ValueError(f"depth must be non-negative, got {depth}")
    out = circuit.copy()
    for _ in range(depth):
        for q in range(out.num_qubits):
            out.id(q)
    return out
