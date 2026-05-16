"""Tests for QuantumBanknote and the prep-circuit construction."""

from __future__ import annotations

import pytest

from quantum_money.banknote import QuantumBanknote, build_prep_circuit
from quantum_money.utils import BASIS_X, BASIS_Z


def test_banknote_basic_construction():
    note = QuantumBanknote(serial="abc", bases=[0, 1, 0], bits=[1, 0, 1])
    assert note.n == 3
    assert note.serial == "abc"


def test_banknote_rejects_length_mismatch():
    with pytest.raises(ValueError):
        QuantumBanknote(serial="x", bases=[0, 1], bits=[0])


def test_prep_circuit_gate_count_for_each_state():
    # (Z,0) -> id ; (Z,1) -> X ; (X,0) -> H ; (X,1) -> X then H
    qc = build_prep_circuit(bases=[BASIS_Z, BASIS_Z, BASIS_X, BASIS_X], bits=[0, 1, 0, 1])
    op_counts = qc.count_ops()
    # 1 X for (Z,1), 1 X for (X,1) -> 2 total
    assert op_counts.get("x", 0) == 2
    # 2 H gates for the two X-basis qubits
    assert op_counts.get("h", 0) == 2


def test_prep_rejects_invalid_basis_or_bit():
    with pytest.raises(ValueError):
        build_prep_circuit(bases=[2], bits=[0])
    with pytest.raises(ValueError):
        build_prep_circuit(bases=[0], bits=[3])


def test_prep_circuit_no_measurement():
    qc = build_prep_circuit(bases=[0, 1], bits=[1, 1])
    # Verification appends measurement; the prep itself must not include any.
    assert "measure" not in qc.count_ops()
