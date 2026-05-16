"""Tests for the Bank: mint, registry, honest verification roundtrip."""

from __future__ import annotations

import pytest

from quantum_money.bank import Bank


def test_mint_records_secrets_and_returns_banknote():
    bank = Bank(seed=42)
    note = bank.mint(n=8)
    assert note.n == 8
    assert note.serial in {s for s in bank._registry}  # noqa: SLF001 — registry access in tests
    bases, bits = bank.secret_for(note.serial)
    assert bases == note.bases
    assert bits == note.bits


def test_mint_serials_are_unique():
    bank = Bank(seed=0)
    serials = {bank.mint(n=4).serial for _ in range(50)}
    assert len(serials) == 50


def test_mint_rejects_nonpositive_n():
    bank = Bank()
    with pytest.raises(ValueError):
        bank.mint(n=0)
    with pytest.raises(ValueError):
        bank.mint(n=-3)


def test_verify_rejects_unknown_serial():
    bank = Bank()
    note = bank.mint(n=4)
    with pytest.raises(KeyError):
        bank.verify(serial="nonexistent", prep_circuit=note.prep_circuit())


def test_verify_rejects_qubit_count_mismatch():
    bank = Bank()
    note = bank.mint(n=4)
    other_note = bank.mint(n=8)
    with pytest.raises(ValueError):
        bank.verify(serial=note.serial, prep_circuit=other_note.prep_circuit())


@pytest.mark.parametrize("n", [1, 2, 4, 8, 16])
def test_honest_verification_always_accepts_in_noiseless_simulator(n: int):
    """Honest holder presents the genuine prep -> verification must accept every trial."""
    bank = Bank(seed=123)
    trials = 20
    for _ in range(trials):
        note = bank.mint(n=n)
        result = bank.verify(serial=note.serial, prep_circuit=note.prep_circuit())
        assert result.accepted, f"honest note rejected: matches={result.matches}/{n}"
        assert result.matches == n
        assert result.measured_bits == note.bits


def test_verify_threshold_below_n_still_accepts_perfect_match():
    bank = Bank(seed=7)
    note = bank.mint(n=8)
    result = bank.verify(
        serial=note.serial, prep_circuit=note.prep_circuit(), threshold=note.n - 2
    )
    assert result.accepted
    assert result.matches == note.n
