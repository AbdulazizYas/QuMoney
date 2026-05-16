"""Tests for the noise module.

Behavioural tests, not Aer internals — we check that:
  - The factory accepts boundary values and rejects out-of-range p.
  - The transmission-channel helper actually adds the right number of id gates.
  - With p=0 (noiseless) honest verification still hits 100% even when we
    plug a non-trivial noise-model object into Bank.
  - With p large, honest verification rate noticeably drops (regression
    guard that the noise model is wired through).
"""

from __future__ import annotations

import pytest

from quantum_money.bank import Bank
from quantum_money.banknote import build_prep_circuit
from quantum_money.noise import add_transmission_channel, depolarizing_noise
from quantum_money.utils import BASIS_Z


def test_depolarizing_noise_rejects_out_of_range_p():
    with pytest.raises(ValueError):
        depolarizing_noise(-0.1)
    with pytest.raises(ValueError):
        depolarizing_noise(1.5)


def test_depolarizing_noise_at_zero_is_empty():
    model = depolarizing_noise(0.0)
    # An empty noise model has no per-gate errors registered.
    assert model.noise_instructions == set() or len(model.noise_instructions) == 0


def test_depolarizing_noise_at_nonzero_registers_gates():
    model = depolarizing_noise(0.01)
    assert "x" in model.noise_instructions
    assert "h" in model.noise_instructions
    assert "id" in model.noise_instructions


def test_add_transmission_channel_adds_id_gates():
    qc = build_prep_circuit(bases=[BASIS_Z, BASIS_Z, BASIS_Z], bits=[0, 0, 0])
    out = add_transmission_channel(qc, depth=2)
    # 3 qubits x 2 layers = 6 id gates added.
    assert out.count_ops().get("id", 0) == 6


def test_add_transmission_channel_does_not_mutate_input():
    qc = build_prep_circuit(bases=[BASIS_Z], bits=[0])
    before = qc.count_ops().get("id", 0)
    _ = add_transmission_channel(qc, depth=3)
    after = qc.count_ops().get("id", 0)
    assert before == after


def test_add_transmission_channel_rejects_negative_depth():
    qc = build_prep_circuit(bases=[BASIS_Z], bits=[0])
    with pytest.raises(ValueError):
        add_transmission_channel(qc, depth=-1)


def test_honest_verification_still_perfect_with_zero_noise_model():
    bank = Bank(seed=11, noise_model=depolarizing_noise(0.0))
    trials = 30
    for _ in range(trials):
        note = bank.mint(n=4)
        assert bank.verify(serial=note.serial, prep_circuit=note.prep_circuit()).accepted


def test_high_noise_visibly_degrades_honest_verification():
    """At p=0.10 we expect a significant drop from the noiseless 100%."""
    bank = Bank(seed=12, noise_model=depolarizing_noise(0.10))
    trials = 50
    accepts = 0
    for _ in range(trials):
        note = bank.mint(n=8)
        if bank.verify(serial=note.serial, prep_circuit=note.prep_circuit()).accepted:
            accepts += 1
    # At p=0.1 per-gate, strict-equality acceptance should be well below 1.
    # We only assert "not 100%" to keep the test stable.
    assert accepts < trials, f"expected <{trials} accepts under heavy noise, got {accepts}"
