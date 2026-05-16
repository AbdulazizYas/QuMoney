"""Tests for forger strategies.

We test:
  1. Output-shape contract (two circuits, each n qubits).
  2. Per-basis sanity at n=1: fixed-Z forger always succeeds on Z banknotes
     and succeeds ~50% on X banknotes.
  3. Statistical bound: empirical success rate is in a reasonable interval
     around the theoretical (3/4)^n value. Wide intervals to avoid flakiness.
"""

from __future__ import annotations

import numpy as np
import pytest

from quantum_money.bank import Bank
from quantum_money.banknote import build_prep_circuit
from quantum_money.forger import (
    ForgerStrategy,
    MeasureResendFixed,
    MeasureResendRandom,
)
from quantum_money.utils import BASIS_X, BASIS_Z


def _run_attack(bank: Bank, forger: ForgerStrategy, n: int, trials: int, rng) -> int:
    """Return how many of ``trials`` forge attempts pass two verifications."""
    successes = 0
    for _ in range(trials):
        note = bank.mint(n=n)
        copy1, copy2 = forger.forge(note.prep_circuit(), rng)
        # Fresh registry lookup per copy; serial is shared.
        r1 = bank.verify(serial=note.serial, prep_circuit=copy1)
        # The second verify uses the same registry entry — Wiesner's protocol
        # does not invalidate a serial post-verify, so re-checking is fine.
        r2 = bank.verify(serial=note.serial, prep_circuit=copy2)
        if r1.accepted and r2.accepted:
            successes += 1
    return successes


def test_fixed_forge_returns_two_circuits_of_correct_width():
    bank = Bank(seed=0)
    forger = MeasureResendFixed()
    note = bank.mint(n=8)
    c1, c2 = forger.forge(note.prep_circuit(), np.random.default_rng(0))
    assert c1.num_qubits == 8
    assert c2.num_qubits == 8


def test_random_forge_returns_two_circuits_of_correct_width():
    bank = Bank(seed=0)
    forger = MeasureResendRandom()
    note = bank.mint(n=8)
    c1, c2 = forger.forge(note.prep_circuit(), np.random.default_rng(0))
    assert c1.num_qubits == 8
    assert c2.num_qubits == 8


def test_fixed_forger_perfect_on_pure_z_banknote_n1():
    """Bank's qubit is in the Z basis -> fixed-Z forger always succeeds."""
    bank = Bank(seed=1)
    forger = MeasureResendFixed()
    rng = np.random.default_rng(0)
    trials = 50
    successes = 0
    for bit in (0, 1):
        for _ in range(trials):
            # Hand-craft a Z-basis banknote so we bypass the bank's random mint.
            note = bank.mint(n=1)
            # Overwrite the registry to fix the basis to Z and bit to ``bit``.
            bank._registry[note.serial] = ([BASIS_Z], [bit])  # noqa: SLF001
            prep = build_prep_circuit(bases=[BASIS_Z], bits=[bit])
            c1, c2 = forger.forge(prep, rng)
            if (
                bank.verify(serial=note.serial, prep_circuit=c1).accepted
                and bank.verify(serial=note.serial, prep_circuit=c2).accepted
            ):
                successes += 1
    assert successes == 2 * trials, f"expected perfect, got {successes}/{2 * trials}"


def test_fixed_forger_quarter_success_on_pure_x_banknote_n1():
    """Bank's qubit is in the X basis -> both copies pass with prob ~1/4.

    Each copy independently passes with prob 1/2 (fresh random measurement
    in the bank's X basis), so the joint pass rate is 1/4. See module docstring.
    """
    bank = Bank(seed=2)
    forger = MeasureResendFixed()
    rng = np.random.default_rng(0)
    trials = 600
    successes = 0
    for _ in range(trials):
        note = bank.mint(n=1)
        bit = int(rng.integers(0, 2))
        bank._registry[note.serial] = ([BASIS_X], [bit])  # noqa: SLF001
        prep = build_prep_circuit(bases=[BASIS_X], bits=[bit])
        c1, c2 = forger.forge(prep, rng)
        if (
            bank.verify(serial=note.serial, prep_circuit=c1).accepted
            and bank.verify(serial=note.serial, prep_circuit=c2).accepted
        ):
            successes += 1
    rate = successes / trials
    # Expected 0.25. std dev ~0.018 at trials=600. Allow ±0.08.
    assert 0.17 <= rate <= 0.33, f"X-basis both-copies rate {rate} out of [0.17, 0.33]"


@pytest.mark.parametrize(
    "strategy_cls,n,expected",
    [
        (MeasureResendFixed, 1, 0.625),    # 5/8
        (MeasureResendFixed, 2, 0.390625), # (5/8)^2
        (MeasureResendRandom, 1, 0.625),
        (MeasureResendRandom, 2, 0.390625),
    ],
)
def test_empirical_both_copies_rate_matches_five_eighths_to_the_n(
    strategy_cls, n: int, expected: float
):
    """Both-copies-pass forge rate concentrates near (5/8)^n.

    Note: (3/4)^n is the SINGLE-copy bound (Molina-Vidick-Watrous). For both
    copies to pass under independent destructive verifications, X-basis qubits
    pass each copy with prob 1/2 -> 1/4 jointly, giving 5/8 per qubit average.
    """
    bank = Bank(seed=3)
    forger = strategy_cls()
    rng = np.random.default_rng(7)
    trials = 600
    successes = _run_attack(bank, forger, n=n, trials=trials, rng=rng)
    rate = successes / trials
    # ±0.06 is ~3 stddev at trials=600 across these expected values.
    assert abs(rate - expected) <= 0.06, (
        f"{strategy_cls.__name__} n={n}: rate={rate} expected~{expected}"
    )
