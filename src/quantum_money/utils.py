"""Shared helpers: RNG seeding, basis/bit encoding, serial generation."""

from __future__ import annotations

import secrets
from collections.abc import Sequence

import numpy as np

# Basis encoding: 0 = computational (Z), 1 = Hadamard (X)
BASIS_Z = 0
BASIS_X = 1

# Mapping (basis, bit) -> human-readable state label, useful for tests/debug
STATE_LABELS: dict[tuple[int, int], str] = {
    (BASIS_Z, 0): "|0>",
    (BASIS_Z, 1): "|1>",
    (BASIS_X, 0): "|+>",
    (BASIS_X, 1): "|->",
}


def make_rng(seed: int | None) -> np.random.Generator:
    """Return a numpy Generator. ``seed=None`` draws fresh entropy."""
    return np.random.default_rng(seed)


def random_bits(n: int, rng: np.random.Generator) -> list[int]:
    """Sample n uniform bits."""
    return rng.integers(0, 2, size=n, dtype=np.int64).tolist()


def random_bases(n: int, rng: np.random.Generator) -> list[int]:
    """Sample n uniform basis choices (0=Z, 1=X)."""
    return rng.integers(0, 2, size=n, dtype=np.int64).tolist()


def new_serial() -> str:
    """Generate a fresh, cryptographically random serial number."""
    return secrets.token_hex(8)


def hamming_matches(a: Sequence[int], b: Sequence[int]) -> int:
    """Count positions where ``a`` and ``b`` agree. Lengths must match."""
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    return sum(1 for x, y in zip(a, b, strict=True) if x == y)
