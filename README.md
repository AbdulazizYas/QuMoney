# QuMoney: Wiesner's Quantum Money in Qiskit

A simulation and security analysis of Wiesner's quantum money scheme,
built in Qiskit. The project implements the mint and verify protocol,
runs two forger attacks, sweeps the protocol's behaviour under
depolarizing noise, and tunes the verification threshold accordingly.

Wiesner proposed quantum money in the early 1970s (published 1983) as
one of the earliest applications of quantum cryptography. Its security
rests on the no-cloning theorem: an unknown quantum state cannot be
copied by any physical process, so a banknote made from unknown
quantum states is unforgeable, regardless of how much computing power
an adversary has (including a future quantum computer running Shor's
algorithm).

## Headline findings

- **Forging is exponentially hard.** Two implemented intercept-resend
  attacks succeed with empirical probability matching the theoretical
  bound of (5/8)^n per banknote, across five orders of magnitude. At
  n = 16 qubits, forgers succeed less than 0.1% of the time.
- **Noise needs threshold tuning.** Under a depolarizing channel with
  per-gate error rate p, demanding a perfect match over-rejects honest
  holders. Relaxing the verification threshold by one or two positions
  recovers honest acceptance with negligible cost in forger
  suppression. The optimal threshold for each (n, p) is reported.
- **Pure Wiesner is not directly deployable.** Holders need quantum
  memory and every transaction requires the issuing bank. These are
  engineering and design gaps, not cryptographic flaws.

## Requirements

- Python 3.11 or later
- Qiskit 2.x, qiskit-aer, numpy, matplotlib, pytest (see
  [`requirements.txt`](requirements.txt))

## Setup

From the repo root:

```bash
python -m venv .venv
.venv\Scripts\activate                # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .[dev]                  # installs the package + pytest/ruff
```

Or, with a plain `requirements.txt` install:

```bash
pip install -r requirements.txt
```

## Running the tests

```bash
pytest
```

All 32 tests should pass in about 6 seconds. The slowest tests are
parameterized empirical-rate checks for the forgers (they run
hundreds of forge attempts to confirm the (5/8)^n bound).

## Running the experiments

Each experiment script lives in `experiments/` and writes its outputs
(CSV plus PNG) to `experiments/results/`.

### Experiment 1: honest verification

```bash
# Quick dev run (~25 seconds): n in {1,2,4,8}, 50 trials each
python experiments/exp1_honest_verification.py --quick --seed 42

# Full run: n in {1,2,4,8,16,32,64}, 1000 trials each
python experiments/exp1_honest_verification.py --seed 42
```

Expected result: 100% acceptance across all `n` under a noiseless
simulator. Serves as the baseline and a sanity check that the
implementation correctly inverts the basis change at verification.

### Experiment 2: forger success rate

```bash
# Quick dev run (~5 seconds): n in {1,2,4,8}, 200 trials per strategy
python experiments/exp2_forger_success_rate.py --quick --seed 42

# Full run: n in {1,2,4,8,16}, 1000 trials per strategy
python experiments/exp2_forger_success_rate.py --seed 42
```

Two strategies are evaluated:

- `measure_resend_fixed_z`: measure every qubit in Z, resend the result.
- `measure_resend_random`: pick Z or X uniformly per qubit, then resend.

Success criterion: BOTH forged copies must pass independent
`Bank.verify` calls. The theoretical bound is (5/8)^n per banknote
(see "Why 5/8, not 3/4" below).

### Experiment 3: noise tolerance and threshold tuning

```bash
# Quick dev run (~3 seconds): n in {4,8}, p in {0.005, 0.02}, 100 trials per cell
python experiments/exp3_noise_tolerance.py --quick --seed 42

# Full run: n in {4,8,16,32}, p in {0.001..0.05}, 500 trials per cell
python experiments/exp3_noise_tolerance.py --seed 42
```

For each (n, p) cell, the script mints honest banknotes and runs
forge attempts under the same depolarizing noise model, then sweeps
the acceptance threshold τ ∈ {0, ..., n} and picks the τ* that
maximises `advantage(τ) = honest_accept(τ) − forge_accept(τ)`.

Headline finding: under non-trivial noise, the optimal τ* drops
*below* n. Strict equality (τ = n) over-rejects honest holders, while
relaxing τ maintains forger suppression and restores honest
acceptance.

## Repository layout

```text
QuMoney/
├── README.md
├── pyproject.toml
├── requirements.txt
├── src/quantum_money/
│   ├── __init__.py
│   ├── bank.py           # Bank: mint, verify, registry
│   ├── banknote.py       # QuantumBanknote + prep circuit
│   ├── forger.py         # ForgerStrategy + fixed-Z and random-basis attacks
│   ├── noise.py          # depolarizing noise factory + transmission channel
│   └── utils.py          # RNG, basis encoding, serial helpers
├── experiments/
│   ├── exp1_honest_verification.py
│   ├── exp2_forger_success_rate.py
│   ├── exp3_noise_tolerance.py
│   └── results/          # generated CSV + PNG outputs
└── tests/
    ├── test_bank.py
    ├── test_banknote.py
    ├── test_forger.py
    └── test_noise.py
```

## Design notes

- **Banknote representation.** A `QuantumBanknote` carries
  `(serial, bases, bits)` and builds its preparation circuit on
  demand. In a real protocol the holder only sees the serial and the
  physical qubits; for simulation, the prep data travels with the
  object, but `Bank.verify` reads bases and bits exclusively from its
  own registry. The forger experiments treat the prep circuit as the
  only "physical" handle the forger has.
- **Verification.** Compose the prep circuit with the inverse-basis
  change (H on each X-basis qubit), measure all qubits, and Hamming
  compare the outcome to the registry's stored bits. Single-shot
  only, because Wiesner verification is destructive.
- **Threshold τ.** `Bank.verify(..., threshold=τ)` enables the noisy
  regime: accept if at least τ positions match. Default is strict
  equality (τ = n). Experiment 3 sweeps τ for each (n, p).
- **Reproducibility.** Every experiment takes a `--seed` argument
  and writes raw CSVs alongside the plots so figures can be
  regenerated without rerunning the simulator.

### Why (5/8)^n, not (3/4)^n?

The Molina–Vidick–Watrous bound says an optimal single-copy
counterfeiter passes one verification with probability at most
(3/4)^n. A real forge attack needs two copies that both pass, and the
bank's verification is destructive, so each copy is verified
independently.

Per qubit, conditioned on the bank's hidden basis:

- Z-basis qubit: forger learns the bit, both copies pass deterministically.
- X-basis qubit: forger's resent state (|0⟩ or |1⟩) is unbiased in
  the X basis, so each copy passes with probability 1/2
  *independently*, giving both pass with probability 1/4.

Average: (1 + 1/4) / 2 = 5/8 per qubit, so (5/8)^n per banknote.
Experiment 2's plot draws both curves: empirical points sit on
(5/8)^n, and the (3/4)^n line is shown as a literature reference.

## References

- Wiesner, S. (1983). *Conjugate coding.* SIGACT News.
- Wootters, W. K. and Zurek, W. H. (1982). *A single quantum cannot
  be cloned.* Nature.
- Molina, A., Vidick, T., Watrous, J. (2012). *Optimal counterfeiting
  attacks and generalizations for Wiesner's quantum money.* TQC.

## License

MIT (see [`pyproject.toml`](pyproject.toml)).
