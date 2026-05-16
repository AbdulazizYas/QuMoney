"""Experiment 1: Honest verification.

For n in {1, 2, 4, 8, 16, 32, 64}, mint ``--trials`` banknotes and verify each
one with the honest prep circuit. The noiseless Wiesner protocol must accept
100% of honest banknotes. This experiment confirms protocol correctness and
serves as the baseline for exp2 (forgers) and exp3 (noise).

Outputs (in experiments/results/):
  - exp1_honest_verification.csv   raw counts per n
  - exp1_honest_verification.png   bar chart of acceptance rate vs n

Run:
    python experiments/exp1_honest_verification.py            # full run
    python experiments/exp1_honest_verification.py --quick    # dev run
    python experiments/exp1_honest_verification.py --seed 42
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt

# Allow running as a script without `pip install -e .`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from quantum_money.bank import Bank  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"

DEFAULT_NS = [1, 2, 4, 8, 16, 32, 64]
QUICK_NS = [1, 2, 4, 8]
DEFAULT_TRIALS = 1000
QUICK_TRIALS = 50


def run(ns: list[int], trials: int, seed: int | None) -> list[dict]:
    """Run the experiment and return per-n result rows."""
    bank = Bank(seed=seed)
    rows: list[dict] = []
    for n in ns:
        t0 = time.perf_counter()
        accepts = 0
        for _ in range(trials):
            note = bank.mint(n=n)
            result = bank.verify(serial=note.serial, prep_circuit=note.prep_circuit())
            if result.accepted:
                accepts += 1
        elapsed = time.perf_counter() - t0
        rate = accepts / trials
        rows.append(
            {
                "n": n,
                "trials": trials,
                "accepts": accepts,
                "acceptance_rate": rate,
                "elapsed_s": round(elapsed, 3),
            }
        )
        print(
            f"n={n:>3d}  accepts={accepts}/{trials}  rate={rate:.4f}  "
            f"elapsed={elapsed:.2f}s"
        )
    return rows


def save_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_plot(rows: list[dict], path: Path) -> None:
    ns = [r["n"] for r in rows]
    rates = [r["acceptance_rate"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar([str(n) for n in ns], rates, color="#3a7bd5", edgecolor="black")
    for bar, rate in zip(bars, rates, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{rate:.2%}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Banknote size $n$ (qubits)")
    ax.set_ylabel("Honest acceptance rate")
    ax.set_title("Experiment 1: Honest verification under noiseless simulation")
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=0.7, label="Theoretical = 1.0")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 1 — honest verification.")
    parser.add_argument("--seed", type=int, default=None, help="RNG seed (default: random)")
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help=f"Trials per n. Default {DEFAULT_TRIALS} (full) or {QUICK_TRIALS} (--quick).",
    )
    parser.add_argument(
        "--ns",
        type=int,
        nargs="+",
        default=None,
        help=f"Qubit counts to test. Default {DEFAULT_NS} (full) or {QUICK_NS} (--quick).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Dev preset: fewer trials, smaller n range.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory for CSV and PNG outputs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    trials = args.trials or (QUICK_TRIALS if args.quick else DEFAULT_TRIALS)
    ns = args.ns or (QUICK_NS if args.quick else DEFAULT_NS)

    print(f"Running exp1: ns={ns}, trials={trials}, seed={args.seed}")
    rows = run(ns=ns, trials=trials, seed=args.seed)

    csv_path = args.outdir / "exp1_honest_verification.csv"
    png_path = args.outdir / "exp1_honest_verification.png"
    save_csv(rows, csv_path)
    save_plot(rows, png_path)

    print(f"\nWrote {csv_path}")
    print(f"Wrote {png_path}")

    all_perfect = all(r["acceptance_rate"] == 1.0 for r in rows)
    if not all_perfect:
        print("WARNING: not all n hit 100% acceptance. Investigate.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
