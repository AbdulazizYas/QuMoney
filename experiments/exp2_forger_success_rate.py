"""Experiment 2: Forger success rate vs banknote size n.

For each forger strategy and each n in the sweep, run ``--trials`` forge
attempts. A trial succeeds when BOTH forged copies pass independent
``Bank.verify()`` calls.

Theoretical references plotted alongside the empirical points:
  - (3/4)^n  — single-copy Molina-Vidick-Watrous bound (the textbook curve)
  - (5/8)^n  — both-copies-pass bound (what we actually measure here)

Outputs (in experiments/results/):
  - exp2_forger_success_rate.csv   raw counts per (strategy, n)
  - exp2_forger_success_rate.png   log-y plot, empirical + theoretical curves

Run:
    python experiments/exp2_forger_success_rate.py            # full run
    python experiments/exp2_forger_success_rate.py --quick    # dev run
    python experiments/exp2_forger_success_rate.py --seed 42
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from quantum_money.bank import Bank  # noqa: E402
from quantum_money.forger import (  # noqa: E402
    ForgerStrategy,
    MeasureResendFixed,
    MeasureResendRandom,
)

RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"

DEFAULT_NS = [1, 2, 4, 8, 16]
QUICK_NS = [1, 2, 4, 8]
DEFAULT_TRIALS = 1000
QUICK_TRIALS = 200


def build_strategies() -> list[ForgerStrategy]:
    return [MeasureResendFixed(), MeasureResendRandom()]


def run(
    strategies: list[ForgerStrategy],
    ns: list[int],
    trials: int,
    seed: int | None,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for strat in strategies:
        for n in ns:
            bank = Bank(seed=seed)  # fresh registry per (strategy, n) cell
            t0 = time.perf_counter()
            successes = 0
            for _ in range(trials):
                note = bank.mint(n=n)
                c1, c2 = strat.forge(note.prep_circuit(), rng)
                r1 = bank.verify(serial=note.serial, prep_circuit=c1)
                r2 = bank.verify(serial=note.serial, prep_circuit=c2)
                if r1.accepted and r2.accepted:
                    successes += 1
            elapsed = time.perf_counter() - t0
            rate = successes / trials
            # Wilson 95% CI half-width approx for plotting error bars
            ci = 1.96 * math.sqrt(max(rate * (1 - rate), 1e-12) / trials)
            rows.append(
                {
                    "strategy": strat.name,
                    "n": n,
                    "trials": trials,
                    "successes": successes,
                    "success_rate": rate,
                    "ci95_half": ci,
                    "theory_single_copy_3_4_pow_n": 0.75**n,
                    "theory_both_copies_5_8_pow_n": 0.625**n,
                    "elapsed_s": round(elapsed, 3),
                }
            )
            print(
                f"{strat.name:>24s}  n={n:>3d}  "
                f"success={successes}/{trials}  rate={rate:.4f}  "
                f"theory(5/8)^n={0.625**n:.4f}  elapsed={elapsed:.2f}s"
            )
    return rows


def save_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_plot(rows: list[dict], path: Path) -> None:
    """Log-y scatter+line of empirical forger success vs n, with theory curves."""
    fig, ax = plt.subplots(figsize=(7.8, 5.0))

    # All distinct n values for the theory curves.
    ns = sorted({r["n"] for r in rows})
    ns_arr = np.array(ns, dtype=float)
    ax.plot(
        ns_arr,
        0.75**ns_arr,
        linestyle="--",
        color="#888888",
        label=r"Theory: $(3/4)^n$ — single copy (MVW)",
    )
    ax.plot(
        ns_arr,
        0.625**ns_arr,
        linestyle="-",
        color="#222222",
        label=r"Theory: $(5/8)^n$ — both copies",
    )

    # Plot each strategy as a coloured series.
    strategy_colors = {
        "measure_resend_fixed_z": "#d83b3b",
        "measure_resend_random": "#3a7bd5",
    }
    for strat_name, color in strategy_colors.items():
        series = sorted(
            (r for r in rows if r["strategy"] == strat_name), key=lambda r: r["n"]
        )
        if not series:
            continue
        xs = [r["n"] for r in series]
        ys = [r["success_rate"] for r in series]
        errs = [r["ci95_half"] for r in series]
        # Replace zero rates with a small floor so log-y plot still shows them.
        ys_plot = [max(y, 1e-4) for y in ys]
        ax.errorbar(
            xs,
            ys_plot,
            yerr=errs,
            marker="o",
            linestyle="",
            color=color,
            ecolor=color,
            elinewidth=1,
            capsize=3,
            label=f"Empirical: {strat_name}",
        )

    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("Banknote size $n$ (qubits)")
    ax.set_ylabel("Forge success rate (both copies pass)")
    ax.set_title("Experiment 2: Forger success vs banknote size")
    ax.set_ylim(1e-5, 1.2)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 2 — forger success rate.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--ns", type=int, nargs="+", default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    trials = args.trials or (QUICK_TRIALS if args.quick else DEFAULT_TRIALS)
    ns = args.ns or (QUICK_NS if args.quick else DEFAULT_NS)

    print(f"Running exp2: ns={ns}, trials={trials}, seed={args.seed}")
    strategies = build_strategies()
    rows = run(strategies=strategies, ns=ns, trials=trials, seed=args.seed)

    csv_path = args.outdir / "exp2_forger_success_rate.csv"
    png_path = args.outdir / "exp2_forger_success_rate.png"
    save_csv(rows, csv_path)
    save_plot(rows, png_path)

    print(f"\nWrote {csv_path}")
    print(f"Wrote {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
