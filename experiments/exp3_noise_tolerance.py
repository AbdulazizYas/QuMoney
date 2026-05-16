"""Experiment 3: Noise tolerance and verification-threshold tuning.

For each (n, p) cell:
  1. Mint ``--trials`` honest banknotes, push them through a transmission
     channel (id gates picking up depolarizing noise), and verify under the
     same noise model. Record the per-trial match count.
  2. Run ``--trials`` forge attempts (MeasureResendFixed). The forger's own
     intercept-measurement is noisy too, mirroring a realistic attacker.
     Verify each copy and record its match count.

Then, for each candidate threshold tau in {0, ..., n}:
  honest_accept(tau)  = P(matches >= tau)             on honest trials
  forge_accept(tau)   = P(both copies have matches >= tau)
  advantage(tau)      = honest_accept - forge_accept

The optimal tau* is argmax advantage. We report:
  - exp3_noise_tolerance.csv          (n, p, tau, honest_accept, forge_accept, ...)
  - exp3_threshold_curves.png         tradeoff curves at a fixed n across p
  - exp3_optimal_advantage_heatmap.png  best advantage on the (n, p) grid

Run:
    python experiments/exp3_noise_tolerance.py           # full run
    python experiments/exp3_noise_tolerance.py --quick   # dev run
    python experiments/exp3_noise_tolerance.py --seed 42
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from quantum_money.bank import Bank  # noqa: E402
from quantum_money.forger import MeasureResendFixed  # noqa: E402
from quantum_money.noise import add_transmission_channel, depolarizing_noise  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"

DEFAULT_NS = [4, 8, 16, 32]
DEFAULT_PS = [0.001, 0.005, 0.01, 0.02, 0.05]
QUICK_NS = [4, 8]
QUICK_PS = [0.005, 0.02]
DEFAULT_TRIALS = 500
QUICK_TRIALS = 100
TRANSMISSION_DEPTH = 1  # id-gate layers inserted between mint and verify


def collect_match_counts(
    n: int,
    p: float,
    trials: int,
    seed: int | None,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Run ``trials`` honest verifications and ``trials`` forge attempts.

    Returns:
      honest_matches: list of length ``trials`` with per-trial match counts.
      forge_matches:  list of length ``trials`` of (matches1, matches2) for
                      the forger's two copies.
    """
    noise_model = depolarizing_noise(p)
    bank = Bank(seed=seed, noise_model=noise_model)
    forger = MeasureResendFixed(simulator=bank._simulator)  # noqa: SLF001 — exp glue
    rng = np.random.default_rng(seed)

    honest_matches: list[int] = []
    forge_matches: list[tuple[int, int]] = []

    for _ in range(trials):
        # --- honest path ---
        note = bank.mint(n=n)
        channeled = add_transmission_channel(note.prep_circuit(), depth=TRANSMISSION_DEPTH)
        r = bank.verify(serial=note.serial, prep_circuit=channeled)
        honest_matches.append(r.matches)

        # --- forge path: separate banknote so the registry entry is fresh ---
        note2 = bank.mint(n=n)
        forger_input = add_transmission_channel(
            note2.prep_circuit(), depth=TRANSMISSION_DEPTH
        )
        c1, c2 = forger.forge(forger_input, rng)
        c1_channeled = add_transmission_channel(c1, depth=TRANSMISSION_DEPTH)
        c2_channeled = add_transmission_channel(c2, depth=TRANSMISSION_DEPTH)
        r1 = bank.verify(serial=note2.serial, prep_circuit=c1_channeled)
        r2 = bank.verify(serial=note2.serial, prep_circuit=c2_channeled)
        forge_matches.append((r1.matches, r2.matches))

    return honest_matches, forge_matches


def accept_rates_for_thresholds(
    honest_matches: Sequence[int],
    forge_matches: Sequence[tuple[int, int]],
    n: int,
) -> list[dict]:
    """For each tau in [0, n] compute honest and both-copies forge accept rates."""
    rows: list[dict] = []
    h = np.asarray(honest_matches)
    f = np.asarray(forge_matches)
    for tau in range(0, n + 1):
        honest_rate = float(np.mean(h >= tau))
        if f.size:
            both_pass = (f[:, 0] >= tau) & (f[:, 1] >= tau)
            forge_rate = float(np.mean(both_pass))
        else:
            forge_rate = 0.0
        rows.append(
            {
                "tau": tau,
                "honest_accept": honest_rate,
                "forge_accept": forge_rate,
                "advantage": honest_rate - forge_rate,
            }
        )
    return rows


def run(
    ns: Sequence[int],
    ps: Sequence[float],
    trials: int,
    seed: int | None,
) -> list[dict]:
    rows: list[dict] = []
    for n in ns:
        for p in ps:
            t0 = time.perf_counter()
            honest_matches, forge_matches = collect_match_counts(
                n=n, p=p, trials=trials, seed=seed
            )
            for cell in accept_rates_for_thresholds(honest_matches, forge_matches, n=n):
                rows.append(
                    {
                        "n": n,
                        "p": p,
                        "trials": trials,
                        "transmission_depth": TRANSMISSION_DEPTH,
                        **cell,
                    }
                )
            best = max(
                accept_rates_for_thresholds(honest_matches, forge_matches, n=n),
                key=lambda r: r["advantage"],
            )
            elapsed = time.perf_counter() - t0
            print(
                f"n={n:>3d}  p={p:.3f}  tau*={best['tau']:>2d}  "
                f"honest={best['honest_accept']:.3f}  forge={best['forge_accept']:.3f}  "
                f"adv={best['advantage']:.3f}  elapsed={elapsed:.1f}s"
            )
    return rows


def save_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_threshold_curves(rows: list[dict], n_focus: int, path: Path) -> None:
    """Tradeoff curves at fixed n: honest_accept and forge_accept vs tau, one line per p."""
    ps = sorted({r["p"] for r in rows if r["n"] == n_focus})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    cmap = plt.cm.viridis
    colors = [cmap(i / max(len(ps) - 1, 1)) for i in range(len(ps))]

    for ax, metric, title in [
        (axes[0], "honest_accept", f"Honest acceptance vs threshold (n={n_focus})"),
        (axes[1], "forge_accept", f"Forge acceptance (both copies, n={n_focus})"),
    ]:
        for p, color in zip(ps, colors, strict=True):
            series = sorted(
                (r for r in rows if r["n"] == n_focus and r["p"] == p),
                key=lambda r: r["tau"],
            )
            taus = [r["tau"] for r in series]
            vals = [r[metric] for r in series]
            ax.plot(taus, vals, marker="o", color=color, label=f"p={p:.3f}")
        ax.set_xlabel(r"Threshold $\tau$ (matches required out of n)")
        ax.set_ylabel("Acceptance rate")
        ax.set_title(title)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_advantage_heatmap(rows: list[dict], path: Path) -> None:
    """Heatmap of the maximum (honest - forge) advantage over the (n, p) grid."""
    ns = sorted({r["n"] for r in rows})
    ps = sorted({r["p"] for r in rows})
    grid = np.zeros((len(ns), len(ps)))
    tau_grid = np.zeros((len(ns), len(ps)), dtype=int)
    for i, n in enumerate(ns):
        for j, p in enumerate(ps):
            cell_rows = [r for r in rows if r["n"] == n and r["p"] == p]
            best = max(cell_rows, key=lambda r: r["advantage"])
            grid[i, j] = best["advantage"]
            tau_grid[i, j] = best["tau"]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    im = ax.imshow(grid, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1, origin="lower")
    ax.set_xticks(range(len(ps)))
    ax.set_xticklabels([f"{p:.3f}" for p in ps])
    ax.set_yticks(range(len(ns)))
    ax.set_yticklabels([str(n) for n in ns])
    ax.set_xlabel("Depolarizing noise rate $p$")
    ax.set_ylabel("Banknote size $n$")
    ax.set_title("Maximum security advantage = honest_accept - forge_accept at $\\tau^*$")
    for i in range(len(ns)):
        for j in range(len(ps)):
            ax.text(
                j,
                i,
                f"{grid[i, j]:.2f}\n$\\tau^*$={tau_grid[i, j]}",
                ha="center",
                va="center",
                fontsize=8,
                color="black",
            )
    fig.colorbar(im, ax=ax, label="advantage")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Experiment 3 — noise tolerance.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--ns", type=int, nargs="+", default=None)
    parser.add_argument("--ps", type=float, nargs="+", default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--focus-n",
        type=int,
        default=None,
        help="Banknote size to feature in the threshold-curve plot. "
        "Defaults to the largest n in the sweep.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    trials = args.trials or (QUICK_TRIALS if args.quick else DEFAULT_TRIALS)
    ns = args.ns or (QUICK_NS if args.quick else DEFAULT_NS)
    ps = args.ps or (QUICK_PS if args.quick else DEFAULT_PS)

    print(f"Running exp3: ns={ns}, ps={ps}, trials={trials}, seed={args.seed}")
    rows = run(ns=ns, ps=ps, trials=trials, seed=args.seed)

    csv_path = args.outdir / "exp3_noise_tolerance.csv"
    curves_path = args.outdir / "exp3_threshold_curves.png"
    heatmap_path = args.outdir / "exp3_optimal_advantage_heatmap.png"
    save_csv(rows, csv_path)

    focus_n = args.focus_n if args.focus_n is not None else max(ns)
    plot_threshold_curves(rows, n_focus=focus_n, path=curves_path)
    plot_advantage_heatmap(rows, path=heatmap_path)

    print(f"\nWrote {csv_path}")
    print(f"Wrote {curves_path}")
    print(f"Wrote {heatmap_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
