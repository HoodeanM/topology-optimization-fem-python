"""
Parametric Sensitivity & Convergence Study for 2D SIMP Topology Optimization.

Generates two publication-quality figures:
    1. results/mbb_topology.png — Optimized MBB & cantilever topologies side-by-side.
    2. results/sensitivity_convergence.png — Parametric volume-fraction trade-off curve
       and compliance convergence across filter radii.
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simp_topopt import TopOptConfig, run_simp

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def generate_benchmark_figure() -> None:
    """Solve and plot MBB beam and cantilever beam topology optimization benchmarks."""
    cfg_mbb = TopOptConfig(nelx=100, nely=35, volfrac=0.40, penal=3.0, rmin=2.2, problem="mbb", max_iter=100)
    cfg_cant = TopOptConfig(nelx=90, nely=45, volfrac=0.35, penal=3.0, rmin=2.0, problem="cantilever", max_iter=100)

    res_mbb = run_simp(cfg_mbb, verbose=False)
    res_cant = run_simp(cfg_cant, verbose=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=200)

    axes[0].imshow(-res_mbb.densities, cmap="gray", interpolation="bilinear", vmin=-1, vmax=0)
    axes[0].set_title(
        f"Half-MBB Beam (100×35, $V_f$={cfg_mbb.volfrac:.2f})\n"
        f"Final Compliance = {res_mbb.compliance_history[-1]:.2f} ({res_mbb.iterations} iters)",
        fontsize=10.5, fontweight="bold", pad=8,
    )
    axes[0].axis("off")

    axes[1].imshow(-res_cant.densities, cmap="gray", interpolation="bilinear", vmin=-1, vmax=0)
    axes[1].set_title(
        f"Cantilever Beam (90×45, $V_f$={cfg_cant.volfrac:.2f})\n"
        f"Final Compliance = {res_cant.compliance_history[-1]:.2f} ({res_cant.iterations} iters)",
        fontsize=10.5, fontweight="bold", pad=8,
    )
    axes[1].axis("off")

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "mbb_topology.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def generate_sensitivity_figure() -> None:
    """Run parametric sweeps over volume fraction and filter radius."""
    volfracs = [0.25, 0.30, 0.35, 0.40, 0.50, 0.60]
    final_compliances = []
    for vf in volfracs:
        res = run_simp(TopOptConfig(nelx=60, nely=20, volfrac=vf, penal=3.0, rmin=1.8, problem="mbb", max_iter=80))
        final_compliances.append(res.compliance_history[-1])

    rmins = [1.2, 2.0, 3.0]
    histories = {}
    for rm in rmins:
        res = run_simp(TopOptConfig(nelx=60, nely=20, volfrac=0.40, penal=3.0, rmin=rm, problem="mbb", max_iter=80))
        histories[rm] = res.compliance_history

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), dpi=200)

    # Panel A: Pareto / Sensitivity curve (Volume Fraction vs. Compliance)
    axes[0].plot(volfracs, final_compliances, marker="o", linewidth=2.2, color="#1F497D")
    for vf, c in zip(volfracs, final_compliances):
        axes[0].annotate(f"{c:.1f}", (vf, c), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
    axes[0].set_title("Compliance vs. Volume Fraction ($V_f$)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Target Volume Fraction ($V_f$)", fontsize=10)
    axes[0].set_ylabel("Minimum Compliance $C$ (lower = stiffer)", fontsize=10)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].margins(y=0.15)

    # Panel B: Convergence history across filter radii
    colors = ["#1F497D", "#2E8B57", "#C0504D"]
    for rm, col in zip(rmins, colors):
        hist = histories[rm]
        axes[1].plot(range(1, len(hist) + 1), hist, linewidth=2.0, label=f"$r_{{min}} = {rm:.1f}$ (final={hist[-1]:.1f})", color=col)
    axes[1].set_title("Convergence History Across Filter Radii", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Iteration", fontsize=10)
    axes[1].set_ylabel("Compliance $C$", fontsize=10)
    axes[1].set_yscale("log")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "sensitivity_convergence.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    generate_benchmark_figure()
    generate_sensitivity_figure()
