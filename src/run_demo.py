"""Entry point for a toy illustration on synthetic data.

Inspired by Asgarov et al., "CAPTURE: Minimizing Watch Time for Reliable
Temporal Video Grounding" (arXiv:2611.38466). This is not the paper's method.
The toy asks a narrower question. If the distribution of the true moment were
known exactly, what is the least footage a viewer must watch so that it holds
a clip at tIoU >= tau with probability 0.8? It sweeps tau over three synthetic
shapes of location uncertainty.

Run from the repo root:   python3 src/run_demo.py
All numbers use only the Python standard library. The figure uses matplotlib
when it is installed and a tiny built-in PNG writer otherwise.
"""

import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import toy_oracle as T  # noqa: E402

ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results")

N_CELLS = 40          # toy video of 40 one-second cells
TARGET = 0.8          # required success probability (toy choice)
TAUS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]   # tau 1.0 means the whole moment sits in one piece
SEED = 0
N_MC = 20000          # random draws per region for the sanity check

# Each mode: (weight, center cell, length in cells, center sd, length sd).
SCENARIOS = {
    "one_loc": [(1.0, 14.0, 8.0, 1.5, 1.5)],
    "two_loc": [(0.55, 10.0, 8.0, 1.5, 1.5), (0.45, 30.0, 8.0, 1.5, 1.5)],
    "spread": [(1.0, 20.0, 8.0, 6.0, 1.5)],
}
LABELS = {"one_loc": "one likely location", "two_loc": "two likely locations",
          "spread": "spread out location"}
MARKERS = {"one_loc": "o", "two_loc": "s", "spread": "^"}


def run_sweep():
    """Compute oracle watch fractions for every scenario and tau."""
    rng = random.Random(SEED)
    out, spans_by_name = {}, {}
    max_err, mc_min = 0.0, 1.0
    for name, modes in SCENARIOS.items():
        spans = T.make_span_dist(N_CELLS, modes)
        spans_by_name[name] = spans
        out[name] = {}
        for tau in TAUS:
            table = T.piece_table(N_CELLS, spans, tau)
            length, p_dp, pieces = T.shortest_region(N_CELLS, table, TARGET)
            length1, piece1 = T.shortest_single_piece(N_CELLS, table, TARGET)
            p_exact = T.region_success_exact(spans, pieces, tau)
            max_err = max(max_err, abs(p_exact - p_dp))
            p_mc = T.region_success_mc(spans, pieces, tau, rng, N_MC)
            mc_min = min(mc_min, p_mc)
            out[name][tau] = {"multi": length / N_CELLS, "single": length1 / N_CELLS,
                              "pieces": pieces, "piece1": piece1, "p": p_exact}
    return out, spans_by_name, max_err, mc_min


def y_top(out):
    """Upper y limit that leaves room for the legend above the curves."""
    vals = [r[k] for d in out.values() for r in d.values() for k in ("multi", "single")]
    return round(min(1.0, max(vals)) + 0.45, 1)


def plot_matplotlib(out, spans_by_name, path):
    """Two panels: the tau sweep, and the chosen regions for two locations."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 5.0), dpi=120)
    ax = axes[0]
    for name in SCENARIOS:
        m = [out[name][t]["multi"] for t in TAUS]
        s = [out[name][t]["single"] for t in TAUS]
        ax.plot(TAUS, m, "-", color="black", marker=MARKERS[name], ms=5,
                label=LABELS[name] + ", pieces")
        ax.plot(TAUS, s, "--", color="0.45", marker=MARKERS[name], ms=5, mfc="white",
                label=LABELS[name] + ", one piece")
    ax.set_xlabel("tIoU threshold tau")
    ax.set_ylabel("minimum watch fraction of video")
    ax.set_ylim(0, y_top(out))
    ax.set_title("Oracle watch time vs tau", fontsize=9)
    ax.legend(fontsize=6, loc="upper left")

    ax = axes[1]
    cov = T.cell_cover_prob(N_CELLS, spans_by_name["two_loc"])
    ax.plot([c + 0.5 for c in range(N_CELLS)], cov, color="black", lw=1.5,
            label="P(cell inside true moment)")
    two = out["two_loc"]
    rows = [("pieces, tau 0.5", two[0.5]["pieces"], 1.15, "0.35", None),
            ("pieces, tau 1.0", two[1.0]["pieces"], 1.30, "0.75", "//"),
            ("one piece, tau 0.5", [two[0.5]["piece1"]], 1.45, "white", "xx")]
    for label, pieces, y, fc, hatch in rows:
        ax.broken_barh([(a, b - a) for a, b in pieces], (y - 0.05, 0.1),
                       facecolors=fc, edgecolor="black", hatch=hatch, label=label)
    ax.set_xlim(0, N_CELLS)
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("time (cells of 1 s)")
    ax.set_ylabel("probability (bars show watched regions)")
    ax.set_title("Two likely locations, chosen regions", fontsize=9)
    ax.legend(fontsize=6, loc="center right")

    fig.suptitle("Toy oracle minimum watch time, target success %.1f (synthetic data)"
                 % TARGET, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_fallback(out, path):
    """Standard-library figure with the tau sweep only."""
    import png_fallback
    series = []
    for name in SCENARIOS:
        series.append((LABELS[name] + ", pieces",
                       [out[name][t]["multi"] for t in TAUS], 0, False, MARKERS[name]))
        series.append((LABELS[name] + ", one piece",
                       [out[name][t]["single"] for t in TAUS], 110, True, MARKERS[name]))
    png_fallback.line_plot(path, TAUS, series,
                           "Toy oracle minimum watch time, target 0.8 (synthetic data)",
                           "tIoU threshold tau", "watch fraction of video",
                           (0.0, y_top(out)))


def main():
    t0 = time.time()
    os.makedirs(RESULTS, exist_ok=True)
    out, spans_by_name, max_err, mc_min = run_sweep()

    print("Toy oracle on synthetic data. Target success %.2f, video of %d one-second cells."
          % (TARGET, N_CELLS))
    print("Watch fraction = length of the shortest watched region / video length.")
    print("%-22s %5s %12s %10s" % ("scenario", "tau", "any pieces", "one piece"))
    for name in SCENARIOS:
        for tau in TAUS:
            r = out[name][tau]
            print("%-22s %5.2f %12.3f %10.3f" % (LABELS[name], tau, r["multi"], r["single"]))
    print("Pieces chosen for two likely locations at tau 0.5:", out["two_loc"][0.5]["pieces"])
    print("Check, largest gap between DP and direct success probability: %.2e" % max_err)
    print("Check, lowest sampled success over all regions: %.4f (%d draws each)"
          % (mc_min, N_MC))

    fig_path = os.path.join(RESULTS, "figure.png")
    try:
        plot_matplotlib(out, spans_by_name, fig_path)
        backend = "matplotlib"
    except Exception as exc:  # matplotlib missing or broken
        print("matplotlib not usable (%s), using the built-in PNG writer." % type(exc).__name__)
        plot_fallback(out, fig_path)
        backend = "stdlib"

    res = {
        "target_success": TARGET,
        "n_cells": N_CELLS,
        "one_loc_t05": round(out["one_loc"][0.5]["multi"], 4),
        "one_loc_t10": round(out["one_loc"][1.0]["multi"], 4),
        "two_loc_t05": round(out["two_loc"][0.5]["multi"], 4),
        "two_loc_t10": round(out["two_loc"][1.0]["multi"], 4),
        "two_loc_t05_one_piece": round(out["two_loc"][0.5]["single"], 4),
        "spread_t05": round(out["spread"][0.5]["multi"], 4),
        "spread_t10": round(out["spread"][1.0]["multi"], 4),
        "dp_check_max_err": float("%.2e" % max_err),
        "mc_min_success": round(mc_min, 4),
        "figure_backend": backend,
    }
    with open(os.path.join(RESULTS, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("Wrote results/results.json and results/figure.png (%s) in %.1f s."
          % (backend, time.time() - t0))


if __name__ == "__main__":
    main()
