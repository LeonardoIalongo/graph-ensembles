"""Plot benchmark results: time and peak memory against network size.

    uv run --group experiment python kernel_experiment/plot_results.py NAME FILE...

Writes NAME_time.png and NAME_memory.png. Solid lines are the chunked kernel,
dashed lines the dense one (full matrix in memory).
"""

import json
import sys

import matplotlib.pyplot as plt

COLOURS = {
    "ref_numpy": "#257de0",
    "opt_numba": "#f47230",
    "opt_torch": "#00b894",
    "opt_jax": "#f2a600",
    "ref_nemtropy:newton": "#7a5cd6",
    "ref_nemtropy:fixed-point": "#b9a6ee",
}
PANELS = {
    "fit_seconds": "Fit (s)",
    "degrees_seconds": "Expected degrees (s)",
    "sample_seconds": "Sample one graph (s)",
    "peak_memory_gb": "Peak memory (GB)",
}


def draw(axis, runs, measure):
    """One line per option and per run (chunked or dense)."""
    for run in runs:
        for option, colour in COLOURS.items():
            points = [
                r for r in run["results"] if r["option"] == option and measure in r
            ]
            if not points:
                continue
            axis.loglog(
                [p["num_nodes"] for p in points],
                [p[measure] for p in points],
                color=colour,
                linestyle="--" if run["dense"] else "-",
                marker="o",
                markersize=4,
                label=option + (" dense" if run["dense"] else ""),
            )
    axis.set_title(PANELS[measure], loc="left", fontsize=10)
    axis.set_xlabel("Number of nodes")
    axis.grid(color="#e5e5e5", linewidth=0.6)
    axis.spines[["top", "right"]].set_visible(False)


def main():
    name, *paths = sys.argv[1:]
    runs = [json.load(open(path)) for path in paths]
    environment = runs[0]["environment"]
    hardware = ", ".join(filter(None, [environment["gpu"], environment["cpu"]]))

    figure, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for axis, measure in zip(axes, list(PANELS)[:3]):
        draw(axis, runs, measure)
    figure.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncols=7, frameon=False
    )
    figure.suptitle(f"Time by operation, {hardware}", x=0.01, ha="left")
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(f"{name}_time.png", dpi=150)

    figure, axis = plt.subplots(figsize=(7, 4.5))
    draw(axis, runs, "peak_memory_gb")
    axis.legend(frameon=False, fontsize=8)
    figure.suptitle(f"Peak memory, {hardware}", x=0.01, ha="left", fontsize=10)
    figure.tight_layout()
    figure.savefig(f"{name}_memory.png", dpi=150)


if __name__ == "__main__":
    main()
