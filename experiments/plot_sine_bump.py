"""Figures of the simulation study (Section 4), from the files in results/.

  paths              -> figures/exp1_paths_plots.pdf              (Figure 1)
  pareto_distance    -> figures/exp2_pareto_distance_plots.pdf    (Figure 2)
  pareto_prediction  -> figures/exp2_pareto_prediction_plots.pdf  (Figure 68)
  distance           -> figures/exp3_distance_plots.pdf           (Figure 3)
  coverage           -> figures/exp4_coverage_plots.pdf           (Figure 4)
  ytrue              -> figures/exp4_ytrue_cloud_plots.pdf        (Figure 12)

The number of replicates, of failed model fits and of replicates without a CE
is printed for every setting. Medians, bands, means and coverages are computed
over the replicates for which a CE was found.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import (FIGURES_DIR, RESULTS_DIR, SINE_BETA, SINE_FAMILIES, SINE_LINKS, eval_piecewise_polynomial,
                    has_solution, inverse_link, load_model, sine_mean, sine_population_ce)
from sine_bump_mc import ETA_THRESHOLD, SAMPLE_SIZES
from sine_bump_pareto import threshold_grid
from sine_bump_paths import thresholds as path_thresholds

plt.rcParams.update({"font.size": 18, "axes.labelsize": 20, "axes.titlesize": 22, "xtick.labelsize": 18,
                     "ytick.labelsize": 18, "legend.fontsize": 16, "figure.titlesize": 24})


def read_runs(pattern, key):
    files = sorted((RESULTS_DIR).glob(pattern))
    if not files:
        raise FileNotFoundError(f"No results match {RESULTS_DIR / pattern}")
    df = pd.concat([pd.read_csv(f, keep_default_na=True) for f in files], ignore_index=True)
    df["error"] = df["error"].fillna("")
    duplicated = df.duplicated(subset=key)
    if duplicated.any():
        raise RuntimeError(f"Repeated {key} in {pattern}: {df.loc[duplicated, key].head().to_dict('records')}")
    return df


def report(df, by, value_col):
    """Print, per setting, replicates / failed fits / replicates without a CE."""
    summary = df.groupby(by).apply(lambda g: pd.Series({
        "replicates": len(g),
        "fit_errors": int((g["error"] != "").sum()),
        "no_ce": int(((g["error"] == "") & ~has_solution(g, value_col)).sum())}), include_groups=False)
    print(summary.to_string())
    return summary


def family_axes(ncols=3, **kwargs):
    fig, axes = plt.subplots(1, ncols, figsize=(18, 6), **kwargs)
    return fig, axes


def finish_axis(ax, family):
    ax.set_title(family.capitalize(), fontsize=20, fontweight="bold")
    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.grid(True, alpha=0.3, which="both", linestyle=":")


def plot_paths():
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    u_grid = np.linspace(0.0, np.sqrt(3), 500)
    markers = {0.5: "o", 0.95: "^"}
    for ax, family in zip(axes, SINE_FAMILIES):
        link = SINE_LINKS[family]
        df = pd.read_csv(RESULTS_DIR / "sine_paths" / f"{family}.csv")
        model = load_model(RESULTS_DIR / "sine_paths" / f"{family}_model.json")
        beta, gamma = np.array(model["beta"]), np.array(model["gamma"])
        x_min, x_max = np.array(model["X_min"]), np.array(model["X_max"])
        print(f"{family}: statuses {df['status'].value_counts().to_dict()}")

        ax.plot(u_grid, sine_mean(u_grid, 0, family), color="black", linewidth=2.5)
        ax.plot(u_grid, sine_mean(u_grid, 1, family), color="black", linewidth=2.5, linestyle="--")
        eta_hat = eval_piecewise_polynomial(u_grid, model["knots"], model["coefficients"])
        ax.plot(u_grid, inverse_link(eta_hat, link), color="blue", linewidth=2, alpha=0.4)
        ax.plot(u_grid, inverse_link(eta_hat + gamma[0], link), color="blue", linewidth=2, linestyle="--", alpha=0.4)

        x_cols = ["x0_x1", "x0_x2", "x0_x3"]
        u0 = ((df[x_cols].iloc[0].to_numpy(float) - x_min) / (x_max - x_min)) @ beta
        ax.scatter([u0], [df["y0"].iloc[0]], color="red", marker="x", s=200, linewidths=1.5, zorder=2)

        grid = path_thresholds(family)
        found = df[has_solution(df, "y")]
        for i, (level, marker) in enumerate(markers.items()):
            sub = found[np.isclose(found["confidence_level"], level)]
            x_cf = sub[["x_cf_x1", "x_cf_x2", "x_cf_x3"]].to_numpy(float)
            u_cf = ((x_cf - x_min) / (x_max - x_min)) @ beta
            sc = ax.scatter(u_cf, sub["y"], c=sub["prediction_threshold"], cmap="viridis", marker=marker,
                            vmin=grid[0], vmax=grid[-1], edgecolors="black", linewidths=0.8, s=60, zorder=3 + i)
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(r"Prediction threshold $\rho$", fontsize=16)
        ax.set_xlabel(r"Single Index $U = \boldsymbol{X}^\top\boldsymbol{\beta}$", fontsize=18)
        ax.set_ylabel("Predicted value", fontsize=18)
        finish_axis(ax, family)
    save(fig, "exp1_paths_plots.pdf")


def plot_pareto(objective):
    fig, axes = family_axes(sharey=(objective == "distance"))
    for ax, family in zip(axes, SINE_FAMILIES):
        df = read_runs(f"sine_pareto/{family}_{objective}_reps*.csv", ["rep", "k"])
        print(f"{family} ({objective}):")
        report(df.assign(family=family), ["family"], "value")
        grid = threshold_grid(family, objective)

        if objective == "distance":
            pop = [sine_population_ce(family, threshold=t) for t in grid]
            pop_value = [p["distance"] if p else np.nan for p in pop]
        else:
            pop = [sine_population_ce(family, max_distance=t) for t in grid]
            pop_value = [p["mean"] if p else np.nan for p in pop]
        ax.plot(grid, pop_value, marker="o", color="black", linewidth=3, label="Underlying model")

        values = df.assign(value=df["value"].where(has_solution(df, "value"))).pivot(index="rep", columns="k", values="value")
        lower, median, upper = (values.quantile(q, axis=0).to_numpy() for q in (0.025, 0.5, 0.975))
        ax.fill_between(grid, lower, upper, color="purple", alpha=0.3)
        ax.plot(grid, median, color="purple", linewidth=2, label="Median and 2.5%-97.5% percentiles")

        if objective == "distance":
            ax.set_xlabel(r"Prediction threshold ($\rho$)", fontsize=18)
        else:
            ax.set_xlabel(r"Cost threshold ($\varepsilon$)", fontsize=18)
            ax.set_ylabel("Predicted value", fontsize=18)
        ax.legend(fontsize=14, loc="upper left" if objective == "distance" else "lower right")
        finish_axis(ax, family)
    if objective == "distance":
        axes[0].set_ylabel(r"Distance $d$", fontsize=18)
    save(fig, f"exp2_pareto_{objective}_plots.pdf")


def mc_results(family):
    df = read_runs(f"sine_mc/{family}_n*_reps*.csv", ["n", "rep", "confidence_level"])
    df["found"] = has_solution(df, "y")
    x_cf = df[["x_cf_x1", "x_cf_x2", "x_cf_x3"]].to_numpy(float)
    df["z_cf"] = df["z_cf_z1"].round()
    df["y_true"] = sine_mean(x_cf @ SINE_BETA, df["z_cf"], family)
    rho = float(inverse_link(ETA_THRESHOLD, SINE_LINKS[family]))
    df["valid"] = df["y_true"] >= rho
    pop = sine_population_ce(family, threshold=rho)
    df["distance_to_population_ce"] = np.linalg.norm(x_cf - pop["x"], axis=1) + np.abs(df["z_cf"] - pop["z"])
    print(f"{family}:")
    report(df, ["n", "confidence_level"], "y")
    return df, rho


def log_n_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(SAMPLE_SIZES)
    ax.set_xticklabels(SAMPLE_SIZES, rotation=45, fontsize=14)
    ax.set_xlim(min(SAMPLE_SIZES) * 0.8, max(SAMPLE_SIZES) * 1.2)
    ax.set_xlabel("Sample size ($n$)", fontsize=18)


def plot_distance():
    fig, axes = family_axes()
    for ax, family in zip(axes, SINE_FAMILIES):
        df, _ = mc_results(family)
        for level, color in ((0.5, "darkred"), (0.95, "navy")):
            stats = df[df["found"] & np.isclose(df["confidence_level"], level)].groupby("n")["distance_to_population_ce"].agg(["mean", "std"])
            stats = stats.reindex(SAMPLE_SIZES)
            ax.errorbar(SAMPLE_SIZES, stats["mean"], yerr=stats["std"], marker="o", capsize=5, color=color,
                        linewidth=2, label=rf"$1-\alpha={level}$")
        log_n_axis(ax)
        ax.legend(fontsize=14, loc="best")
        finish_axis(ax, family)
    axes[0].set_ylabel(r"$d(\widehat{\boldsymbol{w}}_n, \boldsymbol{w}^*)$", fontsize=18)
    save(fig, "exp3_distance_plots.pdf")


def wilson_interval(p, n, z=1.96):
    """95% Wilson interval for a proportion p estimated from n replicates."""
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def plot_coverage():
    levels = [0.9, 0.95, 0.99]
    colors = sns.color_palette("Set1", n_colors=len(levels))
    fig, axes = family_axes(sharey=True)
    table = []
    for ax, family in zip(axes, SINE_FAMILIES):
        df, _ = mc_results(family)
        for level, color in zip(levels, colors):
            valid = df[df["found"] & np.isclose(df["confidence_level"], level)].groupby("n")["valid"]
            cov, n_found = valid.mean().reindex(SAMPLE_SIZES), valid.size().reindex(SAMPLE_SIZES)
            lower, upper = wilson_interval(cov, n_found)
            table.append(cov.rename((family, level)))
            ax.fill_between(SAMPLE_SIZES, 100 * lower, 100 * upper, color=color, alpha=0.25, linewidth=0)
            ax.axhline(100 * level, color=color, linestyle="--", linewidth=2, alpha=0.6)
            ax.plot(SAMPLE_SIZES, 100 * cov, marker="o", linewidth=2, color=color)
        log_n_axis(ax)
        finish_axis(ax, family)
    axes[0].set_ylabel("Coverage (%)", fontsize=18)
    handles = [Line2D([], [], color=c, marker="o", linewidth=2, label=rf"$1-\alpha={lv}$") for lv, c in zip(levels, colors)]
    handles += [Line2D([], [], color="gray", linestyle="--", linewidth=2, label="Nominal level"),
                Patch(color="gray", alpha=0.3, label="95% Wilson interval")]
    print("Coverage (fraction of CEs found that are valid for the underlying model):")
    print(pd.concat(table, axis=1).to_string())
    save(fig, "exp4_coverage_plots.pdf", legend_handles=handles)


def plot_ytrue(level=0.95):
    np.random.seed(0)  # seaborn draws the jitter of the points with np.random
    with sns.axes_style("whitegrid"):
        fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
        for i, (ax, family) in enumerate(zip(axes, SINE_FAMILIES)):
            df, rho = mc_results(family)
            sub = df[df["found"] & np.isclose(df["confidence_level"], level)].copy()
            sub["n"] = pd.Categorical(sub["n"], categories=SAMPLE_SIZES, ordered=True)
            sns.stripplot(x="n", y="y_true", data=sub, jitter=0.25, alpha=0.3, size=3.5, color="#1f77b4", zorder=1, ax=ax)
            sns.boxplot(x="n", y="y_true", data=sub, width=0.15, color="white", fliersize=0, zorder=2,
                        boxprops=dict(alpha=0.8, edgecolor="black"), medianprops=dict(color="black", linewidth=2), ax=ax)
            quantiles = sub.groupby("n", observed=False)["y_true"].quantile(1 - level)
            for j, q in enumerate(quantiles):
                ax.hlines(q, j - 0.2, j + 0.2, color="#9467bd", linewidth=3.5, zorder=4)
            ax.axhline(rho, color="#d62728", linestyle="--", linewidth=2.5)
            ax.set_title(family.capitalize(), fontsize=18, fontweight="bold")
            ax.set_ylabel("Predicted value", fontsize=16, labelpad=8)
            ax.tick_params(axis="y", labelsize=13)
            ax.set_ylim(sub["y_true"].min() - 0.05, sub["y_true"].max() + 0.1)
            if i < 2:
                ax.set_xlabel("")
                ax.tick_params(axis="x", labelbottom=False)
            else:
                ax.set_xlabel("Sample size ($n$)", fontsize=18, labelpad=10)
                ax.tick_params(axis="x", labelsize=13, rotation=45)
        save(fig, "exp4_ytrue_cloud_plots.pdf")


def save(fig, name, legend_handles=None):
    """Save the figure; with legend_handles, a single legend goes below the panels."""
    FIGURES_DIR.mkdir(exist_ok=True)
    if legend_handles is None:
        fig.tight_layout()
    else:
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.legend(handles=legend_handles, loc="lower center", ncol=len(legend_handles), fontsize=14,
                   bbox_to_anchor=(0.5, 0.0))
    fig.savefig(FIGURES_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {FIGURES_DIR / name}")


FIGURES = {"paths": plot_paths, "pareto_distance": lambda: plot_pareto("distance"),
           "pareto_prediction": lambda: plot_pareto("prediction"), "distance": plot_distance,
           "coverage": plot_coverage, "ytrue": plot_ytrue}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figures", nargs="+", choices=list(FIGURES) + ["all"])
    args = parser.parse_args()
    for name in (FIGURES if "all" in args.figures else args.figures):
        FIGURES[name]()
