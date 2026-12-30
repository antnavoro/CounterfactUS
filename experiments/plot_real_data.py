"""Figures of the real-data experiments, from the output of real_data.py.

  1a_heatmap_global_<dataset>.pdf             50 instances, rho_50, 1 - alpha = 0.5 and 0.95
  1b_heatmap_s10_conf_<dataset>.pdf           S10 instances, rho_50, all confidence levels
  1c_heatmap_grid_pct<p>_<dataset>.pdf        S10 instance p: threshold x sparsity x confidence
  2_pareto_combined_<dataset>.pdf             distance of the CE against the threshold, S10
  3c_gplsim_combined_no_arrows_<dataset>.pdf  fitted curve with factual and CEs (not for GLMs)

Heatmap cells show (w*_j - w0_j) / (range of covariate j in the dataset); a cross
marks a CE that was not found. Pareto curves have a gap where a CE was not found.
"""
import argparse
import re
from collections import namedtuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from counterfactus.main import _normalize_df

from common import (FIGURES_DIR, REAL_DATASETS, RESULTS_DIR, eval_piecewise_polynomial, has_solution,
                    inverse_link, load_model)

plt.rcParams.update({"font.size": 14, "axes.labelsize": 16, "axes.titlesize": 18, "xtick.labelsize": 14,
                     "ytick.labelsize": 14, "legend.fontsize": 12, "figure.titlesize": 20})

# x tick label sizes of figures 1a, 1b and 1c, width of the crosses and size of figure 1a
Style = namedtuple("Style", "x1a x1b x1c cross figsize1a")
STYLES = {"communities": Style(7, 3, 3, 0.5, (24, 10)),
          "seoul": Style(14, 10, 8, 1.5, (24, 14)),
          "framingham": Style(24, 14, 14, 1.5, (24, 10))}
DEFAULT_STYLE = Style(14, 14, 14, 1.5, (24, 10))
CONFIDENCE_GRID = [0.5, 0.95]
CE_COLORS = ["tab:red", "tab:purple", "tab:brown", "tab:pink", "tab:gray", "tab:olive", "tab:cyan"]

Features = namedtuple("Features", "labels factual ce ranges")


def load(name):
    df = pd.read_csv(RESULTS_DIR / "real" / f"{name}.csv")
    model = load_model(RESULTS_DIR / "real" / f"{name}_model.json")
    if df.duplicated(["instance", "prediction_threshold", "max_l0", "confidence_level"]).any():
        raise RuntimeError(f"Repeated CEs in the results of {name}.")
    return df, model


def features(df, model):
    labels, factual, ce, ranges = [], [], [], []
    for part in ("x", "z"):
        for col, lo, hi in zip(model[f"{part}_columns"], model[f"{part}_mins"], model[f"{part}_maxs"]):
            labels.append(re.sub(r"^(X\d+|Z)_", "", col))
            factual.append(f"{part}0_{col}")
            ce.append(f"{part}_cf_{col}")
            # A constant covariate cannot change (its bounds are its value).
            ranges.append(hi - lo if hi > lo else 1.0)
    missing = [c for c in factual + ce if c not in df.columns]
    if missing:
        raise RuntimeError(f"Columns {missing} not in the results.")
    return Features(labels, factual, ce, np.array(ranges))


def changes(df, feats):
    return (df[feats.ce].to_numpy(float) - df[feats.factual].to_numpy(float)) / feats.ranges


def draw_crosses(ax, mat, lw):
    for i, j in np.argwhere(np.isnan(mat)):
        ax.plot([j, j + 1], [i, i + 1], color="black", lw=lw)
        ax.plot([j, j + 1], [i + 1, i], color="black", lw=lw)


def threshold_label(rho, model):
    return f"{rho:.0f}" if model["family"] == "poisson" else f"{rho:.3f}"


def sparsity_label(l0, feats):
    return str(len(feats.labels)) if np.isnan(l0) else str(int(l0))


def report(name, df):
    print(f"\n{name}: {len(df)} CEs")
    for design, sub in df.groupby("design", sort=False):
        found = has_solution(sub, "cost")
        print(f"  {design:20s} statuses {sub['status'].value_counts().sort_index().to_dict()}, "
              f"CE found {found.sum()}/{len(sub)}, not proven optimal {(found & (sub['status'] != 2)).sum()}")


def heatmap(ax, mat, style, **kwargs):
    sns.heatmap(mat, ax=ax, cmap="coolwarm", vmin=-1, vmax=1, **kwargs)
    draw_crosses(ax, mat, style.cross)


def fig_global(name, df, model, feats, style, out):
    base = df[df["design"].isin(["rest", "s10_confidence"]) & df["max_l0"].isna()]
    fig, axes = plt.subplots(1, 3, figsize=style.figsize1a, gridspec_kw={"width_ratios": [1, 1, 0.05]})
    for k, conf in enumerate(CONFIDENCE_GRID):
        sub = base[np.isclose(base["confidence_level"], conf)].sort_values("percentile")
        heatmap(axes[k], changes(sub, feats), style, xticklabels=feats.labels,
                yticklabels=sub["percentile"].astype(int) if k == 0 else False,
                cbar=k == 0, cbar_ax=axes[2] if k == 0 else None)
        axes[k].tick_params(axis="x", labelsize=style.x1a)
        rho = threshold_label(sub["prediction_threshold"].iloc[0], model)
        axes[k].set_title(f"$\\rho={rho}$, $1-\\alpha={conf}$", fontsize=32)
    axes[0].set_ylabel("Percentile", fontsize=28)
    plt.tight_layout()
    plt.savefig(out / f"1a_heatmap_global_{name}.pdf")
    plt.close()


def fig_s10_confidence(name, df, model, feats, style, out):
    base = df[df["design"] == "s10_confidence"]
    percentiles = sorted(base["percentile"].unique())
    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(2, 4, width_ratios=[1, 1, 1, 0.1])
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]
    cbar_ax = fig.add_subplot(gs[:, 3])
    for k, pct in enumerate(percentiles):
        sub = base[base["percentile"] == pct].sort_values("confidence_level")
        heatmap(axes[k], changes(sub, feats), style, xticklabels=feats.labels,
                yticklabels=sub["confidence_level"].round(3) if k % 3 == 0 else False,
                cbar=k == 0, cbar_ax=cbar_ax if k == 0 else None)
        axes[k].tick_params(axis="x", labelsize=style.x1b)
        rho = threshold_label(sub["prediction_threshold"].iloc[0], model)
        axes[k].set_title(f"Percentile {int(pct)}, $\\rho={rho}$")
        if k % 3 == 0:
            axes[k].set_ylabel("$1-\\alpha$")
    for ax in axes[len(percentiles):]:
        ax.axis("off")
    plt.tight_layout()
    # Centre the two panels of the bottom row.
    dx = axes[1].get_position().x0 - axes[0].get_position().x0
    for ax in axes[3:len(percentiles)]:
        pos = ax.get_position()
        ax.set_position([pos.x0 + dx / 2, pos.y0, pos.width, pos.height])
    plt.savefig(out / f"1b_heatmap_s10_conf_{name}.pdf")
    plt.close()


def grid_results(df):
    """S10 CEs for the threshold x sparsity x confidence grid (figures 1c and 2)."""
    grid = df[df["design"].isin(["s10_confidence", "s10_sparsity", "s10_high_threshold"])]
    grid = grid[grid["confidence_level"].isin(CONFIDENCE_GRID)]
    l0_values = sorted(grid["max_l0"].dropna().unique()) + [np.nan]
    return grid, l0_values


def select_l0(df, l0):
    return df[df["max_l0"].isna()] if np.isnan(l0) else df[df["max_l0"] == l0]


def fig_grid(name, df, model, feats, style, out):
    grid, l0_values = grid_results(df)
    for pct in sorted(grid["percentile"].unique()):
        fig = plt.figure(figsize=(4 * len(l0_values) + 2, 4 * len(CONFIDENCE_GRID)))
        gs = gridspec.GridSpec(len(CONFIDENCE_GRID), len(l0_values) + 1, width_ratios=[1] * len(l0_values) + [0.1])
        cbar_ax = fig.add_subplot(gs[:, -1])
        for i, conf in enumerate(CONFIDENCE_GRID):
            for j, l0 in enumerate(l0_values):
                ax = fig.add_subplot(gs[i, j])
                sub = select_l0(grid[(grid["percentile"] == pct) & (grid["confidence_level"] == conf)], l0)
                sub = sub.sort_values("prediction_threshold")
                last_row, first_col = i == len(CONFIDENCE_GRID) - 1, j == 0
                heatmap(ax, changes(sub, feats), style,
                        xticklabels=feats.labels if last_row else False,
                        yticklabels=[threshold_label(r, model) for r in sub["prediction_threshold"]] if first_col else False,
                        cbar=i == 0 and j == 0, cbar_ax=cbar_ax if i == 0 and j == 0 else None)
                if last_row:
                    ax.tick_params(axis="x", labelsize=style.x1c)
                if first_col:
                    ax.tick_params(axis="y", labelsize=10 if "framingham" in name else 12)
                    ax.set_ylabel(f"($1-\\alpha = {conf}$)\nThreshold ($\\rho$)")
                if i == 0:
                    ax.set_title(f"$\\sigma = {sparsity_label(l0, feats)}$")
        plt.tight_layout()
        plt.savefig(out / f"1c_heatmap_grid_pct{int(pct)}_{name}.pdf")
        plt.close()


def fig_pareto(name, df, model, feats, style, out):
    grid, l0_values = grid_results(df)
    percentiles = sorted(grid["percentile"].unique())
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(len(CONFIDENCE_GRID), len(l0_values), figsize=(5 * len(l0_values), 4 * len(CONFIDENCE_GRID)),
                             squeeze=False, sharex=True, sharey=True)
    lines = []
    for i, conf in enumerate(CONFIDENCE_GRID):
        for j, l0 in enumerate(l0_values):
            ax = axes[i, j]
            sub = select_l0(grid[grid["confidence_level"] == conf], l0)
            for k, pct in enumerate(percentiles):
                curve = sub[sub["percentile"] == pct].sort_values("prediction_threshold")
                line, = ax.plot(curve["prediction_threshold"], curve["cost"], marker="o", linewidth=2, color=colors[k % len(colors)])
                if i == 0 and j == 0:
                    lines.append(line)
            ax.grid(True, alpha=0.3)
            if j == 0:
                ax.set_ylabel(f"($1-\\alpha = {conf}$)\nDistance")
            if i == len(CONFIDENCE_GRID) - 1:
                ax.set_xlabel("Prediction threshold ($\\rho$)")
            if i == 0:
                ax.set_title(f"$\\sigma = {sparsity_label(l0, feats)}$")
    fig.legend(lines, [f"Percentile {int(p)}" for p in percentiles], loc="lower center", ncol=len(percentiles), bbox_to_anchor=(0.5, 0.0))
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(out / f"2_pareto_combined_{name}.pdf")
    plt.close()


def single_index(df, model, prefix):
    """x^T beta for the factual (prefix 'x0_') or CE (prefix 'x_cf_') covariates of each row."""
    x = df[[f"{prefix}{c}" for c in model["x_columns"]]].to_numpy(float)
    x_norm = _normalize_df(x, mins=np.array(model["x_mins"]), maxs=np.array(model["x_maxs"]))[0]
    return x_norm @ np.array(model["beta"])


def fig_curves(name, df, model, feats, style, out):
    base = df[df["design"].isin(["s10_confidence", "s10_high_threshold"]) & df["max_l0"].isna()]
    base = base[base["confidence_level"].isin(CONFIDENCE_GRID)]
    percentiles = sorted(base["percentile"].unique())
    thresholds = sorted(base["prediction_threshold"].unique())
    color = dict(zip(thresholds, CE_COLORS))
    knots, coeffs, gamma = model["knots"], model["coefficients"], model["gamma"]
    t = np.linspace(min(knots), max(knots), 500)
    eta = eval_piecewise_polynomial(t, knots, coeffs)

    def mean(e):
        return inverse_link(e, model["link"])

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    handles = {}
    for k, pct in enumerate(percentiles):
        ax = axes[k]
        if not gamma:
            handles["$\\hat\\eta(\\boldsymbol{x}^\\top\\boldsymbol{\\hat\\beta})$"], = ax.plot(t, mean(eta), color="blue", linewidth=2)
        elif len(gamma) == 1:
            handles["Z=0"], = ax.plot(t, mean(eta), color="blue", linewidth=2)
            handles["Z=1"], = ax.plot(t, mean(eta + gamma[0]), color="orange", linewidth=2)
        else:
            lo, hi = model["linear_term_range"]
            handles["Linear-term effect"] = ax.fill_between(t, mean(eta + lo), mean(eta + hi), color="blue", alpha=0.2)
            handles["Nonparametric curve"], = ax.plot(t, mean(eta), "b--", linewidth=1)

        rows = base[base["percentile"] == pct]
        handles["Factual ($\\boldsymbol{w_0}$)"], = ax.plot(single_index(rows.iloc[:1], model, "x0_"), rows["y0"].iloc[:1],
                                                             "gx", markersize=14, markeredgewidth=1.5, zorder=6)
        rows = rows[has_solution(rows, "y")]
        u = single_index(rows, model, "x_cf_")
        for (_, row), u_cf in zip(rows.iterrows(), u):
            rho = threshold_label(row["prediction_threshold"], model)
            if row["confidence_level"] == 0.5:
                label, marker, size = f"Ordinary CE ($\\rho={rho}$)", "o", 10
            else:
                label, marker, size = f"Robust CE ($1-\\alpha=0.95,\\,\\rho={rho}$)", "^", 8
            handles[label], = ax.plot(u_cf, row["y"], marker=marker, color=color[row["prediction_threshold"]], markersize=size,
                                      markeredgecolor="black", markeredgewidth=1, linestyle="None", zorder=7)
        ax.set_title(f"Percentile {int(pct)}")
        ax.grid(True, alpha=0.3)
        if k + 3 >= len(percentiles):
            ax.set_xlabel("Single index ($\\boldsymbol{x}^\\top\\widehat{\\boldsymbol{\\beta}}$)")
        else:
            ax.set_xticklabels([])
        if k % 3 == 0:
            ax.set_ylabel("Prediction")
    for ax in axes[len(percentiles):]:
        ax.axis("off")
    order = {"Factual": 0, "Ordinary CE": 1, "Robust CE": 2}
    labels = sorted(handles, key=lambda s: (next((v for key, v in order.items() if key in s), 3), s))
    axes[len(percentiles)].legend([handles[s] for s in labels], labels, loc="center", fontsize=12)
    plt.tight_layout()
    plt.savefig(out / f"3c_gplsim_combined_no_arrows_{name}.pdf")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", choices=REAL_DATASETS, help="datasets to plot (default: all)")
    args = parser.parse_args()
    out = FIGURES_DIR / "real"
    out.mkdir(parents=True, exist_ok=True)
    for name in args.datasets or REAL_DATASETS:
        df, model = load(name)
        report(name, df)
        feats = features(df, model)
        style = next((s for key, s in STYLES.items() if key in name), DEFAULT_STYLE)
        fig_global(name, df, model, feats, style, out)
        fig_s10_confidence(name, df, model, feats, style, out)
        fig_grid(name, df, model, feats, style, out)
        fig_pareto(name, df, model, feats, style, out)
        if model["x_columns"]:
            fig_curves(name, df, model, feats, style, out)
