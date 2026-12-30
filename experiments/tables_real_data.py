"""LaTeX tables of the factual instances of the real-data experiments (Appendix C),
from the output of real_data.py. Each row gives the percentile, the response Y_true
(as it is modelled, see load_dataset), the predicted value Y_pred and the covariates
of the instance as they appear in the dataset.

framingham_modified uses the same instances as framingham, so it has no table.
Output: tables/factual_instances.tex (needs the float and pdflscape packages).
"""
import argparse
import re

import numpy as np
import pandas as pd

from common import RESULTS_DIR, TABLES_DIR, load_dataset, new_output_file

CAPTIONS = {"framingham": "Framingham dataset",
            "munich_dust": "Munich dust dataset, logit link",
            "munich_probit": "Munich dust dataset, probit link",
            "seoul_bike_sharing_demand_glm": "Seoul bike sharing demand dataset",
            "communities_and_crime": "Communities and crime SIM",
            "communities_and_crime_gplsim": "Communities and crime GPLSIM"}
MAX_COLUMNS = 21  # wider tables are split into parts
NARROW = 8        # tables with more columns are typeset in landscape


def latex_escape(text):
    return re.sub(r"([_%&#$])", r"\\\1", text)


def decimals(values):
    """Fewest decimals (at most 3) that represent all the values of the column."""
    for d in range(3):
        if np.allclose(values, np.round(values, d), rtol=0, atol=1e-9):
            return d
    return 3


def factual_table(name):
    data = load_dataset(name)
    results = pd.read_csv(RESULTS_DIR / "real" / f"{name}.csv")
    instances = results.groupby("instance").agg(percentile=("percentile", "first"), y0=("y0", "first"),
                                                n_percentiles=("percentile", "nunique"), n_y0=("y0", "nunique"))
    if (instances["n_percentiles"] > 1).any() or (instances["n_y0"] > 1).any():
        raise RuntimeError(f"An instance of {name} has more than one percentile or predicted value.")
    instances = instances.sort_values("percentile")

    covariates = pd.concat([df for df in (data.X, data.Z) if df is not None], axis=1)[data.covariates]
    rows = covariates.iloc[instances.index].reset_index(drop=True)
    # Check that the stored factual covariates are those of these observations.
    first = results.drop_duplicates("instance").set_index("instance").loc[instances.index]
    for col in rows.columns:
        stored = next((f"{p}0_{col}" for p in "xz" if f"{p}0_{col}" in first.columns), None)
        if stored is not None and pd.api.types.is_numeric_dtype(rows[col]) and not np.allclose(first[stored].to_numpy(float), rows[col].to_numpy(float)):
            raise RuntimeError(f"Covariate {col} of the results does not match the dataset.")

    pred_decimals = 0 if data.family == "poisson" else 3
    y = np.asarray(data.Y, dtype=float)
    y_decimals = decimals(y)
    table = {"Percentile": [str(int(p)) for p in instances["percentile"]],
             "Y_true": [f"{v:.{y_decimals}f}" for v in y[instances.index]],
             "Y_pred": [f"{v:.{pred_decimals}f}" for v in instances["y0"]]}
    for col in rows.columns:
        label = re.sub(r"^(X\d+|Z)_", "", col)
        if pd.api.types.is_numeric_dtype(covariates[col]):
            d = decimals(covariates[col].dropna().to_numpy(float))
            table[label] = [f"{v:.{d}f}" for v in rows[col]]
        else:
            table[label] = list(rows[col].astype(str))
    return pd.DataFrame(table)


def to_latex(table, caption):
    columns = list(table.columns[1:])
    n_parts = -(-(len(columns) + 1) // MAX_COLUMNS)
    size, extra = divmod(len(columns), n_parts)
    blocks, start = [], 0
    for k in range(n_parts):
        stop = start + size + (k < extra)
        blocks.append(columns[start:stop])
        start = stop
    landscape = len(table.columns) > NARROW
    lines = ["\\begin{landscape}"] if landscape else []
    for k, block in enumerate(blocks):
        part = table[["Percentile"] + block]
        title = caption if n_parts == 1 else f"{caption}, part {k + 1} of {n_parts}"
        lines += ["\\begin{table}[H]", "\\centering", f"\\caption{{{title}.}}"]
        lines += ["\\resizebox{\\linewidth}{!}{%"] if landscape else ["\\footnotesize"]
        lines += [f"\\begin{{tabular}}{{*{{{part.shape[1]}}}{{c}}}}", "\\hline",
                  " & ".join(latex_escape(c) for c in part.columns) + " \\\\", "\\hline"]
        lines += [" & ".join(latex_escape(v) for v in row) + " \\\\" for row in part.itertuples(index=False)]
        lines += ["\\hline", "\\end{tabular}" + ("%" if landscape else "")]
        lines += ["}"] if landscape else []
        lines += ["\\end{table}", ""]
    if landscape:
        lines.append("\\end{landscape}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", choices=list(CAPTIONS), help="datasets of the table (default: all)")
    parser.add_argument("--output", default=str(TABLES_DIR / "factual_instances.tex"))
    args = parser.parse_args()
    out = new_output_file(args.output)
    tex = "\n".join(to_latex(factual_table(name), CAPTIONS[name]) for name in args.datasets or CAPTIONS)
    out.write_text(tex, encoding="utf-8")
    print(f"Saved {out}")
