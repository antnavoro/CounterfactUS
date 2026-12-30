# Experiments of "Counterfactual explanations for the generalized partially linear single index model"

Code to reproduce the simulation study (Section 4), the real-data experiments
(Section 5) and the corresponding appendix figures and tables. CEs are computed
with the [CounterfactUS](https://pypi.org/project/CounterfactUS/) package.

## Requirements

- Python with `counterfactus==0.2.2`, `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn` and `rpy2`.
- Gurobi (`gurobipy`) with a valid license.
- R with the packages `gplsim` and `mgcv`.

Versions used for the paper: Python 3.12.8, numpy 2.2.6, pandas 2.3.3, scipy 1.15.1,
matplotlib 3.10.0, seaborn 0.13.2, rpy2 3.6.4, Gurobi 13.0.1, R 4.5.2, gplsim 1.0.0, mgcv 1.9.3.

Run every command from this folder. Results are written to `results/`, figures to
`figures/` and tables to `tables/`. No script overwrites an existing result file.

The folders `results/`, `figures/` and `tables/`, and `data/framingham_carroll_1997_cleaned.csv`,
already contain the outputs used in the paper, so the plotting commands can be run directly.
To rerun a script, first move or delete its output files: the scripts stop if an output file
already exists (the plotting scripts do overwrite the figures). CEs that reach the Gurobi time
limit may differ between runs.

## Simulation study (sine-bump model)

Figure 1 (`figures/exp1_paths_plots.pdf`):

```
python sine_bump_paths.py
python plot_sine_bump.py paths
```

Figure 2 (`figures/exp2_pareto_distance_plots.pdf`):

```
python sine_bump_pareto.py --family gaussian --objective distance
python sine_bump_pareto.py --family binomial --objective distance
python sine_bump_pareto.py --family poisson --objective distance
python plot_sine_bump.py pareto_distance
```

Figures 3, 4 and 12 (`figures/exp3_distance_plots.pdf`, `figures/exp4_coverage_plots.pdf`,
`figures/exp4_ytrue_cloud_plots.pdf`):

```
python sine_bump_mc.py --family gaussian
python sine_bump_mc.py --family binomial
python sine_bump_mc.py --family poisson
python plot_sine_bump.py distance coverage ytrue
```

Figure 68, Appendix E (`figures/exp2_pareto_prediction_plots.pdf`):

```
python sine_bump_pareto.py --family gaussian --objective prediction --time-limit 600
python sine_bump_pareto.py --family binomial --objective prediction --time-limit 600
python sine_bump_pareto.py --family poisson --objective prediction --time-limit 600
python plot_sine_bump.py pareto_prediction
```

Each CE has a Gurobi time limit of 9000 s in Figures 1 to 4 and 12, and of 600 s in Figure 68
(`--time-limit` of `sine_bump_pareto.py`). In Figures 3, 4 and 12 the Gurobi feasibility
tolerance (`FeasibilityTol`) is 1e-9 instead of the default 1e-6.

The Monte Carlo runs (2000 replicates, and for Figures 3, 4 and 12 eight sample sizes)
can be split into independent jobs with `--reps start:stop` and `--n`, e.g.
`python sine_bump_mc.py --family poisson --n 100000 --reps 0:500`. Each job writes
its own file; the plotting script reads all of them and stops if a replicate
appears twice. It prints, for each setting, the number of replicates, of failed
model fits and of replicates for which no CE was found.

## Real data

Figures 5 to 11 (Section 5), Figures 13 to 67 (Appendix D) and Tables 2 to 15 (Appendix C):

```
python real_data.py framingham framingham_modified munich_dust munich_probit seoul_bike_sharing_demand_glm communities_and_crime communities_and_crime_gplsim
python plot_real_data.py
python tables_real_data.py
```

`real_data.py` also accepts a subset of the datasets. Each CE has a Gurobi time limit
of 3600 s (`--time-limit`). The figures are written to `figures/real/` and the tables
to `tables/factual_instances.tex`:

| Paper | File |
|---|---|
| Figure 5 | `1a_heatmap_global_framingham.pdf` |
| Figure 6 | `1a_heatmap_global_framingham_modified.pdf` |
| Figures 7, 8 | `1c_heatmap_grid_pct50_<dataset>.pdf`, Munich dust with logit and probit link |
| Figure 9 | `2_pareto_combined_seoul_bike_sharing_demand_glm.pdf` |
| Figures 10, 11 | `3c_gplsim_combined_no_arrows_<dataset>.pdf`, communities and crime SIM and GPLSIM |
| Figures 13 to 17 | `1a_heatmap_global_<dataset>.pdf`, the other five datasets |
| Figures 18 to 24 | `1b_heatmap_s10_conf_<dataset>.pdf` |
| Figures 25 to 57 | `1c_heatmap_grid_pct<p>_<dataset>.pdf`, p = 50 (except Munich dust), 40, 30, 20, 10 |
| Figures 58 to 63 | `2_pareto_combined_<dataset>.pdf`, all but Seoul bike sharing demand |
| Figures 64 to 67 | `3c_gplsim_combined_no_arrows_<dataset>.pdf`, Framingham and Munich dust |
| Tables 2 to 15 | `factual_instances.tex` |

Within each group the datasets are in the order of the `real_data.py` command above.

## Data

- `framingham_carroll_1997_prepared.csv`: Framingham Heart Study data of Carroll et al. (1997), 1615 men,
  as distributed with Carroll, Ruppert, Stefanski and Crainiceanu (2006) (`Framinghamdata` in the R package
  `refitME`), with the logarithm of the serum cholesterol level.
- `framingham_carroll_1997_cleaned.csv`: the Framingham data after removing outliers, produced by
  `python clean_framingham.py`.
- `munich_dust_carroll_1997_prepared.csv`: Munich Dust Study data, 1246 workers (Data Archive of the
  Department of Statistics, LMU Munich; `dust` in the R package `catdata`), with log(1 + dust concentration).
- `SeoulBikeData.csv`: Seoul bike sharing demand, UCI Machine Learning Repository (dataset 560,
  https://doi.org/10.24432/C5F62R), CC BY 4.0.
- `communities.data`, `communities.names`: Communities and crime, UCI Machine Learning Repository
  (dataset 183, https://doi.org/10.24432/C53W3X), CC BY 4.0.

The two Carroll et al. files are derived from data distributed with the R packages `catdata`
and `refitME` under the GNU GPL-2, and are redistributed under the same licence (the MIT licence
of this repository does not apply to them).
