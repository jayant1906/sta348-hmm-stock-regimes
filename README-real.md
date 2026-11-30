# Real data: AAPL Gaussian HMM (STA348)

Copy `real_data.py`, `requirements-real.txt` and optionally the test file into the repository root. The original repository has an empty real_data.py; replace that placeholder only. Existing simulation scripts and output files are preserved. Based on simulated_data.py, plot_results.py and save_results.py on main (8ffb3b224e51e332449aae9cac4ed7f170d7c890).

```bash
python -m pip install -r requirements-real.txt
python real_data.py
python -m unittest test_real_data.py
```

To reproduce with saved data rather than making another Yahoo request:

```bash
python real_data.py --csv results/real/adjusted_prices.csv
```

Default sample: January 2010 through December 2025 inclusive; end date is exclusive in yfinance. The first adjusted price has no within-sample return. Only log returns are used to fit the model; percentage-point scaling improves numerical conditioning, and all exported means, variances and likelihoods are converted back to decimal-return units. Prices are adjusted, not historical unadjusted trade prices.

Twenty seeded fits per model (2, 3 and 4 states), EM max 1,000 iterations, tolerance 0.0001. A run is accepted only with finite valid parameters and last likelihood increment between -1e-6 and tolerance. Increase iterations if no fit converges. Log-likelihood is calculated by `model.score`, AIC = 2p - 2LL and BIC = p log(n) - 2LL, p = k² + 2k - 1. Viterbi uses `model.predict`. All results are in-sample, not predictive backtests. The estimated initial distribution is based on one sequence and should not be overinterpreted.

Directional labeling is a documented heuristic: the low/high means must be outside ±5 basis points per day, and the middle mean must be within that interval and have the lowest emission variance. Otherwise the labels describe volatility rank and mean direction, with neutral colors. Override via `--sideways-bps`; do not interpret the threshold as a formal statistical test or conventional 20% market definition. Gaussian emissions and time-homogeneous transitions are modeling assumptions.

## Output files

`figures/real/`: 11 numbered PNGs (12 with existing simulation results), including price by regime, returns by regime, Gaussian distributions, transition heatmap, duration and stationary-versus-empirical comparisons, AIC/BIC.

`results/real/`: adjusted prices, descriptive statistics, fit diagnostics, model comparison, daily decoded states and posterior probabilities, regime visits with boundary flags, regime statistics, transition matrices and transition counts (including self-transitions), selected event windows, run metadata, and text summary. Empirical variance uses ddof=1, whereas emission variance is a fitted parameter. Expected duration is in trading observations, not calendar days. Complete-only and all-run empirical durations are both exported. If the stationary distribution is not unique it is reported as unavailable. If missing trading observations create gaps, the next observed return spans the gap; no missing price is fabricated. Event windows are illustrative, not causal findings; verify actual historical events separately for the report.

## Compare to simulation

By default the script reads `results/parameter_results.csv`, `results/true_transition_matrix.csv` and `results/estimated_transition_matrix.csv` directly from the repository. It compares both true and estimated simulation parameters and generates a three-panel transition matrix figure. If the files are missing, run `python simulated_data.py` first. Optionally override with a JSON file using the structure below; these example values are the actual simulation inputs on main. Means and variances must be in decimal daily-log-return units, and matrix rows and columns must use the provided label order.

```json
{
  "labels": ["Bear", "Sideways", "Bull"],
  "transition_matrix": [[0.92, 0.04, 0.04], [0.03, 0.94, 0.03], [0.02, 0.03, 0.95]],
  "emission_means": [-0.005, 0.0, 0.005],
  "emission_variances": [0.0001, 0.000004, 0.000025]
}
```

```bash
python real_data.py --simulation-json path/to/actual_simulation_parameters.json
```

This exports aligned matrices, differences, emission comparisons, durations and stationary probabilities. It matches exact labels where supported; otherwise it compares mean ranks explicitly without claiming financial equivalence. No ground-truth real-state confusion matrix or accuracy is generated. The example JSON represents simulation assumptions, not real AAPL estimates.

## Current validation limits

The development runtime lacks hmmlearn and yfinance, and cannot reach Yahoo Finance or clone GitHub. Numerical helpers and plotting are tested using controlled artificial inputs; a real AAPL fit and full end-to-end integration must be verified in an internet-enabled environment with dependencies installed.
