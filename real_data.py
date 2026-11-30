"""STA348: in-sample Gaussian HMM of daily adjusted AAPL returns, 2010–2025.

Run from the repository root: python real_data.py --help
All reported return quantities are decimals (not percentages), unless marked otherwise.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
START, END = '2010-01-01', '2026-01-01'  # Yahoo end date is exclusive
TICKER = 'AAPL'
COLORS = {'Bull': 'tab:green', 'Bear': 'tab:red', 'Sideways': 'tab:blue'}
NEUTRAL_COLORS = ['#64748b', '#9367a8', '#d99026']


def load_prices(csv_path=None):
    """Require an adjusted close, never silently substitute a raw closing price."""
    if csv_path:
        raw = pd.read_csv(csv_path, parse_dates=['Date']).set_index('Date')
        field = next((c for c in ('Adj Close', 'Adjusted Close', 'adjusted_close') if c in raw), None)
        if field is None:
            raise ValueError('CSV must contain Date and Adj Close (adjusted prices).')
        price = raw[field]
    else:
        import yfinance as yf
        raw = yf.download(TICKER, start=START, end=END, interval='1d',
                          auto_adjust=False, progress=False, threads=False)
        if raw is None or raw.empty or 'Adj Close' not in raw.columns.get_level_values(0):
            raise RuntimeError('Yahoo download failed or adjusted prices are absent. Try --csv.')
        price = raw['Adj Close']
        if isinstance(price, pd.DataFrame):
            price = price[TICKER] if TICKER in price.columns else price.iloc[:, 0]
    price = pd.to_numeric(price, errors='coerce').rename('adjusted_close')
    price.index = pd.DatetimeIndex(price.index).tz_localize(None).normalize()
    price = price.sort_index()
    if price.index.has_duplicates:
        raise ValueError('Duplicate trading dates found.')
    price = price.loc[(price.index >= START) & (price.index < END)]
    price = price.replace([np.inf, -np.inf], np.nan).dropna()
    if len(price) < 30 or (price <= 0).any():
        raise ValueError('Insufficient or invalid adjusted closing prices.')
    if price.index[0] > pd.Timestamp('2010-01-15') or price.index[-1] < pd.Timestamp('2025-12-15'):
        warnings.warn('Price data do not cover the full requested 2010–2025 period.')
    price.index.name = 'Date'
    return price


def make_returns(price):
    return np.log(price).diff().dropna().rename('log_return')


def fit_best_hmm(x, k, restarts, max_iter, tol):
    """Fit in percentage points for numerical conditioning; retain best converged fit."""
    from hmmlearn.hmm import GaussianHMM
    from threadpoolctl import threadpool_limits
    records, candidates = [], []
    for j in range(restarts):
        rs = j  # Match simulated_data.py: random states 0, ..., restarts - 1.
        record = {'states': k, 'seed': rs, 'converged': False, 'log_likelihood': np.nan,
                  'iterations': 0, 'last_gain': np.nan, 'status': ''}
        try:
            model = GaussianHMM(n_components=k, covariance_type='diag', algorithm='viterbi',
                                n_iter=max_iter, tol=tol, random_state=rs,
                                covars_prior=0.01, covars_weight=1.0,
                                implementation='log')
            with threadpool_limits(limits=1):
                model.fit(x)
                score = float(model.score(x))
            hist = np.asarray(model.monitor_.history)
            gain = float(hist[-1] - hist[-2]) if len(hist) >= 2 else np.nan
            # hmmlearn also flags a max-iteration stop as converged; check actual gain.
            converged = bool(np.isfinite(gain) and -1e-6 <= gain < tol)
            variances = np.asarray(model.covars_).reshape(k)
            valid = (np.isfinite(score) and np.all(np.isfinite(model.means_)) and
                     np.all(np.isfinite(variances)) and np.all(variances > 1e-10) and
                     np.all(np.isfinite(model.transmat_)) and
                     np.allclose(model.transmat_.sum(axis=1), 1) and
                     np.all(np.isfinite(model.startprob_)) and np.isclose(model.startprob_.sum(), 1))
            # Change likelihood from percent-point density to decimal-return density.
            ll = score + len(x) * np.log(100)
            record.update(iterations=model.monitor_.iter, last_gain=gain,
                          log_likelihood=ll, converged=converged and valid,
                          status='converged' if converged and valid else 'not converged or invalid')
            if converged and valid:
                candidates.append((ll, rs, model))
        except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
            record['status'] = str(exc)
        records.append(record)
    if not candidates:
        return None, pd.DataFrame(records)
    return max(candidates, key=lambda item: item[0]), pd.DataFrame(records)


def label_states(means, variances, sideways_bps=5.0):
    """Explicit heuristic: directional means must lie outside ±sideways_bps.

    Sideways must have the lowest volatility; otherwise report the actual ordering
    and sign of each state without claiming classical market regimes.
    """
    order = np.argsort(means)
    low, middle, high = order
    threshold = sideways_bps / 10000
    if (means[low] < -threshold and means[high] > threshold and
            abs(means[middle]) <= threshold and variances[middle] <= min(variances[low], variances[high])):
        return {int(low): 'Bear', int(middle): 'Sideways', int(high): 'Bull'}, True
    vol_order = np.argsort(variances)
    labels = {}
    for i, v in enumerate(vol_order):
        direction = 'positive' if means[v] > threshold else 'negative' if means[v] < -threshold else 'near-zero'
        labels[int(v)] = f'{["Low", "Medium", "High"][i]} vol / {direction}'
    return labels, False


def stationary_distribution(a):
    k = len(a)
    equations = np.vstack([a.T - np.eye(k), np.ones(k)])
    target = np.r_[np.zeros(k), 1.]
    if np.linalg.matrix_rank(equations) < k:
        return np.full(k, np.nan)
    p = np.linalg.lstsq(equations, target, rcond=None)[0]
    if np.min(p) < -1e-8 or not np.allclose(p @ a, p, atol=1e-8):
        return np.full(k, np.nan)
    p = np.maximum(p, 0)
    return p / p.sum()


def expected_duration(a):
    exit_prob = 1 - np.diag(a)
    return np.divide(1., exit_prob, out=np.full(len(a), np.inf), where=exit_prob > 0)


def regime_runs(daily):
    rows = []
    boundaries = np.r_[0, np.flatnonzero(np.diff(daily.state_id.to_numpy()) != 0) + 1, len(daily)]
    for j, (lo, hi) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        group = daily.iloc[lo:hi]
        rows.append({'state_id': int(group.state_id.iloc[0]), 'regime': group.regime.iloc[0],
                     'start_date': group.index[0], 'end_date': group.index[-1],
                     'trading_days': len(group), 'start_price': group.adjusted_close.iloc[0],
                     'end_price': group.adjusted_close.iloc[-1],
                     'cumulative_return': np.expm1(group.log_return.sum()),
                     'left_censored': j == 0, 'right_censored': j == len(boundaries)-2})
    return pd.DataFrame(rows)


def summarize_regimes(daily, runs, a, initial, means, variances, labels):
    k = len(a)
    p, duration = stationary_distribution(a), expected_duration(a)
    states = daily.state_id.to_numpy()
    counts = np.zeros((k, k), dtype=int)
    np.add.at(counts, (states[:-1], states[1:]), 1)
    empirical_a = np.divide(counts, counts.sum(1, keepdims=True),
                            out=np.full((k, k), np.nan), where=counts.sum(1, keepdims=True) > 0)
    rows = []
    for i in range(k):
        r = daily.loc[daily.state_id == i, 'log_return']
        visits = runs.loc[runs.state_id == i]
        complete = visits.loc[~visits.left_censored & ~visits.right_censored]
        rows.append(dict(state_id=i, regime=labels[i], emission_mean=means[i], emission_variance=variances[i],
                         emission_std=np.sqrt(variances[i]), initial_probability=initial[i],
                         persistence=a[i, i], expected_duration=duration[i], stationary_probability=p[i],
                         empirical_mean=r.mean(), empirical_variance=r.var(ddof=1), empirical_std=r.std(ddof=1),
                         trading_days=len(r), empirical_probability=len(r)/len(daily), visits=len(visits),
                         entries=int(counts[:, i].sum()-counts[i,i]), exits=int(counts[i].sum()-counts[i,i]),
                         empirical_avg_duration=visits.trading_days.mean(), complete_visits=len(complete),
                         complete_avg_duration=complete.trading_days.mean()))
    return pd.DataFrame(rows), counts, empirical_a


def save_matrix(matrix, labels, path):
    names = [labels[i] for i in range(len(labels))]
    pd.DataFrame(matrix, index=names, columns=names).rename_axis('from_state').to_csv(path)


def make_plots(price, daily, summary, a, comparison, labels, colors, folder):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.dpi': 120, 'axes.grid': False})
    names = [labels[i] for i in range(len(labels))]
    palette = [colors[i] for i in range(len(labels))]
    handles = [Line2D([0], [0], color=c, lw=3, label=n) for n, c in zip(names, palette)]
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(folder / (name + '.png'), dpi=200, bbox_inches='tight')
        plt.close(fig)
    def time_axis(ax):
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.set_xlabel('Year')
    def temporal(title, ylabel):
        fig, ax = plt.subplots(figsize=(12, 4.5))
        ax.set(title=title, ylabel=ylabel)
        time_axis(ax)
        return fig, ax
    fig, ax = temporal('Apple adjusted closing price (2010–2025)', 'Adjusted price (USD)')
    ax.plot(price.index, price, color='#334155', lw=1)
    save(fig, '01_stock_price')
    fig, ax = temporal('Daily Apple log returns', 'Daily log return (%)')
    ax.plot(daily.index, 100*daily.log_return, lw=.5, color='#334155')
    ax.axhline(0, color='gray', lw=.6)
    save(fig, '02_daily_returns')
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(100*daily.log_return, bins=70, density=True, color='#64748b', alpha=.8)
    ax.set(title='Distribution of daily log returns', xlabel='Daily log return (%)', ylabel='Density')
    save(fig, '03_return_distribution')
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(100*daily.log_return, bins=70, density=True, color='lightgray', alpha=.55, label='Observed')
    x = np.linspace(min(100*daily.log_return.min(), 100*(summary.emission_mean-4*summary.emission_std).min()),
                    max(100*daily.log_return.max(), 100*(summary.emission_mean+4*summary.emission_std).max()), 800)
    for i, row in summary.iterrows():
        ax.plot(x, norm.pdf(x, 100*row.emission_mean, 100*row.emission_std), color=colors[i], label=labels[i], lw=2)
    ax.set(title='Estimated Gaussian emission distributions', xlabel='Daily log return (%)', ylabel='Conditional density')
    ax.legend()
    save(fig, '04_emission_distributions')
    fig, ax = temporal('Apple adjusted price by Viterbi regime', 'Adjusted price (USD)')
    # Color each price change by its destination-day return regime, including first return.
    points = np.column_stack([mdates.date2num(price.index.to_pydatetime()), price.to_numpy()])
    segments = np.stack([points[:-1], points[1:]], axis=1)
    collection = LineCollection(segments, colors=[colors[i] for i in daily.state_id], linewidths=1.6)
    ax.add_collection(collection)
    ax.autoscale_view()
    ax.legend(handles=handles, loc='upper left')
    save(fig, '05_stock_price_by_regime')
    fig, ax = temporal('Apple daily returns by Viterbi regime', 'Daily log return (%)')
    for i in labels:
        subset = daily[daily.state_id == i]
        ax.scatter(subset.index, 100*subset.log_return, s=8, alpha=.65, color=colors[i])
    ax.axhline(0, color='gray', lw=.6)
    ax.legend(handles=handles, loc='upper left')
    save(fig, '06_returns_by_regime')
    fig, ax = plt.subplots(figsize=(7, 5.5))
    heat = ax.imshow(a, vmin=0, vmax=1, cmap='viridis')
    ax.set_xticks(range(len(names)), names, rotation=25, ha='right')
    ax.set_yticks(range(len(names)), names)
    ax.set(title='Estimated transition matrix', xlabel='Next state', ylabel='Current state')
    for i in range(len(a)):
        for j in range(len(a)):
            ax.text(j, i, f'{a[i,j]:.3f}', ha='center', va='center', color='white' if a[i,j]>.55 else 'black')
    fig.colorbar(heat, ax=ax, label='Probability')
    save(fig, '07_transition_matrix')
    def paired(theory, observed, title, ylabel, name):
        fig, ax = plt.subplots(figsize=(8, 4.8))
        positions = np.arange(len(names))
        t = summary[theory].to_numpy(dtype=float)
        e = summary[observed].to_numpy(dtype=float)
        ax.bar(positions-.19, np.where(np.isfinite(t), t, 0), .36, color=palette, label='Model-implied')
        ax.bar(positions+.19, np.where(np.isfinite(e), e, 0), .36, color=palette, alpha=.45, hatch='//', label='Viterbi empirical')
        for offset, values in [(-.19,t),(.19,e)]:
            for j, value in enumerate(values):
                if not np.isfinite(value): ax.text(j+offset, 0, '∞' if np.isinf(value) else 'N/A', ha='center', va='bottom')
        ax.set_xticks(positions, names, rotation=15, ha='right')
        ax.set(title=title, ylabel=ylabel)
        ax.legend()
        save(fig, name)
    paired('expected_duration', 'empirical_avg_duration', 'Expected and observed regime durations', 'Trading days', '08_regime_durations')
    paired('stationary_probability', 'empirical_probability', 'Stationary and observed regime proportions', 'Proportion', '09_stationary_distribution')
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(comparison.states, comparison.AIC, 'o-', label='AIC')
    ax.plot(comparison.states, comparison.BIC, 's-', label='BIC')
    ax.set_xticks(comparison.states)
    ax.set(title='Gaussian HMM model comparison (lower is better)', xlabel='Number of hidden states', ylabel='Information criterion')
    ax.legend()
    save(fig, '10_aic_bic_comparison')
    fig, ax = temporal('Viterbi decoded regime sequence', 'Regime')
    ax.step(daily.index, daily.state_id, where='post', linewidth=.7, color='#334155')
    ax.set_yticks(range(len(names)), names)
    save(fig, '11_predicted_states')



def compare_simulation(path, summary, a, labels, folder, prefix=''):
    """Optional comparison using explicit simulation parameters in decimal units."""
    sim = path if isinstance(path, dict) else json.loads(Path(path).read_text())
    names = sim['labels']
    if len(names) != 3 or len(set(names)) != 3:
        raise ValueError('Simulation JSON must specify three unique labels.')
    sa = np.asarray(sim['transition_matrix'], float)
    sm = np.asarray(sim['emission_means'], float)
    sv = np.asarray(sim['emission_variances'], float)
    if (sa.shape != (3,3) or sm.shape != (3,) or sv.shape != (3,) or
            not np.all(np.isfinite(sa)) or not np.all(np.isfinite(sm)) or
            not np.all(np.isfinite(sv)) or (sa < 0).any() or (sv <= 0).any() or
            not np.allclose(sa.sum(axis=1), 1)):
        raise ValueError('Invalid simulation transition/emission parameters.')
    real_names = [labels[i] for i in range(3)]
    # Match named regimes only when both models support identical names; otherwise
    # compare descriptive ranks, explicitly not claiming equivalent regimes.
    if set(names) == set(real_names):
        si = [names.index(n) for n in real_names]
        ri = list(range(3))
        method = 'matching labels'
    else:
        si = np.argsort(sm).tolist()
        ri = np.argsort(summary.emission_mean.to_numpy()).tolist()
        method = 'ascending emission-mean rank (not semantic equivalence)'
    sp, sd = stationary_distribution(sa), expected_duration(sa)
    rows = []
    for s, r in zip(si, ri):
        row = {'alignment': method, 'simulation_regime': names[s], 'real_regime': labels[r]}
        for key, sim_val, real_val in [
            ('emission_mean', sm[s], summary.emission_mean.iloc[r]),
            ('emission_variance', sv[s], summary.emission_variance.iloc[r]),
            ('expected_duration', sd[s], summary.expected_duration.iloc[r]),
            ('stationary_probability', sp[s], summary.stationary_probability.iloc[r])]:
            row.update({f'simulation_{key}': sim_val, f'real_{key}': real_val,
                        f'difference_{key}': real_val-sim_val})
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder/(prefix+'simulation_comparison.csv'), index=False)
    aligned_names = {j: labels[r] for j,r in enumerate(ri)}
    save_matrix(sa[np.ix_(si,si)], aligned_names, folder/(prefix+'simulation_transition_aligned.csv'))
    save_matrix(a[np.ix_(ri,ri)], aligned_names, folder/(prefix+'real_transition_aligned.csv'))
    save_matrix(a[np.ix_(ri,ri)]-sa[np.ix_(si,si)], aligned_names, folder/(prefix+'transition_difference.csv'))
    return method


def compare_repository_simulation(summary, a, labels, results, figures, root=ROOT):
    """Read actual simulation CSVs written by save_results.py; never re-run on import."""
    source = root / 'results'
    paths = [source/'parameter_results.csv', source/'true_transition_matrix.csv',
             source/'estimated_transition_matrix.csv']
    if not all(p.exists() for p in paths):
        return 'Simulation CSVs absent; run simulated_data.py first or supply --simulation-json.'
    params = pd.read_csv(paths[0])
    names = params.state.tolist()
    matrices = []
    methods = []
    for kind, path in zip(('true', 'estimated'), paths[1:]):
        sim = dict(labels=names, transition_matrix=np.loadtxt(path, delimiter=',').tolist(),
                   emission_means=params[f'{kind}_mean'].tolist(),
                   emission_variances=params[f'{kind}_variance'].tolist())
        method = compare_simulation(sim, summary, a, labels, results, prefix=kind+'_')
        methods.append(method)
        matrix = pd.read_csv(results/(kind+'_simulation_transition_aligned.csv'), index_col=0)
        matrices.append(matrix)
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)
    # In mean-rank alignment the real order is identical for both comparisons.
    real = pd.read_csv(results/'true_real_transition_aligned.csv', index_col=0)
    for ax, matrix, title in zip(axes, matrices+[real], ['Simulation: true', 'Simulation: fitted', 'AAPL: fitted']):
        im = ax.imshow(matrix.to_numpy(), cmap='viridis', vmin=0, vmax=1)
        ax.set_title(title)
        ax.set_xticks(range(3), matrix.columns, rotation=30, ha='right')
        ax.set_yticks(range(3), matrix.index)
        ax.set_xlabel('Next state')
        for i in range(3):
            for j in range(3):
                v = matrix.iloc[i,j]
                ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='black' if v>.6 else 'white')
    axes[0].set_ylabel('Current state')
    fig.colorbar(im, ax=axes, label='Probability')
    fig.suptitle('Transition matrices: '+methods[0])
    fig.savefig(figures/'12_simulation_transition_comparison.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    return 'Simulation true and fitted comparisons saved; alignment: '+ '; '.join(methods)


def event_analysis(daily):
    # Descriptive windows, chosen before fitting; these are not event-study estimates.
    windows = [
        ('2011 market turbulence', '2011-07-01', '2011-10-31'),
        ('2018 fourth-quarter selloff', '2018-10-01', '2018-12-31'),
        ('COVID-19 market shock', '2020-02-19', '2020-04-30'),
        ('2020 recovery window', '2020-05-01', '2020-12-31'),
        ('2022 tightening / equity drawdown window', '2022-01-01', '2022-12-31'),
        ('2024 calendar year', '2024-01-01', '2024-12-31'),
    ]
    rows = []
    for name, start, end in windows:
        sub = daily.loc[start:end]
        if sub.empty:
            continue
        for regime in daily.regime.unique():
            match = sub[sub.regime == regime]
            rows.append(dict(window=name, start=start, end=end, regime=regime,
                             window_days=len(sub), regime_days=len(match),
                             regime_share=len(match)/len(sub),
                             window_cumulative_return=np.expm1(sub.log_return.sum()),
                             regime_mean_return=match.log_return.mean()))
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, help='Offline CSV with Date and Adj Close')
    # Default training settings match simulated_data.py.
    parser.add_argument('--restarts', type=int, default=10, help='Number of initializations per model (seeds 0 to restarts-1)')
    parser.add_argument('--max-iter', type=int, default=500, help='Maximum Baum-Welch iterations per fit')
    parser.add_argument('--tol', type=float, default=0.1, help='Absolute log-likelihood improvement threshold')
    parser.add_argument('--sideways-bps', type=float, default=5.0)
    parser.add_argument('--output-root', type=Path, default=ROOT)
    parser.add_argument('--simulation-json', type=Path, help='Optional simulation parameter file; see README')
    args = parser.parse_args(argv)
    if args.restarts < 2 or args.max_iter < 2 or args.tol <= 0 or args.sideways_bps < 0:
        parser.error('Use at least two restarts/iterations, positive tol and nonnegative sideways threshold.')
    figures = args.output_root/'figures'/'real'
    results = args.output_root/'results'/'real'
    figures.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    price = load_prices(args.csv)
    returns = make_returns(price)
    price.to_csv(results/'adjusted_prices.csv')
    pd.DataFrame([dict(observations=len(returns), mean=returns.mean(), variance=returns.var(ddof=1),
                       std=returns.std(ddof=1), min=returns.min(), max=returns.max(),
                       skewness=returns.skew(), excess_kurtosis=returns.kurt())]).to_csv(results/'descriptive_statistics.csv', index=False)
    x = 100 * returns.to_numpy().reshape(-1, 1)
    fits, diagnostics, criteria = {}, [], []
    for k in (2, 3, 4):
        best, diag = fit_best_hmm(x, k, args.restarts, args.max_iter, args.tol)
        diagnostics.append(diag)
        pd.concat(diagnostics, ignore_index=True).to_csv(results/'fit_diagnostics.csv', index=False)
        if best is None:
            raise RuntimeError(f'No converged {k}-state model. See fit_diagnostics.csv; increase --max-iter or --restarts.')
        ll, seed, model = best
        fits[k] = model
        # k-1 initial probabilities + k(k-1) transitions + k means + k variances.
        n_parameters = k*k + 2*k - 1
        criteria.append(dict(states=k, log_likelihood=ll, parameters=n_parameters,
                             AIC=2*n_parameters-2*ll, BIC=n_parameters*np.log(len(x))-2*ll,
                             selected_seed=seed, converged_restarts=int(diag.converged.sum()),
                             total_restarts=args.restarts))
        print(f'{k} states: {int(diag.converged.sum())}/{args.restarts} converged; best log likelihood {ll:.3f}', flush=True)
    comparison = pd.DataFrame(criteria)
    comparison.to_csv(results/'model_comparison.csv', index=False)
    model = fits[3]
    means = model.means_.reshape(3)/100
    variances = np.asarray(model.covars_).reshape(3)/10000
    a = np.asarray(model.transmat_)
    initial = np.asarray(model.startprob_)
    labels, conventional = label_states(means, variances, args.sideways_bps)
    colors = {i: COLORS[labels[i]] for i in labels} if conventional else {i: NEUTRAL_COLORS[j] for j,i in enumerate(np.argsort(variances))}
    states = model.predict(x)
    daily = pd.concat([price, returns], axis=1).loc[returns.index].copy()
    daily['state_id'] = states
    daily['regime'] = [labels[i] for i in states]
    # Smoothed posterior probabilities are in-sample, not forecasts.
    posterior = model.predict_proba(x)
    for i in range(3):
        daily[f'posterior_state_{i}'] = posterior[:,i]
    daily.to_csv(results/'daily_regimes.csv')
    runs = regime_runs(daily)
    runs.to_csv(results/'regime_visits.csv', index=False)
    summary, counts, empirical_a = summarize_regimes(daily, runs, a, initial, means, variances, labels)
    summary.to_csv(results/'regime_statistics.csv', index=False)
    save_matrix(a, labels, results/'transition_matrix.csv')
    save_matrix(counts, labels, results/'transition_counts.csv')
    save_matrix(empirical_a, labels, results/'empirical_transition_matrix.csv')
    event_analysis(daily).to_csv(results/'event_windows.csv', index=False)
    make_plots(price, daily, summary, a, comparison, labels, colors, figures)
    sim_note = 'Simulation comparison not performed: pass --simulation-json with actual parameters.'
    if args.simulation_json:
        sim_note = 'Simulation comparison alignment: ' + compare_simulation(args.simulation_json, summary, a, labels, results)
    else:
        sim_note = compare_repository_simulation(summary, a, labels, results, figures)
    metadata = dict(ticker=TICKER, requested_start=START, requested_end_exclusive=END,
                    first_price_date=str(price.index[0].date()), last_price_date=str(price.index[-1].date()),
                    observations=len(returns), source=str(args.csv) if args.csv else 'Yahoo Finance adjusted close',
                    restarts=args.restarts, initialization_seeds=list(range(args.restarts)),
                    max_iter=args.max_iter, tol=args.tol,
                    covariance_type="diag", covars_prior=0.01, covars_weight=1.0,
                    implementation="log", algorithm="viterbi", observation_scale=100.0,
                    sideways_bps=args.sideways_bps, conventional_labels_supported=conventional,
                    labels=labels, stationary_unique=bool(np.isfinite(summary.stationary_probability).all()),
                    most_persistent_regime=labels[int(np.argmax(np.diag(a)))],
                    total_regime_changes=int(counts.sum()-np.trace(counts)),
                    preferred_AIC_states=int(comparison.loc[comparison.AIC.idxmin(), 'states']),
                    preferred_BIC_states=int(comparison.loc[comparison.BIC.idxmin(), 'states']),
                    simulation_comparison=sim_note)
    (results/'run_metadata.json').write_text(json.dumps(metadata, indent=2))
    text = [f'{TICKER} Gaussian HMM: {price.index[0].date()} to {price.index[-1].date()}',
            f'{len(returns)} daily log returns; all reported return units are decimals.',
            f'Conventional directional labels supported by heuristic: {conventional}.',
            f'Most persistent: {metadata["most_persistent_regime"]}.',
            f'Model selection: AIC favors {metadata["preferred_AIC_states"]} states; BIC favors {metadata["preferred_BIC_states"]} states.',
            'Three states retained for the specified project analysis regardless of model selection.',
            f'Unique stationary distribution: {metadata["stationary_unique"]}.',
            'Regime visits include boundary-censored runs; complete-run averages also exported.',
            'Event windows are descriptive only; no causal attribution or external event verification is performed by this script.',
            'Viterbi states and posterior probabilities are full-sample inferences, not trading forecasts.',
            'Ground-truth states unavailable: accuracy and confusion matrix are not applicable.', sim_note, '',
            summary.to_string(index=False), '', comparison.to_string(index=False)]
    (results/'summary.txt').write_text('\n'.join(text)+'\n')
    print('\n'.join(text[:12]))
    print(f'Plots: {figures}\nResults: {results}')


if __name__ == '__main__':
    main()
