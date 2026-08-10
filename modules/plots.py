"""plots.py — plotting for the trimmed RA-ED method set (cnce, sm, ed, rnce_flow, ra_ed)."""
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from . import config as cfg

_MSTYLE = {
    'cnce':  ('CNCE',      '#d62728'),
    'sm':    ('SM',        '#222222'),
    'ed':    ('ED',        '#2ca02c'),
    'ed_local_t': ('ED+Local-t', '#756bb1'),
    'rnce':  ('RNCE(flow)', '#8c564b'),
    'ra_ed': ('RA-ED',     '#1f77b4'),
}

def _style(method_name: str, kwargs_map: dict):
    label, color, *_ = _style_full(method_name, kwargs_map)
    return label, color


def _style_full(method_name: str, kwargs_map: dict):
    kw = kwargs_map.get(method_name, {})
    mtype = kw.get('method_type', method_name)
    label, color = _MSTYLE.get(mtype, (method_name, '#888888'))
    display_label = kw.get('method_label', label)
    if display_label == method_name:
        display_label = label
    return display_label, color, '-', None


def _thin(xs: list, ys: list, max_pts: int = 150):
    n = len(xs)
    if n <= max_pts:
        return xs, ys
    idx = [round(i * (n - 1) / (max_pts - 1)) for i in range(max_pts)]
    return [xs[i] for i in idx], [ys[i] for i in idx]


def _bottom_legend(fig, handles, fontsize: int = 9):
    if not handles:
        return
    fig.legend(handles=handles, loc='lower center', ncol=min(len(handles), 5),
              fontsize=fontsize, bbox_to_anchor=(0.5, 0.0), framealpha=0.9)


def plot_exp1(results: dict, out_dir: str = '.') -> list:
    methods = results.get('_methods', cfg.METHODS_1)
    max_steps = results.get('_steps', cfg.MAX_STEPS_1)
    saved = []

    fig, ax = plt.subplots(figsize=(9, 5))
    handles = []
    for m in methods:
        r = results.get(m)
        if not r or not r.get('kl_median'):
            continue
        label, color = _style(m, cfg.METHOD_KWARGS_1)
        steps, med = _thin(r['step_evals'], r['kl_median'])
        ax.plot(steps, med, color=color, lw=1.6, label=label)
        if r.get('kl_q25') and r.get('kl_q75'):
            ax.fill_between(r['step_evals'], r['kl_q25'], r['kl_q75'], alpha=0.12, color=color)
        handles.append(Line2D([0], [0], color=color, lw=2, label=label))

    ax.set_xlabel('GD steps'); ax.set_ylabel('KL(p_d || p_theta) ↓')
    ax.set_title(f'Exp1 Gaussian Toy — D={cfg.D_1}, J={cfg.J_1}, {cfg.REPEATS_1}-seed median')
    ax.set_xlim(0, max_steps); ax.set_yscale('log', nonpositive='clip'); ax.grid(True, alpha=0.3)
    _bottom_legend(fig, handles)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    path = os.path.join(out_dir, 'exp1_all.png')
    fig.savefig(path, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f'Plot saved: {path}'); saved.append(path)

    saved.append(_write_ranking_csv(
        results, methods, out_dir, 'exp1_ranking.csv',
        value_key='kl_median', title='Exp1 — final KL (lower is better)'))
    return saved


def plot_exp2(results: dict, out_dir: str = '.') -> list:
    methods = results.get('_methods', cfg.METHODS_2)
    max_steps = results.get('_steps', cfg.MAX_STEPS_2)
    saved = []

    fig, ax = plt.subplots(figsize=(9, 5))
    handles = []
    for m in methods:
        r = results.get(m)
        if not r or not r.get('exp_theta_l2_avg'):
            continue
        label, color = _style(m, cfg.METHOD_KWARGS_2)
        steps, avg = _thin(r['step_evals'], r['exp_theta_l2_avg'])
        ax.plot(steps, avg, color=color, lw=1.6, label=label)
        handles.append(Line2D([0], [0], color=color, lw=2, label=label))

    ax.set_xlabel('GD steps'); ax.set_ylabel('||exp(theta)-exp(theta*)||_2 ↓')
    ax.set_title(f'Exp2 Ring Model — D={cfg.D_2}, J={cfg.J_2}, {cfg.REPEATS_2}-seed avg')
    ax.set_xlim(0, max_steps); ax.set_yscale('log', nonpositive='clip'); ax.grid(True, alpha=0.3)
    _bottom_legend(fig, handles)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    path = os.path.join(out_dir, 'exp2_all.png')
    fig.savefig(path, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f'Plot saved: {path}'); saved.append(path)

    saved.append(_write_ranking_csv(
        results, methods, out_dir, 'exp2_ranking.csv',
        value_key='exp_theta_l2_avg', title='Exp2 — final |exp(theta)-exp(theta*)| (lower is better)'))

    trace_path = _plot_exp2_theta_traces(results, methods, out_dir)
    if trace_path:
        saved.append(trace_path)
    return saved


def _plot_exp2_theta_traces(results: dict, methods: list, out_dir: str):
    """Per-method exp(theta) trajectory for every seed, with exp(theta*) marked."""
    with_traces = [m for m in methods
                   if results.get(m, {}).get('run_theta_traces')
                   and any(results[m]['run_theta_traces'])]
    if not with_traces:
        return None

    n = len(with_traces)
    fig, axes = plt.subplots(n, 2, figsize=(13, 2.8 * n), sharex=True, squeeze=False)
    for row, m in enumerate(with_traces):
        r = results[m]
        label, color = _style(m, cfg.METHOD_KWARGS_2)
        exp_theta_true = np.exp(r.get('theta_true', cfg.THETA_TRUE_2))
        seeds = r.get('seeds', [])

        ax_t, ax_g = axes[row][0], axes[row][1]
        for k, trace in enumerate(r['run_theta_traces']):
            if not trace:
                continue
            steps = np.arange(len(trace))
            seed_lbl = f's{seeds[k]}' if k < len(seeds) else f'run{k}'
            ax_t.plot(steps, np.exp(np.asarray(trace)), lw=0.7, alpha=0.8,
                      color=color, label=seed_lbl)
            grads = r.get('run_grad_traces', [])
            if k < len(grads) and grads[k]:
                ax_g.plot(np.arange(len(grads[k])), np.abs(np.asarray(grads[k])),
                          lw=0.5, alpha=0.6, color=color)

        ax_t.axhline(exp_theta_true, color='k', ls='--', lw=1.0,
                     label=f'exp(theta*)={exp_theta_true:g}')
        ax_t.set_ylabel('exp(theta)')
        ax_t.set_yscale('log')
        ax_t.set_title(f'{label} — exp(theta) trajectory', fontsize=10)
        ax_t.grid(True, alpha=0.3)
        ax_t.legend(fontsize=7, loc='best')

        ax_g.set_ylabel('|dL/dtheta|')
        ax_g.set_yscale('log', nonpositive='clip')
        ax_g.set_title(f'{label} — |grad| (after clip)', fontsize=10)
        ax_g.grid(True, alpha=0.3)

    axes[-1][0].set_xlabel('GD steps')
    axes[-1][1].set_xlabel('GD steps')
    fig.suptitle(f'Exp2 Ring Model — theta trajectories (theta_init={cfg.THETA_INIT_2}, '
                 f'theta*={cfg.THETA_TRUE_2})', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    path = os.path.join(out_dir, 'exp2_theta_traces.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Plot saved: {path}')
    return path


def _write_ranking_csv(results, methods, out_dir, filename, value_key, title):
    rows = []
    for m in methods:
        r = results.get(m)
        if not r:
            continue
        vals = r.get(value_key, [])
        rows.append({'method': m, 'method_type': r.get('method_type', '?'),
                    'final': float(vals[-1]) if vals else float('nan')})
    rows.sort(key=lambda x: x['final'])
    path = os.path.join(out_dir, filename)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['method', 'method_type', 'final'])
        writer.writeheader(); writer.writerows(rows)
    print(f'\n{title}')
    for rank, row in enumerate(rows, 1):
        print(f'  {rank}. {row["method"]:<14} ({row["method_type"]:<6})  {row["final"]:.6f}')
    print(f'CSV saved: {path}')
    return path


def _plot_exp3_density_samples(results: dict, methods: list, kwargs_map: dict,
                               out_dir: str, filename: str, title: str):
    n = len(methods)
    if n == 0:
        return None
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6.2), squeeze=False)
    for col, m in enumerate(methods):
        r = results.get(m, {})
        label, color = _style(m, kwargs_map)
        axis = np.asarray(r.get('density_axis', []), dtype=float)
        density = np.asarray(r.get('density_grid_mean', []), dtype=float)
        ax_d = axes[0, col]
        if axis.size and density.size:
            ax_d.imshow(
                density, origin='lower',
                extent=[axis.min(), axis.max(), axis.min(), axis.max()],
                cmap='viridis', aspect='equal',
            )
        ax_d.set_title(label)
        ax_d.set_xticks([]); ax_d.set_yticks([])

        ax_s = axes[1, col]
        runs = r.get('run_langevin_samples', [])
        nonempty_runs = [np.asarray(run, dtype=float) for run in runs if len(run)]
        samples = (
            np.concatenate(nonempty_runs, axis=0)
            if nonempty_runs else np.asarray([], dtype=float)
        )
        if len(samples) > 2_000:
            idx = np.linspace(0, len(samples) - 1, 2_000, dtype=int)
            samples = samples[idx]
        if samples.size:
            ax_s.scatter(samples[:, 0], samples[:, 1], s=3, alpha=0.45, color=color)
        ax_s.set_xlim(-4, 4); ax_s.set_ylim(-4, 4)
        ax_s.set_aspect('equal')
        ax_s.set_xticks([]); ax_s.set_yticks([])

    axes[0, 0].set_ylabel('Density')
    axes[1, 0].set_ylabel('Langevin samples')
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Plot saved: {path}')
    return path


def _plot_exp3_mse(results: dict, methods: list, kwargs_map: dict,
                   out_dir: str, filename: str, title: str, y_limits=None):
    fig, ax = plt.subplots(figsize=(9, 5))
    handles = []
    rows = []
    mean_arrays = {
        m: np.asarray([
            np.nan if value is None else value
            for value in results.get(m, {}).get('mse_log_prob_mean', [])
        ], dtype=float)
        for m in methods
    }
    positive_means = np.concatenate([
        values[np.isfinite(values) & (values > 0.0)]
        for values in mean_arrays.values() if values.size
    ]).tolist() if any(values.size for values in mean_arrays.values()) else []
    plot_floor = max(min(positive_means) * 0.25, 1e-8) if positive_means else 1e-8
    for m in methods:
        r = results.get(m, {})
        vals = r.get('mse_log_prob_mean', [])
        if not vals:
            continue
        label, color, ls, marker = _style_full(m, kwargs_map)
        mean_arr = mean_arrays[m]
        steps, mean = _thin(r['step_evals'], mean_arr.tolist())
        ax.plot(steps, mean, color=color, lw=1.8, ls=ls, marker=marker,
                markevery=max(len(steps) // 8, 1) if marker else None,
                label=label)
        if r.get('mse_log_prob_std'):
            std_arr = np.asarray([
                np.nan if value is None else value
                for value in r['mse_log_prob_std']
            ], dtype=float)
            # MSE is nonnegative, so arithmetic mean-std may cross zero early
            # in training.  Zero cannot be drawn on a log axis; clamp it to a
            # data-relative floor rather than machine epsilon, which would
            # collapse the useful y-range to ~1e-300.
            lower = np.maximum(mean_arr - std_arr, plot_floor)
            upper = mean_arr + std_arr
            ax.fill_between(
                r['step_evals'], lower, upper,
                alpha=0.12, color=color,
            )
        handles.append(Line2D([0], [0], color=color, lw=2, ls=ls,
                              marker=marker, label=label))
        rows.append({
            'method': m,
            'method_type': r.get('method_type', '?'),
            'final_mean': float(mean_arr[-1]),
            'final_std': float(r.get('final_mse_log_prob_std', float('nan'))),
        })

    ax.set_xlabel('GD steps')
    ax.set_ylabel('log-density MSE ↓')
    ax.set_title(title)
    ax.set_xlim(0, results.get('_steps', 50_001))
    ax.set_yscale('log', nonpositive='clip')
    if y_limits is not None:
        ax.set_ylim(*y_limits)
    elif positive_means:
        ax.set_ylim(bottom=plot_floor)
    ax.grid(True, alpha=0.3)
    _bottom_legend(fig, handles)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Plot saved: {path}')

    rows.sort(key=lambda x: x['final_mean'])
    csv_path = os.path.join(out_dir, filename.replace('.png', '_ranking.csv'))
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(
            f, fieldnames=['method', 'method_type', 'final_mean', 'final_std'],
        )
        writer.writeheader(); writer.writerows(rows)
    print(f'CSV saved: {csv_path}')
    return [path, csv_path]


def _plot_exp3_metric_curve(
    results: dict,
    methods: list,
    kwargs_map: dict,
    out_dir: str,
    metric: str,
    filename: str,
    title: str,
    ylabel: str,
    log_scale: bool = False,
):
    fig, ax = plt.subplots(figsize=(9, 5))
    handles, rows = [], []
    finite_positive = []
    for m in methods:
        values = np.asarray(results.get(m, {}).get(f'{metric}_mean', []), dtype=float)
        finite_positive.extend(values[np.isfinite(values) & (values > 0)].tolist())
    plot_floor = max(min(finite_positive) * 0.25, 1e-10) if finite_positive else 1e-10

    for m in methods:
        r = results.get(m, {})
        values = np.asarray(r.get(f'{metric}_mean', []), dtype=float)
        if not values.size:
            continue
        label, color, ls, marker = _style_full(m, kwargs_map)
        steps, thinned = _thin(r['step_evals'], values.tolist())
        ax.plot(
            steps, thinned, color=color, lw=1.8, ls=ls, marker=marker,
            markevery=max(len(steps) // 8, 1) if marker else None,
            label=label,
        )
        std = np.asarray(r.get(f'{metric}_std', []), dtype=float)
        if std.size == values.size:
            lower = values - std
            if log_scale:
                lower = np.maximum(lower, plot_floor)
            ax.fill_between(
                r['step_evals'], lower, values + std, alpha=0.12, color=color,
            )
        handles.append(Line2D([0], [0], color=color, lw=2, ls=ls,
                              marker=marker, label=label))
        rows.append({
            'method': m,
            'method_type': r.get('method_type', '?'),
            'final_mean': float(values[-1]),
            'final_std': float(std[-1]) if std.size else float('nan'),
        })

    ax.set_xlabel('GD steps')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlim(0, results.get('_steps', cfg.MAX_STEPS_3))
    if log_scale:
        ax.set_yscale('log', nonpositive='clip')
        if finite_positive:
            ax.set_ylim(bottom=plot_floor)
    ax.grid(True, alpha=0.3)
    _bottom_legend(fig, handles)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Plot saved: {path}')

    rows.sort(key=lambda row: row['final_mean'])
    csv_path = os.path.join(out_dir, filename.replace('.png', '_ranking.csv'))
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(
            f, fieldnames=['method', 'method_type', 'final_mean', 'final_std'],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f'CSV saved: {csv_path}')
    return [path, csv_path]


def _write_exp3_final_metrics_table(
    results: dict, datasets: list, methods: list, out_dir: str,
) -> str:
    fields = [
        'dataset', 'method', 'method_type', 'evaluation_mode',
        'log_density_mse_mean', 'log_density_mse_std',
        'logz_warning_count', 'logz_box8_minus_box6_mean',
        'outer_ring_mass_box6_mean', 'swiss_true_grid_mass_mean',
    ]

    rows = []
    for dataset in datasets:
        for method in methods:
            r = results.get(dataset, {}).get(method, {})
            if not r:
                continue
            diagnostics = r.get('run_grid_diagnostics', [])
            differences = [
                float(d['log_z_box8_minus_box6']) for d in diagnostics
                if d.get('log_z_box8_minus_box6') is not None
            ]
            rings = [
                float(d['outer_ring_mass_ratio_box6']) for d in diagnostics
                if d.get('outer_ring_mass_ratio_box6') is not None
            ]
            swiss_masses = [
                float(d['swiss_true_grid_mass']) for d in diagnostics
                if d.get('swiss_true_grid_mass') is not None
            ]
            row = {
                'dataset': dataset,
                'method': method,
                'method_type': r.get('method_type', ''),
                'evaluation_mode': (
                    'qualitative_only'
                    if str(dataset).lower() == 'checkerboard'
                    else 'heldout_log_density_mse'
                ),
                'log_density_mse_mean': r.get('final_log_density_mse', ''),
                'log_density_mse_std': r.get('final_log_density_mse_std', ''),
                'logz_warning_count': r.get('grid_logz_warning_count', ''),
                'logz_box8_minus_box6_mean': (
                    float(np.mean(differences)) if differences else ''
                ),
                'outer_ring_mass_box6_mean': (
                    float(np.mean(rings)) if rings else ''
                ),
                'swiss_true_grid_mass_mean': (
                    float(np.mean(swiss_masses)) if swiss_masses else ''
                ),
            }
            rows.append(row)

    path = os.path.join(out_dir, 'exp3_final_metrics.csv')
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'CSV saved: {path}')
    return path


def _dataset_title(dataset: str) -> str:
    names = {
        '25gaussians': '25-Gaussians',
        'checkerboard': 'Checkerboard',
        'swissroll': 'Swiss roll',
    }
    return names.get(str(dataset).lower(), str(dataset))


def _plot_exp2d_suite(results: dict, methods: list, kwargs_map: dict,
                      out_dir: str, prefix: str, repeats: int) -> list:
    datasets = results.get('_datasets')
    if not datasets:
        datasets = [results.get('_dataset', '25gaussians')]
        results = {datasets[0]: results, '_datasets': datasets}

    saved = []
    for dataset in datasets:
        ds_res = results.get(dataset, {})
        if not ds_res:
            continue
        title_name = _dataset_title(dataset)
        safe = str(dataset).lower().replace('-', '_')
        p = _plot_exp3_density_samples(
            ds_res, methods, kwargs_map, out_dir,
            f'{prefix}_{safe}_density_samples.png',
            f'{prefix.upper()} {title_name} — density and samples ({repeats} seeds)',
        )
        if p:
            saved.append(p)
        if dataset in ('25gaussians', 'swissroll'):
            saved.extend(_plot_exp3_metric_curve(
                ds_res, methods, kwargs_map, out_dir,
                'log_density_mse',
                f'{prefix}_{safe}_log_density_mse.png',
                f'{prefix.upper()} {title_name} — held-out log-density MSE '
                f'({repeats} seeds, fixed-grid Z)',
                'log-density MSE ↓',
                log_scale=True,
            ))
    return saved


def plot_exp3(results: dict, out_dir: str = '.') -> list:
    methods = results.get('_methods', cfg.METHODS_3)
    saved = _plot_exp2d_suite(
        results, methods, cfg.METHOD_KWARGS_3, out_dir,
        'exp3', cfg.REPEATS_3,
    )
    datasets = results.get('_datasets', list(cfg.DATASETS_3))
    saved.append(_write_exp3_final_metrics_table(
        results, datasets, methods, out_dir,
    ))
    return saved
def plot_r1(results: dict, out_dir: str = '.') -> str:
    methods = results.get('_methods', cfg.METHODS_R1)
    max_steps = results.get('_steps', cfg.MAX_STEPS_R1)

    stat_rows = []
    for m in methods:
        r = results.get(m)
        if not r or not r.get('fid'):
            continue
        label, color = _style(m, cfg.METHOD_KWARGS_R1)
        stat_rows.append((m, label, color, r['fid'][-1], r['is_mean'][-1], r['is_std'][-1],
                          r.get('step_evals', list(range(len(r['fid'])))), r['fid'], r['is_mean']))
    stat_rows.sort(key=lambda t: t[3])

    print(f'\nr1 — MNIST FID / IS  (steps={max_steps}, J={cfg.J_R1}, sigma={cfg.SIGMA_R1})')
    print(f'  {"Method":<14}  {"FID ↓":>9}  {"IS ↑":>8}  {"IS std":>8}')
    for m, label, color, fid, is_m, is_s, *_ in stat_rows:
        print(f'  {m:<14}  {fid:>9.2f}  {is_m:>8.3f}  {is_s:>8.3f}')

    fig, (ax_fid, ax_is) = plt.subplots(1, 2, figsize=(12, 5))
    for m, label, color, fid, is_m, is_s, step_evals, fids, is_means in stat_rows:
        ps, pf = _thin(step_evals, fids)
        ax_fid.plot(ps, pf, label=label, color=color, lw=1.6)
        ps, pi = _thin(step_evals, is_means)
        ax_is.plot(ps, pi, label=label, color=color, lw=1.6)

    ax_fid.set_xlabel('GD steps'); ax_fid.set_ylabel('FID ↓')
    ax_fid.set_title(f'MNIST FID vs steps'); ax_fid.set_xlim(0, max_steps); ax_fid.grid(True, alpha=0.3)
    ax_is.set_xlabel('GD steps'); ax_is.set_ylabel('IS ↑')
    ax_is.set_title(f'MNIST IS vs steps'); ax_is.set_xlim(0, max_steps); ax_is.grid(True, alpha=0.3)

    handles = [Line2D([0], [0], color=color, lw=2, label=label) for _, label, color, *_ in stat_rows]
    _bottom_legend(fig, handles)
    fig.suptitle(f'r1 — MNIST  |  J={cfg.J_R1}  |  sigma={cfg.SIGMA_R1}  |  lr={cfg.LR_R1:.0e}')
    fig.tight_layout(rect=[0, 0.10, 1, 0.95])
    path = os.path.join(out_dir, 'r1_mnist_comparison.png')
    fig.savefig(path, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f'Plot saved: {path}')
    return path


def plot_r2(results: dict, out_dir: str = '.') -> str:
    datasets = results.get('_datasets', cfg.UCI_DATASETS_R2)
    methods = results.get('_methods', cfg.METHODS_R2)
    max_steps = results.get('_steps', cfg.MAX_STEPS_R2)

    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(5 * n_ds, 5), squeeze=False)
    legend_by_label = {}

    print(f'\nr2 — UCI Tabular NLL  (steps={max_steps}, J={cfg.J_R2}, sigma={cfg.SIGMA_R2})')
    print(f'  {"Dataset":<12}  {"Method":<12}  {"Test NLL ↓":>12}  {"Val NLL ↓":>12}  {"Last step":>10}')

    for di, ds in enumerate(datasets):
        ax = axes[0, di]
        ds_res = results.get(ds, {})
        for m in methods:
            r = ds_res.get(m)
            if not r or not r.get('nll_test'):
                continue
            label, color = _style(m, cfg.METHOD_KWARGS_R2)
            legend_by_label.setdefault(label, Line2D([0], [0], color=color, lw=2, label=label))
            step_evals = r.get('step_evals', list(range(len(r['nll_test']))))
            ps, pn = _thin(step_evals, r['nll_test'])
            marker = 'o' if len(ps) <= 1 else None
            ax.plot(ps, pn, label=label, color=color, lw=1.6, marker=marker, ms=6)
            if r.get('nll_test_std') and len(r['nll_test_std']) == len(r['nll_test']):
                mean = np.asarray(r['nll_test'], dtype=float)
                std = np.asarray(r['nll_test_std'], dtype=float)
                ax.fill_between(
                    step_evals,
                    mean - std,
                    mean + std,
                    color=color,
                    alpha=0.12,
                    linewidth=0,
                )
            run_final = r.get('run_final_test_nll')
            if len(ps) <= 1 and run_final:
                mean = float(np.mean(run_final))
                sd = float(np.std(run_final, ddof=1)) if len(run_final) > 1 else 0.0
                ax.errorbar(
                    [ps[-1]], [mean], yerr=[sd], fmt='o', color=color,
                    capsize=4, ms=6, lw=1.4
                )

            test_nll = r.get('final_test_nll', r['nll_test'][-1])
            val_nll = r.get('final_val_nll', r['nll_val'][-1])
            last_step = step_evals[-1] if step_evals else '?'
            print(f'  {ds:<12}  {m:<12}  {test_nll:>12.3f}  {val_nll:>12.3f}  {last_step:>10}')

        ax.set_xlabel('GD steps'); ax.set_ylabel('Test NLL ↓')
        ax.set_title(ds.upper()); ax.set_xlim(0, max_steps * 1.03); ax.grid(True, alpha=0.3)

    _bottom_legend(fig, list(legend_by_label.values()))
    title = results.get(
        '_plot_title',
        f'r2 — UCI  |  J={cfg.J_R2}  sigma={cfg.SIGMA_R2}  '
        f'lr={cfg.LR_R2:.0e}',
    )
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0.10, 1, 0.93])
    path = os.path.join(out_dir, 'r2_uci_nll.png')
    fig.savefig(path, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f'Plot saved: {path}')
    return path
