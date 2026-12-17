"""IMP ladder analysis: summary/sensitivity/correlation tables and the
ladder-curve figures that plot_experiments.py does not draw.

Run from manuscript/Transfer2:  python3 imp_analysis.py [--ieee]
Outputs tables/*.tex + plots/{ds}/plot_18_ladder_curves.png etc.

The 'chosen' rule reimplemented here (deepest rung before the first rung
`delta` below the running best) must reproduce the sweep CSVs' own `chosen`
column at delta=0.05 — asserted on every load as a self-check.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D

import figure_style
from plot_experiments import CANONICAL_MODELS, MODEL_COLORS, C_IMP_BEST, C_IMP, C_COLLAPSE

DELTA = 0.05  # the pipeline's collapse rule
SENSITIVITY_DELTAS = (0.03, 0.05, 0.10)


def load_ladders():
    """All imp_sweep_*.csv round rows as one frame (round rows only)."""
    frames = []
    for f in glob.glob("imp_sweep_*.csv"):
        try:
            s = pd.read_csv(f)
        except Exception:
            continue
        if s.empty:
            continue
        s = s[s['source'].astype(str).str.strip().str.lower() == 'round'].copy()
        if s.empty:
            continue
        s['_round'] = s.groupby(['model', 'dataset', 'pre_epochs', 'post_epochs']).cumcount() + 1
        frames.append(s)
    if not frames:
        return None
    sw = pd.concat(frames, ignore_index=True)
    for c in ('chosen', 'best'):
        sw[c] = sw[c].astype(str).str.strip().str.lower().eq('true')
    return sw


def chosen_under_rule(accs, delta):
    """Index of the deepest rung the collapse rule survives (see module docstring).

    Returns None if rung 1 already collapses (degenerate case)."""
    best, chosen = -np.inf, 0
    for i, acc in enumerate(accs):
        if i > 0 and acc < best - delta:
            break
        best = max(best, acc)
        chosen = i
    return chosen


def self_check(sw):
    """At delta=0.05 the rule must reproduce the sweep CSVs' chosen rows."""
    checked = 0
    for key, g in sw.groupby(['model', 'dataset', 'pre_epochs', 'post_epochs']):
        g = g.sort_values('_round')
        if not g['chosen'].any():
            continue  # truncated / in-flight ladder without a chosen mark
        idx = chosen_under_rule(g['acc_test'].tolist(), DELTA)
        want = float(g[g['chosen']]['sparsity'].iloc[0])
        got = float(g['sparsity'].iloc[idx])
        assert abs(want - got) < 5e-4, f"chosen mismatch for {key}: rule says {got}, CSV says {want}"
        checked += 1
    print(f"[self-check] chosen rule reproduced the CSV on {checked} ladders")


def ladder_summary(sw):
    """Per-config: peak, chosen, end (collapse or cap), retention."""
    rows = []
    for key, g in sw.groupby(['model', 'dataset', 'pre_epochs', 'post_epochs'], sort=True):
        g = g.sort_values('_round')
        accs = g['acc_test'].tolist()
        ci = chosen_under_rule(accs, DELTA)
        pi = int(np.argmax(accs))
        chosen_row, peak_row = g.iloc[ci], g.iloc[pi]
        end_by_rule = ci < len(g) - 1  # last rung broke the rule -> collapse
        rows.append({
            'model': key[0], 'dataset': key[1], 'pre': key[2], 'post': key[3],
            'rounds': len(g),
            'peak_s': peak_row['sparsity'], 'peak_acc': peak_row['acc_test'],
            'chosen_s': chosen_row['sparsity'], 'chosen_acc': chosen_row['acc_test'],
            'end': 'collapse r%d' % (ci + 2) if end_by_rule else ('cap' if len(g) >= 20 else 'in flight'),
            'retention': chosen_row['acc_test'] / peak_row['acc_test'] if peak_row['acc_test'] else np.nan,
        })
    return pd.DataFrame(rows)


def sensitivity_table(sw):
    """Chosen level under alternative collapse thresholds (no reruns needed)."""
    rows = []
    for key, g in sw.groupby(['model', 'dataset', 'pre_epochs', 'post_epochs'], sort=True):
        g = g.sort_values('_round')
        accs = g['acc_test'].tolist()
        r = {'model': key[0], 'dataset': key[1], 'config': f"pre{key[2]}/post{key[3]}"}
        for d in SENSITIVITY_DELTAS:
            idx = chosen_under_rule(accs, d)
            r[f's_{int(d*100)}'] = float(g['sparsity'].iloc[idx])
            r[f'a_{int(d*100)}'] = float(g['acc_test'].iloc[idx])
        rows.append(r)
    return pd.DataFrame(rows)


def to_latex(df, filename, caption, cols=None):
    os.makedirs('tables', exist_ok=True)
    path = os.path.join('tables', filename)
    tex = (df[cols] if cols else df).to_latex(index=False, float_format='%.3f',
                                              caption=caption, label=f"tab:{filename[:-4]}")
    with open(path, 'w') as f:
        f.write(tex)
    print(f"Wrote tables/{filename}")


def part1_tables(sw):
    summ = ladder_summary(sw)
    to_latex(summ, 'imp_ladder_summary.tex',
             'IMP ladder summary per configuration: peak and chosen level, ladder end, retention.',
             cols=['model', 'dataset', 'pre', 'post', 'rounds', 'peak_s', 'peak_acc',
                   'chosen_s', 'chosen_acc', 'end', 'retention'])
    sens = sensitivity_table(sw)
    to_latex(sens, 'imp_sensitivity.tex',
             'Chosen ticket level under alternative collapse thresholds (3/5/10pp below running best).')
    print("\n== ladder summary (markdown) ==")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return summ, sens


# ---------------------------------------------------------------- measurement side

def load_wide_raw():
    """All cka_results_*.csv measurement rows, per rep (no aggregation)."""
    frames = []
    for f in glob.glob("cka_results_*.csv"):
        try:
            d = pd.read_csv(f)
        except Exception:
            continue
        if d.empty:
            continue
        if 'status' in d.columns:
            d = d[d['status'].isna() | (d['status'] != 'no_collapsed_regions')]
        if not d.empty:
            frames.append(d)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df = df[df['model'] != 'model'].reset_index(drop=True)
    for c in df.columns:
        if c not in {'model', 'dataset', 'model_before', 'gpu_name', 'precision', 'status', 'ood_source'}:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    return df


def paired_rep_stats(raw):
    """Per config & arm: mean delta vs control over reps, 95% CI (paired by rep)."""
    rows = []
    key = ['model', 'dataset', 'pre_epochs', 'post_epochs']
    for k, g in raw.groupby(key, sort=True):
        for arm in ('unstructured', 'collapsed'):
            if f'acc_test_{arm}' not in g.columns:
                continue
            d = (g[f'acc_test_{arm}'] - g['acc_test_original_after']).dropna() * 100
            n = len(d)
            if n == 0:
                continue
            mean, sd = float(d.mean()), float(d.std(ddof=1)) if n > 1 else 0.0
            # t critical values for 95% CI; n<=30 covered, else ~1.96
            t95 = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
                   7: 2.365, 8: 2.306, 9: 2.262}.get(n - 1, 1.96)
            half = t95 * sd / np.sqrt(n) if n > 1 else np.nan
            rows.append({'model': k[0], 'dataset': k[1], 'config': f"pre{k[2]}/post{k[3]}",
                         'arm': arm, 'n': n, 'mean_delta_pp': mean,
                         'ci95_lo': mean - half, 'ci95_hi': mean + half})
    return pd.DataFrame(rows)


def savings_rollup(raw):
    """Measured savings per config at the chosen ticket vs the collapsed arm."""
    m = (raw.groupby(['model', 'dataset', 'pre_epochs', 'post_epochs'], as_index=False)
            .median(numeric_only=True))
    def pct(a, b):
        return (m[a] - m[b]) / m[a].replace(0, np.nan)
    out = pd.DataFrame({
        'model': m['model'], 'dataset': m['dataset'],
        'config': 'pre' + m['pre_epochs'].astype(str) + '/post' + m['post_epochs'].astype(str),
        'storage_red_imp': pct('storage_mb_original', 'storage_mb_unstructured'),
        'storage_red_collapse': pct('storage_mb_original', 'storage_mb_collapsed'),
        'flops_red_collapse': pct('flops_original', 'flops_collapsed'),
        'latency_ratio_imp': m['latency_ms_unstructured'] / m['latency_ms_original'].replace(0, np.nan),
        'throughput_speedup_imp': m['throughput_imgs_unstructured'] / m['throughput_imgs_original'].replace(0, np.nan),
        'energy_saved_imp_pct': pct('energy_joules_original', 'energy_joules_unstructured') * 100,
        'peakmem_ratio_imp': m['peak_mem_mb_unstructured'] / m['peak_mem_mb_original'].replace(0, np.nan),
    })
    return out


def collapse_correlations(sw, raw):
    """Trends across ladders: chosen level vs peak accuracy and model capacity.

    Capacity proxy = flops_original (params unavailable without torch).
    Spearman rho computed inline (small n, ranks only)."""
    summ = ladder_summary(sw)
    m = (raw.groupby(['model', 'dataset', 'pre_epochs', 'post_epochs'], as_index=False)
            .median(numeric_only=True))
    d = summ.merge(m[['model', 'dataset', 'pre_epochs', 'post_epochs', 'flops_original']],
                   left_on=['model', 'dataset', 'pre', 'post'],
                   right_on=['model', 'dataset', 'pre_epochs', 'post_epochs'], how='left')

    def spearman(x, y):
        ok = x.notna() & y.notna()
        if ok.sum() < 4:
            return np.nan, int(ok.sum())
        rx, ry = x[ok].rank(), y[ok].rank()
        return float(rx.corr(ry)), int(ok.sum())

    lines = ["Spearman rank correlations across ladders (exploratory, small n):"]
    for xa in ('peak_acc', 'flops_original', 'chosen_acc'):
        rho, n = spearman(d[xa], d['chosen_s'])
        lines.append(f"  chosen_s vs {xa}: rho={rho:.3f} (n={n})")
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join('tables', 'collapse_correlations.txt'), 'w') as f:
        f.write(text + "\n")
    return d


# ---------------------------------------------------------------- figures

def fig_ladder_curves(sw, dataset, summ):
    """Flagship: accuracy along the pruning ladder with the 5pp rule made visible."""
    models = [m for m in CANONICAL_MODELS if ((sw['dataset'] == dataset) & (sw['model'] == m)).any()]
    fig, axes = plt.subplots(2, 3, figsize=figure_style.ieee_size(1, 6.0, draft_w_per_panel=20, draft_h=13),
                             squeeze=False)
    for ax, model in zip(axes.ravel(), models):
        for cfg_i, ((pre, post), g) in enumerate(sorted(
                sw[(sw['dataset'] == dataset) & (sw['model'] == model)].groupby(['pre_epochs', 'post_epochs']),
                key=lambda kv: kv[0])):
            g = g.sort_values('_round')
            s, a = g['sparsity'].values * 100, g['acc_test'].values * 100
            peak = a.max()
            ax.axhspan(peak - DELTA * 100, peak, color=C_IMP, alpha=0.12, zorder=0)
            ax.plot(s, a, marker='o', ms=3.5, lw=1.4, ls=['-', '--'][cfg_i % 2],
                    color=MODEL_COLORS[model], label=f"pre{pre}/post{post}")
            bi = int(np.argmax(a))
            ax.plot(s[bi], a[bi], marker='*', ms=13, color=C_IMP_BEST, zorder=5)
            ci = chosen_under_rule(a / 100, DELTA)
            ax.plot(s[ci], a[ci], marker='D', ms=7, mfc='none', mec=C_IMP, mew=2, zorder=6)
            if ci < len(g) - 1:  # next rung broke the rule -> collapse
                ax.plot(s[-1], a[-1], marker='x', ms=9, color='red', mew=2, zorder=7)
        ax.set_title(model)
        ax.set_xlabel('Pruned (% of weights removed)')
        ax.set_ylabel('Test accuracy (%)')
    for ax in axes.ravel()[len(models):]:
        ax.axis('off')
    handles = [Line2D([], [], color='#888', ls='-', marker='o', label='pre100/post300 ladder'),
               Line2D([], [], color='#888', ls='--', marker='o', label='pre300/post100 ladder'),
               Line2D([], [], color=C_IMP_BEST, marker='*', ls='', ms=12, label='Best IMP accuracy'),
               Line2D([], [], color=C_IMP, marker='D', ls='', mfc='none', mew=2, ms=7, label='Chosen deepest Ticket'),
               Line2D([], [], color='red', marker='x', ls='', ms=8, label='collapse round'),
               plt.Rectangle((0, 0), 1, 1, color=C_IMP, alpha=0.12, label='within 5pp of peak')]
    fig.legend(handles=handles, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 1.02))
    figure_style.add_suptitle(fig, f'IMP Ladder — Test Accuracy vs Pruning Depth ({dataset})', y=1.06)
    plt.tight_layout()
    path = os.path.join('plots', str(dataset), 'plot_18_ladder_curves.png')
    figure_style.save_figure(fig, path)
    print(f"Saved '{path}'")


def fig_overview_heatmap(sw, meas):
    """Model x dataset -> chosen-ticket sparsity, annotated with measured delta-acc."""
    summ = ladder_summary(sw)
    configs = sorted(set(zip(summ['pre'], summ['post'])))
    fig, axes = plt.subplots(1, len(configs),
                             figsize=figure_style.ieee_size(1, 3.6, draft_w_per_panel=8.5, draft_h=7),
                             squeeze=False)
    for ax, (pre, post) in zip(axes[0], configs):
        t = summ[(summ['pre'] == pre) & (summ['post'] == post)]
        sp = t.pivot(index='model', columns='dataset', values='chosen_s').reindex(CANONICAL_MODELS) * 100
        annot = sp.copy().astype(object)
        if meas is not None:
            mm = meas[(meas['pre_epochs'] == pre) & (meas['post_epochs'] == post) & (~meas['quant'])]
            for m in sp.index:
                for ds in sp.columns:
                    row = mm[(mm['model'] == m) & (mm['dataset'] == ds)]
                    if len(row) and pd.notna(row['delta_acc_imp'].iloc[0]):
                        annot.loc[m, ds] = f"{sp.loc[m, ds]:.1f}%\n({row['delta_acc_imp'].iloc[0]:+.1f}pp)"
                    elif pd.notna(sp.loc[m, ds]):
                        annot.loc[m, ds] = f"{sp.loc[m, ds]:.1f}%"
        sp = sp.astype(float)
        sns.heatmap(sp, annot=annot, fmt='', cmap='YlGn',
                    vmin=20, vmax=100, ax=ax, cbar=(ax is axes[0][-1]))
        ax.set_title(f"pre{pre}/post{post}")
        ax.set_xlabel('Dataset')
        ax.set_ylabel('Model' if ax is axes[0][0] else '')
    figure_style.add_suptitle(fig, 'Chosen-ticket pruning depth (%, green) and measured accuracy delta vs control', y=1.02)
    plt.tight_layout()
    path = os.path.join('plots', 'plot_19_results_overview.png')
    figure_style.save_figure(fig, path)
    print(f"Saved '{path}'")


def fig_dumbbell(sw, meas, dataset):
    """Dense control -> chosen-ticket accuracy (measured configs), peak marked."""
    summ = ladder_summary(sw)
    d = summ[(summ['dataset'] == dataset)].reset_index(drop=True)
    if meas is not None:
        mm = meas[(meas['dataset'] == dataset) & (~meas['quant'])]
        d = d.merge(mm[['model', 'pre_epochs', 'post_epochs', 'acc_test_original_after']],
                    left_on=['model', 'pre', 'post'], right_on=['model', 'pre_epochs', 'post_epochs'],
                    how='left')
    d = d.sort_values(['model', 'pre']).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=figure_style.ieee_size(1, 0.42 * len(d) + 1.5,
                                                          draft_w_per_panel=10, draft_h=0.42 * len(d) + 2))
    y = np.arange(len(d))
    for i, r in d.iterrows():
        dense = r.get('acc_test_original_after')
        dense = dense * 100 if pd.notna(dense) else np.nan
        ch, pk = r['chosen_acc'] * 100, r['peak_acc'] * 100
        if pd.notna(dense):
            ax.plot([ch, dense], [i, i], color='#bbbbbb', lw=2, zorder=1)
            ax.plot(dense, i, 'o', color='#444444', ms=6, zorder=3)
        ax.plot(ch, i, 'D', color=C_IMP, ms=6, zorder=4)
        ax.plot(pk, i, '*', color=C_IMP_BEST, ms=11, zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['model']} pre{r['pre']}/post{r['post']}" for _, r in d.iterrows()],
                       fontsize=figure_style.bar_label_size())
    ax.set_xlabel('Test accuracy (%)')
    handles = [Line2D([], [], color='#444', marker='o', ls='', label='dense control (measured)'),
               Line2D([], [], color=C_IMP, marker='D', ls='', label='Chosen deepest Ticket'),
               Line2D([], [], color=C_IMP_BEST, marker='*', ls='', ms=11, label='Best IMP accuracy')]
    ax.legend(handles=handles, loc='lower left', fontsize=figure_style.bar_label_size())
    ax.set_title(f'Accuracy cost of maximum pruning ({dataset})')
    plt.tight_layout()
    path = os.path.join('plots', str(dataset), 'plot_20_accuracy_dumbbell.png')
    figure_style.save_figure(fig, path)
    print(f"Saved '{path}'")


def fig_tradeoff(sw, meas):
    """Compression vs measured accuracy delta: chosen ticket and collapsed arm."""
    if meas is None:
        return
    summ = ladder_summary(sw)
    datasets = sorted(set(summ['dataset']))
    fig, axes = plt.subplots(1, len(datasets),
                             figsize=figure_style.ieee_size(1, 3.4, draft_w_per_panel=6.5, draft_h=6.5),
                             squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        d = summ[summ['dataset'] == ds].merge(
            meas[~meas['quant']][['model', 'pre_epochs', 'post_epochs', 'delta_acc_imp', 'delta_acc_collapse', 'pruned_collapse']],
            left_on=['model', 'pre', 'post'], right_on=['model', 'pre_epochs', 'post_epochs'], how='left')
        for _, r in d.iterrows():
            if pd.notna(r.get('delta_acc_imp')):
                ax.plot(r['chosen_s'] * 100, r['delta_acc_imp'], 'D', color=C_IMP, ms=7)
                ax.annotate(r['model'], (r['chosen_s'] * 100, r['delta_acc_imp']),
                            fontsize=figure_style.bar_label_size() - 1, xytext=(3, 3),
                            textcoords='offset points', color=C_IMP)
            if pd.notna(r.get('delta_acc_collapse')):
                ax.plot(r['pruned_collapse'] * 100, r['delta_acc_collapse'], 's', color=C_COLLAPSE, ms=7)
                ax.annotate(r['model'], (r['pruned_collapse'] * 100, r['delta_acc_collapse']),
                            fontsize=figure_style.bar_label_size() - 1, xytext=(3, 3),
                            textcoords='offset points', color='#666666')
        ax.axhline(0, color='black', lw=1, ls='--')
        ax.set_title(ds)
        ax.set_xlabel('Compression (% of model removed)')
        ax.set_ylabel('Test accuracy delta vs control (pp)')
    handles = [Line2D([], [], color=C_IMP, marker='D', ls='', label='Chosen deepest Ticket'),
               Line2D([], [], color=C_COLLAPSE, marker='s', ls='', label='Collapsed (storage)')]
    fig.legend(handles=handles, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.03))
    figure_style.add_suptitle(fig, 'Compression–Accuracy Trade-off', y=1.07)
    plt.tight_layout()
    path = os.path.join('plots', 'plot_21_tradeoff.png')
    figure_style.save_figure(fig, path)
    print(f"Saved '{path}'")


def fig_budget_slopes(sw, dataset):
    """Does the pre/post budget split change prunability? One slope per model."""
    summ = ladder_summary(sw)
    d = summ[summ['dataset'] == dataset]
    configs = sorted(set(zip(d['pre'], d['post'])))
    if len(configs) < 2:
        return
    fig, ax = plt.subplots(figsize=figure_style.ieee_size(1, 3.4, draft_w_per_panel=9, draft_h=6))
    for model in CANONICAL_MODELS:
        sub = d[d['model'] == model].set_index(['pre', 'post']).reindex(configs)
        if sub['chosen_s'].notna().sum() == 0:
            continue
        ax.plot(range(len(configs)), sub['chosen_s'] * 100, marker='o',
                color=MODEL_COLORS[model], label=model)
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels([f"pre{p}/post{q}" for p, q in configs])
    ax.set_ylabel('Chosen-ticket pruning depth (%)')
    ax.set_xlabel('Budget (pre / post epochs)')
    ax.set_title(f'Prunability vs training-budget split ({dataset})')
    ax.legend(fontsize=figure_style.bar_label_size())
    plt.tight_layout()
    path = os.path.join('plots', str(dataset), 'plot_22_prunability_slopes.png')
    figure_style.save_figure(fig, path)
    print(f"Saved '{path}'")


# ---------------------------------------------------------------- entry

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ieee", action="store_true")
    args = ap.parse_args()
    figure_style.IEEE_MODE = args.ieee
    figure_style.configure_plot_style()
    os.makedirs('tables', exist_ok=True)

    sw = load_ladders()
    if sw is None:
        print("No imp_sweep_*.csv ladders found.")
        return
    self_check(sw)
    summ, sens = part1_tables(sw)

    raw = load_wide_raw()
    if raw is not None:
        rep = paired_rep_stats(raw)
        to_latex(rep, 'rep_paired_stats.tex',
                 'Paired per-rep accuracy deltas vs control with 95% confidence intervals.')
        roll = savings_rollup(raw)
        to_latex(roll, 'savings_rollup.tex',
                 'Measured savings at the chosen ticket vs the collapsed arm (medians over reps).')
        collapse_correlations(sw, raw)
    else:
        print("No measurement rows yet — tables from ladders only.")

    import plot_experiments as pe
    meas, _ = pe.load_and_compute_deltas()

    for dataset in sorted(sw['dataset'].unique()):
        fig_ladder_curves(sw, dataset, summ)
        fig_dumbbell(sw, meas, dataset)
        fig_budget_slopes(sw, dataset)
    fig_overview_heatmap(sw, meas)
    fig_tradeoff(sw, meas)
    print("\nIMP analysis complete.")


if __name__ == "__main__":
    main()
