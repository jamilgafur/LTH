import argparse
import pandas as pd
import glob
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

import figure_style

# Canonical architectures expected in the benchmark suite
CANONICAL_MODELS = ['ConvNeXt', 'InceptionNet', 'MobileNet', 'RegNetX_400MF', 'VGG16', 'XceptionNet']

# One model -> one color in every figure; one arm -> one semantic color in every figure.
MODEL_COLORS = dict(zip(CANONICAL_MODELS, sns.color_palette('tab10', len(CANONICAL_MODELS))))
C_IMP_BEST, C_IMP, C_COLLAPSE = '#e8a33d', '#2f9e44', '#9aa0a6'
_ARM_EXACT = {
    'flops_reduction_imp_hw_pct': '#8bc34a',    # IMP variants: light/dark green
    'flops_reduction_imp_theo_pct': '#2f9e44',
}

def arm_color(col):
    """Semantic arm color so e.g. Collapsed looks identical in every figure."""
    if col in _ARM_EXACT:
        return _ARM_EXACT[col]
    c = str(col).lower()
    if 'collapse' in c:
        return C_COLLAPSE
    if 'imp' in c or 'unstructured' in c:
        return C_IMP_BEST if 'best' in c else C_IMP
    return '#999999'

def load_and_compute_deltas():
    """Reads CSVs, skips empty files, and computes hardware-normalized deltas."""
    csv_files = glob.glob("cka_results_*.csv")
    if not csv_files:
        print("No CSV files found.")
        return None, []
    
    df_list = []
    for f in csv_files:
        if os.path.getsize(f) == 0:
            print(f"Skipping empty file (0 bytes): {f}")
            continue
        
        try:
            temp_df = pd.read_csv(f)
            if not temp_df.empty:
                # Properly detect fp16 from 'precision' column (new main.py) or filename (legacy)
                if 'precision' in temp_df.columns:
                    temp_df['quant'] = (
                        temp_df['precision']
                        .astype(str).str.strip().str.lower()
                        .isin(['fp16', 'quant', 'true', '1'])
                    )
                elif 'quant' in temp_df.columns:
                    temp_df['quant'] = (
                        temp_df['quant']
                        .astype(str).str.strip().str.lower()
                        .isin(['fp16', 'quant', 'true', '1'])
                    )
                else:
                    temp_df['quant'] = '_quant' in os.path.basename(f)
                df_list.append(temp_df)
        except pd.errors.EmptyDataError:
            print(f"Skipping unparsable/empty CSV data: {f}")
            
    if not df_list:
        print("No valid data found in any of the CSV files.")
        return None, []
        
    df = pd.concat(df_list, ignore_index=True)
    df = df[df['model'] != 'model'].reset_index(drop=True)

    # Drop status-only placeholder rows ('no_collapsed_regions')
    if 'status' in df.columns:
        df = df[df['status'].isna() | (df['status'] != 'no_collapsed_regions')].reset_index(drop=True)

    if df.empty:
        print("No measured rows yet — only verdict placeholders (ladders still training).")
        return None, []

    # Convert numeric columns (excluding string metadata columns so 'precision' is preserved)
    str_cols = {'model', 'dataset', 'model_before', 'gpu_name', 'quant', 'precision', 'status', 'ood_source'}
    num_cols = [col for col in df.columns if col not in str_cols]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Median over rerun reps: per-GPU median drops single polluted power samples, then median across GPUs
    g6 = ['dataset', 'quant', 'pre_epochs', 'post_epochs', 'model', 'gpu_name']
    # per-rep derived values first, so bars can carry std-over-reps error bars
    raw = _add_derived(df.copy())
    df = (df.groupby(g6, as_index=False).median(numeric_only=True)
            .groupby(g6[:-1], as_index=False).median(numeric_only=True))

    df['pre_epochs'] = df['pre_epochs'].astype(int)
    df['post_epochs'] = df['post_epochs'].astype(int)
    df = _add_derived(df)

    err = raw.groupby(g6[:-1], as_index=False).std(numeric_only=True)
    err = err.rename(columns={c: c + '_err' for c in err.columns if c not in g6[:-1]})
    df = df.merge(err, on=g6[:-1], how='left')
    return _finish(df)

def _add_derived(df):
    """Per-row derived metrics (computed pre-aggregation for std error bars too)."""
    # 1. Accuracy Deltas (percentage points; using TEST accuracy everywhere)
    df['delta_acc_imp'] = (df['acc_test_unstructured'] - df['acc_test_original_after']) * 100.0
    df['delta_acc_collapse'] = (df['acc_test_collapsed'] - df['acc_test_original_after']) * 100.0
    
    # 2. Energy Savings: Prefer compute-saturated J/img (zero DataLoader overhead) when available,
    #    falling back to eval-window energy_joules_*
    has_sat = (
        'j_per_img_saturated_original' in df.columns
        and df['j_per_img_saturated_original'].notna().any()
    )
    if has_sat:
        orig_e = df['j_per_img_saturated_original'].replace(0, np.nan)
        imp_e = df['j_per_img_saturated_unstructured']
        col_e = df['j_per_img_saturated_collapsed']
    else:
        orig_e = df['energy_joules_original'].replace(0, np.nan)
        imp_e = df['energy_joules_unstructured']
        col_e = df['energy_joules_collapsed']

    df['energy_saved_imp'] = orig_e - imp_e
    df['energy_saved_collapse'] = orig_e - col_e
    df['energy_saved_imp_pct'] = ((orig_e - imp_e) / orig_e) * 100.0
    df['energy_saved_collapse_pct'] = ((orig_e - col_e) / orig_e) * 100.0
    
    # 3. Adversarial Deltas (percentage points)
    df['delta_fgsm_imp'] = (df['adv_acc_FGSM_unstructured'] - df['adv_acc_FGSM_original']) * 100.0
    df['delta_fgsm_collapse'] = (df['adv_acc_FGSM_collapsed'] - df['adv_acc_FGSM_original']) * 100.0
    df['delta_pgd_imp'] = (df['adv_acc_PGD_unstructured'] - df['adv_acc_PGD_original']) * 100.0
    df['delta_pgd_collapse'] = (df['adv_acc_PGD_collapsed'] - df['adv_acc_PGD_original']) * 100.0

    # 4. FLOPs Reduction: Separate Actual Measured Hardware FLOPs vs Theoretical Parameter Sparsity
    if 'flops_original' in df.columns:
        safe_original_flops = df['flops_original'].replace(0, np.nan)
        # Theoretical non-zero parameter sparsity (what main.py stored in flops_unstructured)
        df['flops_reduction_imp_theo_pct'] = (df['flops_original'] - df['flops_unstructured']) / safe_original_flops
        # Actual measured dense-tensor hardware FLOPs for IMP (0% reduction on standard GPUs)
        if 'flops_unstructured_measured' in df.columns:
            df['flops_reduction_imp_hw_pct'] = (df['flops_original'] - df['flops_unstructured_measured']) / safe_original_flops
        else:
            df['flops_reduction_imp_hw_pct'] = 0.0
        # Keep flops_reduction_imp_pct as theoretical for scatter plot back-compat
        df['flops_reduction_imp_pct'] = df['flops_reduction_imp_theo_pct']
        # Actual measured hardware FLOPs for Collapsed (true structural reduction)
        df['flops_reduction_collapse_pct'] = (df['flops_original'] - df['flops_collapsed']) / safe_original_flops
        df['pruned_imp'] = df['flops_reduction_imp_theo_pct']

    # 5. Storage footprint reduction
    if 'storage_mb_original' in df.columns:
        safe_orig_storage = df['storage_mb_original'].replace(0, np.nan)
        df['pruned_collapse'] = (df['storage_mb_original'] - df['storage_mb_collapsed']) / safe_orig_storage
        for m in ['unstructured', 'collapsed']:
            df[f'storage_reduction_{m}_pct'] = (df['storage_mb_original'] - df[f'storage_mb_{m}']) / safe_orig_storage

    # 6. Efficiency ratios vs original (for speed/memory plots)
    for m in ['unstructured', 'collapsed']:
        df[f'latency_ratio_{m}'] = df[f'latency_ms_{m}'] / df['latency_ms_original'].replace(0, np.nan)
        df[f'throughput_speedup_{m}'] = df[f'throughput_imgs_{m}'] / df['throughput_imgs_original'].replace(0, np.nan)
        df[f'peakmem_ratio_{m}'] = df[f'peak_mem_mb_{m}'] / df['peak_mem_mb_original'].replace(0, np.nan)
        df[f'featmap_ratio_{m}'] = df[f'feature_maps_mb_{m}'] / df['feature_maps_mb_original'].replace(0, np.nan)

    return df

def _finish(df):
    # IMP ticket bookkeeping from the sweep CSVs: plot_13 shows the chosen ticket
    # (and the best-accuracy level) even before that config's measurement rows land.
    sw = _imp_sweep_sparsity()
    if sw is not None:
        df = df.merge(sw, on=['model', 'dataset', 'pre_epochs', 'post_epochs'], how='outer')
        if 'quant' in df.columns:
            df['quant'] = df['quant'].fillna(False).astype(bool)
        if 'pruned_imp' not in df.columns:
            df['pruned_imp'] = np.nan
        # chosen = deepest surviving level (the measured arm); stale rows without a
        # sweep CSV fall back to their measured sparsity, which was their ticket.
        df['pruned_imp'] = df['sweep_chosen_sparsity'].fillna(df['pruned_imp'])
        df['pruned_imp_best'] = df['sweep_best_sparsity'].fillna(df['pruned_imp'])

    all_models = sorted(list(set(df['model'].dropna().unique()).union(CANONICAL_MODELS)))
    return df, all_models

def _imp_sweep_sparsity():
    """Chosen and best ticket sparsity per config from imp_sweep_*.csv, if any exist."""
    frames = []
    for f in glob.glob("imp_sweep_*.csv"):
        try:
            s = pd.read_csv(f)
        except Exception:
            continue
        if not s.empty:
            frames.append(s)
    if not frames:
        return None
    sw = pd.concat(frames, ignore_index=True)
    for c in ('chosen', 'best'):
        sw[c] = sw[c].astype(str).str.strip().str.lower().eq('true')
    key = ['model', 'dataset', 'pre_epochs', 'post_epochs']
    # shortcut: legacy rows can carry stale chosen/best alongside a true-IMP run's
    # rows in the same file; prefer source='round', upgrade when _merge_long_csv
    # demotes replaced rows instead, then drop the sort
    sw['_round'] = sw['source'].astype(str).str.strip().str.lower().eq('round')
    ch = (sw[sw['chosen']].sort_values('_round', ascending=False)[key + ['sparsity']]
          .rename(columns={'sparsity': 'sweep_chosen_sparsity'}).drop_duplicates(key))
    be = (sw[sw['best']].sort_values('_round', ascending=False)[key + ['sparsity']]
          .rename(columns={'sparsity': 'sweep_best_sparsity'}).drop_duplicates(key))
    return ch.merge(be, on=key, how='outer')

def highlight_missing_models(ax, all_models, missing_models):
    """Draws red indicators and colors x-tick labels red for models completely missing data."""
    for idx, model in enumerate(all_models):
        if model in missing_models:
            ax.axvspan(idx - 0.38, idx + 0.38, color='red', alpha=0.12, zorder=0)
            # mid-axes height: y=0 collides with the rotated x-tick label
            ax.text(idx, 0.5, "MISSING", transform=ax.get_xaxis_transform(), color='red',
                    fontsize=figure_style.bar_label_size(), fontweight='bold',
                    ha='center', va='center', rotation=90, zorder=3)

    plt.draw()
    for tick, model in zip(ax.get_xticklabels(), all_models):
        if model in missing_models:
            tick.set_color('red')
            tick.set_fontweight('bold')
        else:
            tick.set_color('black')

def draw_uni_bars(ax, df_fp32, df_quant, all_models, columns, labels, panel_title,
                  zero_line=False, legend=False, df_annotations=None, anno_fmt="{val:.2f}"):
    """Draws both universes' grouped bars on ONE axes: fp32 = solid, fp16 = hatched/alpha."""
    from matplotlib.patches import Patch
    rf = df_fp32.set_index('model').reindex(all_models)
    rq = df_quant.set_index('model').reindex(all_models)

    m, n = len(columns), len(all_models)
    x = np.arange(n)
    span = 0.84
    bw = span / (2 * m)
    colors = [arm_color(c) for c in columns]

    for i, col in enumerate(columns):
        for u, d in enumerate([rf, rq]):
            pos = x + (2 * i + u - (2 * m - 1) / 2) * bw
            yerr = np.nan_to_num(d[col + '_err'].values, nan=0.0) if col + '_err' in d.columns else None
            kw = dict(yerr=yerr, capsize=1.5, error_kw=dict(lw=0.7, ecolor='#333333', zorder=3)) if yerr is not None else {}
            if u == 0:
                ax.bar(pos, d[col].values, width=bw, color=colors[i], edgecolor='black', linewidth=0.6, **kw)
            else:
                ax.bar(pos, d[col].values, width=bw, color=colors[i], alpha=0.55,
                       hatch='///', edgecolor='#444444', linewidth=0.4, **kw)

    # Only draw a red MISSING span when BOTH fp32 and fp16 are missing for a model (e.g., MobileNet).
    # If a model has fp32 data but lacks fp16 (e.g., VGG16 before --quant rerun), do not put a red bar through it.
    half = span / 2
    miss_both = set()
    
    for idx, model in enumerate(all_models):
        # Check if all columns are NaN for this model in each universe
        missing_fp32 = rf.loc[model, columns].isna().all() if model in rf.index else True
        missing_quant = rq.loc[model, columns].isna().all() if model in rq.index else True
        
        if missing_fp32 and missing_quant:
            miss_both.add(model)
            ax.axvspan(idx - half, idx + half, color='red', alpha=0.12, zorder=0)
            ax.text(idx, 0.5, 'MISSING', transform=ax.get_xaxis_transform(), color='red',
                    fontsize=figure_style.bar_label_size(), fontweight='bold',
                    ha='center', va='center', rotation=90, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(all_models, rotation=0, fontsize=figure_style.bar_label_size())
    plt.draw()
    for tick, model in zip(ax.get_xticklabels(), all_models):
        if model in miss_both:
            tick.set_color('red')
            tick.set_fontweight('bold')

    if zero_line:
        ax.axhline(0, color='black', linewidth=1.2, linestyle='--')
    pad_shared_ylim(ax)

    if df_annotations is not None:
        # Annotate fp32 bars only: fp16 values are near-duplicates and adjacent labels collide.
        # Filter to BarContainers: yerr adds ErrorbarContainers to ax.containers too.
        from matplotlib.container import BarContainer
        bar_containers = [c for c in ax.containers if isinstance(c, BarContainer)]
        fp32_rects = [rect for i, container in enumerate(bar_containers) if i % 2 == 0
                      for rect in container]
        anno_vals = pd.concat([rf[a] for a in df_annotations], axis=1).values.flatten('F')
        for p, val in zip(fp32_rects, anno_vals):
            height = p.get_height()
            if pd.isna(val) or pd.isna(height):
                continue
            xytext = (0, 5) if height >= 0 else (0, -15)
            ax.annotate(anno_fmt.format(val=val),
                        (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom' if height >= 0 else 'top',
                        xytext=xytext, textcoords='offset points',
                        fontsize=figure_style.bar_label_size(), fontweight='bold', color='#222222')

    if legend:
        handles = [Patch(facecolor=colors[i], edgecolor='black', label=labels[i]) for i in range(m)]
        handles += [Patch(facecolor='white', edgecolor='black', label='fp32 (control, solid)'),
                    Patch(facecolor='white', edgecolor='#444444', hatch='///', alpha=0.55,
                          label='fp16 (quant, hatched)')]
        ax.legend(handles=handles, title='Modification / Universe',
                  bbox_to_anchor=(1.02, 1), loc='upper left')

    ax.set_title(panel_title)
    ax.set_xlabel('Model')
    return rf, rq

def draw_bar_panel(ax, df, all_models, columns, labels, panel_title, zero_line=False, legend=False):
    """Draws one universe's grouped bars into ax; returns the reindexed df for later annotation."""
    df_reindexed = df.set_index('model').reindex(all_models)
    missing_models = set(df_reindexed[df_reindexed[columns].isna().all(axis=1)].index)

    df_plot = df_reindexed[columns]
    df_plot.columns = labels
    df_plot.plot(kind='bar', ax=ax, width=0.7, color=[arm_color(c) for c in columns], legend=legend)

    # std-over-reps error bars (pandas' bar plot can't draw them)
    m = len(columns)
    for i, col in enumerate(columns):
        if col + '_err' not in df_reindexed.columns:
            continue
        xs = np.arange(len(df_reindexed)) + (i - (m - 1) / 2) * (0.7 / m)
        ye = np.nan_to_num(df_reindexed[col + '_err'].values.astype(float), nan=0.0)
        ax.errorbar(xs, df_reindexed[col].values.astype(float), yerr=ye, fmt='none',
                    ecolor='#333333', capsize=2, lw=0.8, zorder=3)

    if zero_line:
        ax.axhline(0, color='black', linewidth=1.2, linestyle='--')

    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=figure_style.bar_label_size())
    ax.set_title(panel_title)
    ax.set_xlabel('Model')
    highlight_missing_models(ax, all_models, missing_models)
    return df_reindexed

def annotate_bars(ax, df_anno, anno_fmt):
    """Writes raw values on bars; container order must match df column order."""
    from matplotlib.container import BarContainer
    rects = [rect for container in ax.containers if isinstance(container, BarContainer)
             for rect in container]
    anno_vals = df_anno.values.flatten('F')
    for p, val in zip(rects, anno_vals):
        height = p.get_height()
        if pd.isna(val) or pd.isna(height) or height == 0:
            continue
        xytext = (0, 5) if height >= 0 else (0, -15)
        ax.annotate(anno_fmt.format(val=val),
                    (p.get_x() + p.get_width() / 2., height),
                    ha='center', va='bottom' if height >= 0 else 'top',
                    xytext=xytext, textcoords='offset points',
                    fontsize=figure_style.bar_label_size(), fontweight='bold', color='#222222')

def pad_shared_ylim(ax):
    """Pads the shared y-axis so bar annotations fit."""
    ymin, ymax = ax.get_ylim()
    yrange = (ymax - ymin) if (ymax - ymin) > 0 else 1.0
    ax.set_ylim(ymin - (yrange * 0.15) if ymin < 0 else 0, ymax + (yrange * 0.20))

def draw_uni_panels(axes_row, df_fp32, df_quant, all_models, panels, ylabels, legend):
    """Draws one config's band of grouped-bar panels (fp32 solid + fp16 hatched)."""
    for r, (row_title, cols, labels, anno_cols, anno_fmt, zero_line) in enumerate(panels):
        ax = axes_row[r]
        draw_uni_bars(ax, df_fp32, df_quant, all_models, cols, labels, row_title,
                      zero_line=zero_line, legend=legend, df_annotations=anno_cols, anno_fmt=anno_fmt)
        ax.set_ylabel(ylabels[r])

def draw_xy_panel(ax, df_fp32, df_quant, methods, panel_title, xlabel, ylabel, legend,
                  x100=False, diagonal=False, hzero=False, vzero=False):
    """One scatter panel: color = method; filled = fp32, open = fp16."""
    from matplotlib.lines import Line2D
    colors = [arm_color(l) for l, _, _ in methods]

    for d, filled in [(df_fp32, True), (df_quant, False)]:
        for (label, xcol, ycol), color in zip(methods, colors):
            pts = d[['model', xcol, ycol]].dropna()
            if pts.empty:
                continue
            x = pts[xcol] * 100 if x100 else pts[xcol]
            if filled:
                ax.scatter(x, pts[ycol], alpha=0.85, s=70, color=color)
            else:
                ax.scatter(x, pts[ycol], s=70, facecolors='none', edgecolors=color, linewidths=1.5)
    for (label, xcol, ycol), color in zip(methods, colors):
        pts = df_fp32[['model', xcol, ycol]].dropna()
        x = pts[xcol] * 100 if x100 else pts[xcol]
        for xi, yi, mdl in zip(x, pts[ycol], pts['model']):
            ax.annotate(mdl, (xi, yi), textcoords='offset points', xytext=(4, 4),
                        fontsize=figure_style.bar_label_size())

    if diagonal:
        ax.plot([0, 1.05], [0, 1.05], ls='--', color='black', lw=1)
    if hzero:
        ax.axhline(0, color='black', lw=1.2, ls='--')
    if vzero:
        ax.axvline(0, color='black', lw=1.2, ls='--')
    if legend:
        handles = [Line2D([], [], marker='o', color='w', markerfacecolor=c, markersize=9, label=l)
                   for (l, _, _), c in zip(methods, colors)]
        handles += [Line2D([], [], marker='o', color='w', markerfacecolor='#888888', markersize=9, label='fp32 (control, filled)'),
                    Line2D([], [], marker='o', color='w', markerfacecolor='white', markeredgecolor='#888888',
                           markeredgewidth=1.5, markersize=9, label='fp16 (quant, open)')]
        ax.legend(handles=handles, title='Modification / Universe', bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.set_title(panel_title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

# FIXED: Use TEST accuracy columns for PTQ penalty
ACC_METHODS = [
    ('IMP (Unstructured)', 'acc_test_unstructured'),
    ('Collapsed', 'acc_test_collapsed'),
]

def draw_ptq_panel(ax, df_fp32, df_quant, all_models, title, legend):
    """Grouped bars: fp16 minus fp32 test accuracy (percentage points) per model and method."""
    labels = [m[0] for m in ACC_METHODS]
    pen = pd.DataFrame({label: (df_quant.set_index('model')[col] - df_fp32.set_index('model')[col]) * 100
                        for label, col in ACC_METHODS})
    pen.index.name = 'model'
    dr = draw_bar_panel(ax, pen.reset_index(), all_models, labels, labels,
                        title, zero_line=True, legend=legend)
    pad_shared_ylim(ax)
    annotate_bars(ax, dr[labels], "{val:+.2f}")
    ax.set_ylabel('PTQ Test Accuracy Penalty (pp)\n(Negative = fp16 conversion hurt accuracy)\n$\\Delta = \\mathrm{Acc}_{\\mathrm{fp16}} - \\mathrm{Acc}_{\\mathrm{fp32}}$')
    if legend:
        ax.legend(title='Modification Type', bbox_to_anchor=(1.02, 1), loc='upper left')

def plot_budget_transfer(df, all_models, dataset, filename):
    """Accuracy delta of the collapsed arm across (pre, post) budgets; solid = fp32, dashed = fp16."""
    from matplotlib.lines import Line2D
    d = df[df['dataset'] == dataset]
    configs = sorted(set(zip(d['pre_epochs'], d['post_epochs'])))
    xlabels = [f"pre{p}/post{q}" for p, q in configs]

    fig, ax = plt.subplots(figsize=figure_style.ieee_size(1, 3.2, draft_w_per_panel=10, draft_h=7))
    colors = MODEL_COLORS
    handles = []
    for model in all_models:
        color = colors[model]
        plotted = False
        for dd, ls in [(d[~d['quant']], '-'), (d[d['quant']], '--')]:
            sub = dd[dd['model'] == model].set_index(['pre_epochs', 'post_epochs']).reindex(configs)
            if sub['delta_acc_collapse'].notna().sum() == 0:
                continue
            ax.plot(range(len(configs)), sub['delta_acc_collapse'], marker='o', ls=ls,
                    color=color, alpha=0.9 if ls == '-' else 0.7)
            plotted = True
        if plotted:
            handles.append(Line2D([], [], ls='-', color=color, marker='o', label=model))
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(xlabels)
    ax.axhline(0, color='black', linewidth=1.2, linestyle='--')
    handles += [Line2D([], [], ls='-', color='black', label='fp32 (control, solid)'),
                Line2D([], [], ls='--', color='black', alpha=0.7, label='fp16 (quant, dashed)')]
    ax.legend(handles=handles, title='Model / Universe', bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.set_ylabel('Test Accuracy Delta (pp, Collapsed vs Control)')
    ax.set_xlabel('Budget (pre / post epochs)')
    ax.set_title(f'Budget Transfer — How pre/post split affects collapse accuracy\n({dataset})')
    plt.tight_layout()
    figure_style.save_figure(fig, filename)
    print(f"Saved '{filename}'")

def plot_cka_heatmap(df, filename):
    """Global CKA heatmaps: rows = IMP/Collapsed, cols = fp32/fp16; cells = dataset x config."""
    fig, axes = plt.subplots(2, 2, figsize=figure_style.ieee_size(1, 4.8, draft_w_per_panel=16, draft_h=12),
                             squeeze=False)

    pivots, vals = {}, []
    for r, (mname, col) in enumerate([('IMP (Unstructured)', 'cka_unstructured'), ('Collapsed', 'cka_collapsed')]):
        for c, (univ, dd) in enumerate([('fp32 (control)', df[~df['quant']]), ('fp16 (quant)', df[df['quant']])]):
            t = dd.copy()
            t['config'] = 'pre' + t['pre_epochs'].astype(str) + '/post' + t['post_epochs'].astype(str)
            piv = t.pivot_table(index='dataset', columns='config', values=col, aggfunc='mean')
            pivots[(r, c, mname, univ)] = piv
            vals.append(piv.values.ravel())

    valid_vals = [v[~np.isnan(v)] for v in vals if v.size > 0 and not np.all(np.isnan(v))]
    if not valid_vals:
        plt.close()
        return
    allv = np.concatenate(valid_vals)
    vmin, vmax = allv.min(), allv.max()
    for (r, c, mname, univ), piv in pivots.items():
        if piv.empty:
            continue
        sns.heatmap(piv, annot=True, fmt='.3f', cmap='viridis', vmin=vmin, vmax=vmax,
                    ax=axes[r][c], cbar=(c == 1))
        axes[r][c].set_title(f"{mname} — {univ}")
        axes[r][c].set_ylabel('Dataset' if c == 0 else '')
        axes[r][c].set_xlabel('Config' if r == 1 else '')
    figure_style.add_suptitle(fig, 'CKA to Original (mean over models)')
    plt.tight_layout()
    figure_style.save_figure(fig, filename)
    print(f"Saved '{filename}'")

def draw_pruning_panel(ax, df_fp32, all_models, title, legend):
    """Fraction of the original model removed per arm (removed dead Structural column).
    IMP shows its chosen ticket (deepest survivor) and its best-accuracy level."""
    cols = ['pruned_imp_best', 'pruned_imp', 'pruned_collapse']
    labels = ['Best IMP accuracy', 'Chosen deepest Ticket', 'Collapsed (Storage Reduction)']
    dr = draw_bar_panel(ax, df_fp32, all_models, cols, labels, title, legend=legend)
    pad_shared_ylim(ax)
    annotate_bars(ax, dr[cols], "{val:.1%}")
    ax.set_ylabel('Fraction of Original Model Pruned\n(Higher = More Removed)')
    if legend:
        ax.legend(title='Modification Type', bbox_to_anchor=(1.02, 1), loc='upper left')

# Config columns of the per-dataset figures: one compact panel per pre/post budget.
CONFIG_ROWS = [(100, 300), (300, 100)]

def stacked(dataset, config_data, n_panels, draw_row, filename, title=None):
    """One figure per (dataset, plot type): configs as COLUMNS (small multiples),
    n_panels panel rows, shared y per panel row and one y-axis label per row.

    draw_row(axes_band, df_fp32, df_quant, pre, post, legend) draws one config's panels.
    """
    rows = CONFIG_ROWS + sorted(set(config_data) - set(CONFIG_ROWS))
    fig, axes = plt.subplots(n_panels, len(rows),
                             figsize=figure_style.ieee_size(len(rows), 2.9 * n_panels,
                                                            draft_w_per_panel=7.8, draft_h=5.4 * n_panels),
                             squeeze=False, sharey='row')
    for c, (pre, post) in enumerate(rows):
        band = [axes[r][c] for r in range(n_panels)]
        data = config_data.get((pre, post))
        if data is None:
            for ax in band:
                ax.text(0.5, 0.5, f'pre{pre}/post{post} — not measured yet',
                        ha='center', va='center', transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
        else:
            draw_row(band, data[0], data[1], pre, post, c == 0)
        if c > 0:  # one y-axis label per panel row (draw_row sets it on every column)
            for ax in band:
                ax.tick_params(labelleft=False)
                ax.set_ylabel('')
    if title:
        figure_style.add_suptitle(fig, title, y=1.0)
    plt.tight_layout()
    figure_style.save_figure(fig, filename)
    print(f"Saved '{filename}'")

CONTROL_TEST_ACCURACY_400 = {
    'CIFAR-10': {'ConvNeXt': 74.44, 'InceptionNet': 84.52, 'MobileNet': 81.89, 
                 'RegNetX_400MF': 75.77, 'VGG16': 93.07, 'XceptionNet': 88.05},
    'CIFAR-100': {'ConvNeXt': 42.25, 'InceptionNet': 40.06, 'MobileNet': 44.58,
                  'RegNetX_400MF': 37.58, 'VGG16': 63.07, 'XceptionNet': 46.24},
    'tinyimagenet': {'ConvNeXt': 42.96, 'InceptionNet': 46.39, 'MobileNet': 43.05,
                    'RegNetX_400MF': 38.11, 'VGG16': 46.50, 'XceptionNet': 48.79}
}

def apply_control_table(df_fp32, df_quant, dataset, pre, post, all_models):
    """Overrides Control test accuracy with table values for 400-epoch budgets
    and recomputes the delta columns so bar heights match the annotations."""
    table = CONTROL_TEST_ACCURACY_400.get(dataset)
    if not table or pre + post != 400:
        return
    for model in all_models:
        if model in table:
            table_val = table[model] / 100.0
            df_fp32.loc[df_fp32['model'] == model, 'acc_test_original_after'] = table_val
            df_quant.loc[df_quant['model'] == model, 'acc_test_original_after'] = table_val
    for d_sub in (df_fp32, df_quant):
        d_sub['delta_acc_imp'] = (d_sub['acc_test_unstructured'] - d_sub['acc_test_original_after']) * 100.0
        d_sub['delta_acc_collapse'] = (d_sub['acc_test_collapsed'] - d_sub['acc_test_original_after']) * 100.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ieee", action="store_true",
                    help="IEEE production mode: Times 8pt, 600dpi PNG + vector PDF")
    args = ap.parse_args()
    figure_style.IEEE_MODE = args.ieee
    figure_style.configure_plot_style()

    df, all_models = load_and_compute_deltas()
    if df is None:
        return

    for dataset in sorted(df['dataset'].unique()):
        outdir = os.path.join('plots', str(dataset))
        os.makedirs(outdir, exist_ok=True)
        print(f"\n--- Generating stacked plots for {dataset} -> {outdir}/ ---")

        config_data = {}
        for (pre, post), g in df[df['dataset'] == dataset].groupby(['pre_epochs', 'post_epochs']):
            df_fp32 = g[~g['quant']].copy()
            df_quant = g[g['quant']].copy()
            apply_control_table(df_fp32, df_quant, dataset, int(pre), int(post), all_models)
            config_data[(int(pre), int(post))] = (df_fp32, df_quant)

        def suffix(pre, post):
            return f"\n({dataset} | Pre: {pre}, Post: {post})"

        def fname(name):
            return os.path.join(outdir, f"{name}.png")

        has_flops = 'flops_original' in df.columns
        has_storage = 'storage_mb_original' in df.columns

        # Plot 1: Change in Task Accuracy (TEST accuracy)
        def draw_plot_1(band, df_fp32, df_quant, pre, post, legend):
            draw_uni_panels(band, df_fp32, df_quant, all_models,
                panels=[(f'Test Accuracy Delta (Compared to Control){suffix(pre, post)}',
                         ['delta_acc_imp', 'delta_acc_collapse'],
                         ['IMP (Unstructured)', 'Collapsed'],
                         ['acc_test_unstructured', 'acc_test_collapsed'], "{val:.1%}", True)],
                ylabels=['Test Accuracy Delta (pp)\n(Higher is Better)\n' + r'$\Delta = \mathrm{Acc}_{\mathrm{Mod}} - \mathrm{Acc}_{\mathrm{Control}}$'],
                legend=legend)
        stacked(dataset, config_data, 1, draw_plot_1, fname('plot_1_delta_accuracy'))

        # Plot 2: Normalized Energy Savings (%)
        def draw_plot_2(band, df_fp32, df_quant, pre, post, legend):
            draw_uni_panels(band, df_fp32, df_quant, all_models,
                panels=[(f'Relative Energy Savings (% Reduced from Baseline){suffix(pre, post)}',
                         ['energy_saved_imp_pct', 'energy_saved_collapse_pct'],
                         ['IMP (Unstructured)', 'Collapsed'],
                         ['energy_saved_imp_pct', 'energy_saved_collapse_pct'], "{val:+.1f}%", True)],
                ylabels=['Energy Saved (%)\n(Higher is Better)\n' + r'$\Delta = \frac{E_{\mathrm{Orig}} - E_{\mathrm{Mod}}}{E_{\mathrm{Orig}}} \times 100$'],
                legend=legend)
        stacked(dataset, config_data, 1, draw_plot_2, fname('plot_2_energy_savings'))

        # Plot 3: CKA Scores
        def draw_plot_3(band, df_fp32, df_quant, pre, post, legend):
            draw_uni_panels(band, df_fp32, df_quant, all_models,
                panels=[(f'Representational Similarity (CKA) to Original{suffix(pre, post)}',
                         ['cka_unstructured', 'cka_collapsed'],
                         ['IMP (Unstructured)', 'Collapsed'],
                         ['cka_unstructured', 'cka_collapsed'], "{val:.3f}", False)],
                ylabels=['CKA Score\n(Higher = More Similar to Original)\n' + r'$\mathrm{CKA}(X, Y) \in [0, 1]$'],
                legend=legend)
        stacked(dataset, config_data, 1, draw_plot_3, fname('plot_3_cka_scores'))

        # Plot 4: Adversarial Robustness
        adv_ylabel = 'Accuracy Delta under Attack (pp)\n(Higher is Better)\n' + r'$\Delta = \mathrm{AdvAcc}_{\mathrm{Mod}} - \mathrm{AdvAcc}_{\mathrm{Orig}}$'
        def draw_plot_4(band, df_fp32, df_quant, pre, post, legend):
            draw_uni_panels(band, df_fp32, df_quant, all_models,
                panels=[
                    (f'FGSM{suffix(pre, post)}', ['delta_fgsm_imp', 'delta_fgsm_collapse'],
                     ['IMP (Unstructured)', 'Collapsed'],
                     ['adv_acc_FGSM_unstructured', 'adv_acc_FGSM_collapsed'], "{val:.1%}", True),
                    (f'PGD{suffix(pre, post)}', ['delta_pgd_imp', 'delta_pgd_collapse'],
                     ['IMP (Unstructured)', 'Collapsed'],
                     ['adv_acc_PGD_unstructured', 'adv_acc_PGD_collapsed'], "{val:.1%}", True),
                ],
                ylabels=[adv_ylabel, adv_ylabel], legend=legend)
        stacked(dataset, config_data, 2, draw_plot_4, fname('plot_4_delta_adversarial'),
                title=f'Change in Adversarial Robustness')

        # Plot 5: FLOPs Reduction — Shows Actual Hardware Executed FLOPs vs Theoretical Sparsity
        if has_flops:
            def draw_plot_5(band, df_fp32, df_quant, pre, post, legend):
                draw_uni_panels(band, df_fp32, df_quant, all_models,
                    panels=[(f'FLOPs Reduction: Hardware Executed vs. Theoretical{suffix(pre, post)}',
                             ['flops_reduction_imp_hw_pct', 'flops_reduction_imp_theo_pct', 'flops_reduction_collapse_pct'],
                             ['IMP (Measured Hardware FLOPs)', 'IMP (Theoretical Param Sparsity)', 'Collapsed (Measured Hardware FLOPs)'],
                             ['flops_reduction_imp_hw_pct', 'flops_reduction_imp_theo_pct', 'flops_reduction_collapse_pct'], "{val:.1%}", True)],
                    ylabels=['FLOPs Reduction (fraction)\n(Higher = More Compressed)\n' + r'$\Delta = \frac{\mathrm{FLOPs}_{\mathrm{Orig}} - \mathrm{FLOPs}_{\mathrm{Mod}}}{\mathrm{FLOPs}_{\mathrm{Orig}}}$'],
                    legend=legend)
            stacked(dataset, config_data, 1, draw_plot_5, fname('plot_5_flops_reduction'))

        # Plot 6: Pareto frontier — TEST accuracy vs FLOPs reduction
        if has_flops:
            def draw_plot_6(band, df_fp32, df_quant, pre, post, legend):
                draw_xy_panel(band[0], df_fp32, df_quant,
                    methods=[('IMP (Unstructured)', 'flops_reduction_imp_pct', 'acc_test_unstructured'),
                             ('Collapsed', 'flops_reduction_collapse_pct', 'acc_test_collapsed')],
                    panel_title=f'Test Accuracy vs Compression (Pareto){suffix(pre, post)}',
                    xlabel='FLOPs Reduction (%)', ylabel='Test Accuracy (Higher is Better)',
                    legend=legend, x100=True)
            stacked(dataset, config_data, 1, draw_plot_6, fname('plot_6_pareto_accuracy_flops'))

        # Plot 7: Absolute TEST accuracy vs original (y = x reference)
        def draw_plot_7(band, df_fp32, df_quant, pre, post, legend):
            draw_xy_panel(band[0], df_fp32, df_quant,
                methods=[('IMP (Unstructured)', 'acc_test_original_after', 'acc_test_unstructured'),
                         ('Collapsed', 'acc_test_original_after', 'acc_test_collapsed')],
                panel_title=f'Absolute Test Accuracy vs Original{suffix(pre, post)}',
                xlabel='Original Test Accuracy (after fine-tune)', ylabel='Pruned-Model Test Accuracy',
                legend=legend, diagonal=True)
        stacked(dataset, config_data, 1, draw_plot_7, fname('plot_7_absolute_accuracy'))

        # Plot 8: Latency & Throughput speedups
        def draw_plot_8(band, df_fp32, df_quant, pre, post, legend):
            draw_uni_panels(band, df_fp32, df_quant, all_models,
                panels=[
                    (f'Latency (ratio to original){suffix(pre, post)}',
                     ['latency_ratio_unstructured', 'latency_ratio_collapsed'],
                     ['IMP (Unstructured)', 'Collapsed'],
                     ['latency_ratio_unstructured', 'latency_ratio_collapsed'], "{val:.2f}x", False),
                    (f'Throughput (speedup vs original){suffix(pre, post)}',
                     ['throughput_speedup_unstructured', 'throughput_speedup_collapsed'],
                     ['IMP (Unstructured)', 'Collapsed'],
                     ['throughput_speedup_unstructured', 'throughput_speedup_collapsed'], "{val:.2f}x", False),
                ],
                ylabels=[
                    'Latency Ratio (Lower = Faster)\n' + r'$\mathrm{Ratio} = \frac{\mathrm{Latency}_{\mathrm{Mod}}}{\mathrm{Latency}_{\mathrm{Orig}}}$',
                    'Throughput Speedup (Higher = Faster)\n' + r'$\mathrm{Speedup} = \frac{\mathrm{IPS}_{\mathrm{Mod}}}{\mathrm{IPS}_{\mathrm{Orig}}}$'
                ],
                legend=legend)
        stacked(dataset, config_data, 2, draw_plot_8, fname('plot_8_latency_throughput'),
                title=f'Measured Speed: Latency & Throughput')

        # Plot 9: Memory (peak & activation) ratios
        def draw_plot_9(band, df_fp32, df_quant, pre, post, legend):
            draw_uni_panels(band, df_fp32, df_quant, all_models,
                panels=[
                    (f'Peak GPU memory (ratio to original){suffix(pre, post)}',
                     ['peakmem_ratio_unstructured', 'peakmem_ratio_collapsed'],
                     ['IMP (Unstructured)', 'Collapsed'],
                     ['peakmem_ratio_unstructured', 'peakmem_ratio_collapsed'], "{val:.2f}x", False),
                    (f'Activation memory (ratio to original){suffix(pre, post)}',
                     ['featmap_ratio_unstructured', 'featmap_ratio_collapsed'],
                     ['IMP (Unstructured)', 'Collapsed'],
                     ['featmap_ratio_unstructured', 'featmap_ratio_collapsed'], "{val:.2f}x", False),
                ],
                ylabels=[
                    'Peak Memory Ratio (Lower = Smaller)\n' + r'$\mathrm{Ratio} = \frac{\mathrm{Mem}_{\mathrm{Mod}}}{\mathrm{Mem}_{\mathrm{Orig}}}$',
                    'Activation Memory Ratio (Lower = Smaller)\n' + r'$\mathrm{Ratio} = \frac{\mathrm{ActMem}_{\mathrm{Mod}}}{\mathrm{ActMem}_{\mathrm{Orig}}}$'
                ],
                legend=legend)
        stacked(dataset, config_data, 2, draw_plot_9, fname('plot_9_memory'),
                title=f'Memory Footprint')

        # Plot 10: PTQ penalty (fp16 - fp32 TEST accuracy)
        def draw_plot_10(band, df_fp32, df_quant, pre, post, legend):
            draw_ptq_panel(band[0], df_fp32, df_quant, all_models,
                title=f'fp16 PTQ Penalty on Test Accuracy{suffix(pre, post)}', legend=legend)
        stacked(dataset, config_data, 1, draw_plot_10, fname('plot_10_ptq_penalty'))

        # Plot 13: How much of the original model was pruned
        if has_flops:
            def draw_plot_13(band, df_fp32, df_quant, pre, post, legend):
                draw_pruning_panel(band[0], df_fp32, all_models,
                    title=f'Model Compression by Pruning (vs Original){suffix(pre, post)}', legend=legend)
            stacked(dataset, config_data, 1, draw_plot_13, fname('plot_13_pruning_amount'))

        # Plot 14: On-disk storage reduction
        if has_storage:
            def draw_plot_14(band, df_fp32, df_quant, pre, post, legend):
                draw_uni_panels(band, df_fp32, df_quant, all_models,
                    panels=[(f'Storage Footprint Reduction (vs Original){suffix(pre, post)}',
                             ['storage_reduction_unstructured_pct', 'storage_reduction_collapsed_pct'],
                             ['IMP (Unstructured)', 'Collapsed'],
                             ['storage_reduction_unstructured_pct', 'storage_reduction_collapsed_pct'], "{val:.1%}", False)],
                    ylabels=['Storage Reduction (fraction)\n(Higher = Smaller Checkpoint)\n' + r'$\Delta = \frac{\mathrm{Size}_{\mathrm{Orig}} - \mathrm{Size}_{\mathrm{Mod}}}{\mathrm{Size}_{\mathrm{Orig}}}$'],
                    legend=legend)
            stacked(dataset, config_data, 1, draw_plot_14, fname('plot_14_storage_reduction'))

        # Plot 15: Robustness-vs-accuracy trade-off
        def draw_plot_15(band, df_fp32, df_quant, pre, post, legend):
            draw_xy_panel(band[0], df_fp32, df_quant,
                methods=[('IMP (Unstructured)', 'delta_acc_imp', 'delta_pgd_imp'),
                         ('Collapsed', 'delta_acc_collapse', 'delta_pgd_collapse')],
                panel_title=f'Robustness vs Test Accuracy Trade-off (PGD){suffix(pre, post)}',
                xlabel='Clean Test Accuracy Delta (pp)', ylabel='PGD Accuracy Delta (pp)',
                legend=legend, hzero=True, vzero=True)
        stacked(dataset, config_data, 1, draw_plot_15, fname('plot_15_robustness_vs_accuracy'))

        # Plot 16: CKA vs accuracy retention
        def draw_plot_16(band, df_fp32, df_quant, pre, post, legend):
            draw_xy_panel(band[0], df_fp32, df_quant,
                methods=[('IMP (Unstructured)', 'cka_unstructured', 'delta_acc_imp'),
                         ('Collapsed', 'cka_collapsed', 'delta_acc_collapse')],
                panel_title=f'Representational Similarity vs Test Accuracy Retention{suffix(pre, post)}',
                xlabel='CKA to Original', ylabel='Test Accuracy Delta (pp)',
                legend=legend, hzero=True)
        stacked(dataset, config_data, 1, draw_plot_16, fname('plot_16_cka_vs_accuracy'))

        # Plot 17: Measured energy savings vs TEST accuracy (real-hardware Pareto)
        def draw_plot_17(band, df_fp32, df_quant, pre, post, legend):
            draw_xy_panel(band[0], df_fp32, df_quant,
                methods=[('IMP (Unstructured)', 'energy_saved_imp_pct', 'acc_test_unstructured'),
                         ('Collapsed', 'energy_saved_collapse_pct', 'acc_test_collapsed')],
                panel_title=f'Energy Savings vs Test Accuracy (Pareto){suffix(pre, post)}',
                xlabel='Energy Saved vs Original (%)', ylabel='Test Accuracy (Higher is Better)',
                legend=legend)
        stacked(dataset, config_data, 1, draw_plot_17, fname('plot_17_energy_vs_accuracy'))

    # Plot 11: Budget-transfer curves
    for dataset in df['dataset'].unique():
        outdir = os.path.join('plots', str(dataset))
        os.makedirs(outdir, exist_ok=True)
        plot_budget_transfer(
            df=df, all_models=all_models, dataset=dataset,
            filename=os.path.join(outdir, 'plot_11_budget_transfer_accuracy.png')
        )

    # Plot 12: Global CKA heatmap
    os.makedirs('plots', exist_ok=True)
    plot_cka_heatmap(df=df, filename=os.path.join('plots', 'plot_12_cka_heatmap.png'))
    
    print("\nAll delta comparisons generated successfully!")
    
if __name__ == "__main__":
    main()