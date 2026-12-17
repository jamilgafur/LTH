#!/usr/bin/env python
"""make_paper_assets.py -- regenerate every paper asset from runs/ in one pass.

Outputs (all derived from runs/*/report.json; nothing is hand-maintained):
  data:    paper_assets/tables/{cells,audit}.tsv          (via collect_results)
  figures: paper_assets/figures/*  -> copied to paper/Figures (via make_figures)
  tables:  paper/Tables/table_{control_metrics,headline,crossarch,
           outputs,quality,usable}.tex                    (this file)

Table contents (which cells, in what order) are row specs below; captions are
static prose. When a new cell lands, add its spec and regenerate.

Usage (tabulation only -- run as a job like collect_results):
  sbatch --partition=gpupreempt --qos=gpupreempt --gpus-per-task=1 --ntasks=1 \
    --cpus-per-task=8 --mem=32G --time=00:30:00 \
    --wrap="OPENBLAS_NUM_THREADS=1 ../../.env/bin/python -u make_paper_assets.py"
"""
import json
import re
import shutil
import statistics
from pathlib import Path

import collect_results
import make_figures

HERE = Path(__file__).resolve().parent
PAPER = HERE / "paper"

MODELS = {  # run-name stem -> paper display name
    "tinyllama-1.1b": "TinyLlama-1.1B",
    "qwen2.5-3b": "Qwen2.5-3B",
    "qwen2.5-7b": "Qwen2.5-7B",
    "qwen2.5-14b": "Qwen2.5-14B",
    "mistral-nemo-12b": "Mistral-Nemo-12B",
    "pythia-12b": "Pythia-12B",
}

# --------------------------------------------------------------------- data


def load_tsv(path):
    lines = path.read_text().splitlines()
    head = lines[0].split("\t")
    return [dict(zip(head, ln.split("\t"))) for ln in lines[1:]]


def num(rec, key, default=None):
    try:
        return float(rec[key])
    except (KeyError, TypeError, ValueError):
        return default


def cell_map(cells):
    """run -> cells.tsv row."""
    return {r["run"]: r for r in cells}


def audit_map(audit):
    """run -> {"greedy": row, "sampled": row}."""
    out = {}
    for r in audit:
        out.setdefault(r["run"], {})[r["decode"]] = r
    return out


def seed_stem(run):
    """Run name minus the seed suffix: identifies the multi-seed cell."""
    return re.sub(r"_s\d{2}(?=_|$)", "", run)


# --------------------------------------------------------------- table glue


def write_paper_table(stem, caption, colspec, head_lines, rows, *,
                      star=False, resize=False, tabcolsep=None):
    """rows: list of lists of cell strings, or raw tex lines (start with '\\')."""
    env = "table*" if star else "table"
    lines = [f"\\begin{{{env}}}[t]", "    \\centering",
             f"    \\caption{{{caption}}}", f"    \\label{{tab:{stem.replace('table_', '')}}}",
             "    \\footnotesize"]
    if tabcolsep:
        lines.append(f"    \\setlength{{\\tabcolsep}}{{{tabcolsep}}}")
    if resize:
        lines.append("    \\resizebox{\\columnwidth}{!}{%")
    body = [f"    \\begin{{tabular}}{{{colspec}}}", "        \\toprule"]
    for h in head_lines:
        body.append("        " + h)
    for row in rows:
        if isinstance(row, str):
            body.append("        " + row)
        else:
            body.append("        " + " & ".join(row) + " \\\\")
    body.append("        \\bottomrule")
    body.append("    \\end{tabular}")
    if resize:
        body[-1] += "}"
    lines += body + [f"\\end{{{env}}}"]
    out = PAPER / "Tables" / (stem + ".tex")
    out.write_text("\n".join(lines) + "\n")
    print(f"[paper_assets] wrote {out} ({len(rows)} rows)")


# ----------------------------------------------------------- table builders


CONTROL_MODELS = list(MODELS)


def table_control_metrics(cells, reports):
    """Baseline metrics per model: mean over the values present (baselines are
    shared across a model's runs and some runs skip the baseline eval)."""
    rows = []
    for stem in CONTROL_MODELS:
        def mean_field(key, scale=1.0):
            vals = [num(r, key) for r in cells if r["model"] == stem]
            vals = [scale * v for v in vals if v is not None]
            assert vals, f"control_metrics: no {key} for {stem}"
            return statistics.mean(vals)

        hs = [((d.get("zero_shot", {}) or {}).get("baseline", {}) or {}
               ).get("hellaswag", {}).get("acc") for d in reports if
              (d.get("config", {}) or {}).get("model") == stem]
        hs = [100 * v for v in hs if v is not None]
        rows.append([MODELS[stem], f"{mean_field('ppl_b'):.2f}",
                     f"{mean_field('zs_b'):.1f}", f"{statistics.mean(hs):.1f}",
                     f"{mean_field('mmlu_b'):.1f}"])
    write_paper_table(
        "table_control_metrics",
        "\\textbf{Control Models Establish the Comparison Floor.} Perplexity (PPL) "
        "is measured on held-out WikiText-2; zero-shot mean (ZS) averages HellaSwag, "
        "ARC-Easy, ARC-Challenge, PIQA, and WinoGrande accuracy (\\%); MMLU accuracy "
        "(\\%) is reported separately. All values are pre-compression.",
        "lrrrr",
        ["\\textbf{Model} & \\textbf{PPL} $\\downarrow$ & \\textbf{ZS mean} $\\uparrow$"
         " & \\textbf{HellaSwag} $\\uparrow$ & \\textbf{MMLU} $\\uparrow$ \\\\", "\\midrule"],
        rows)


def _agg(group, field):
    vals = [v for v in (num(r, field) for r in group) if v is not None]
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else None)


def _pm(mean, std, fmt, pct=False, signed=False):
    suffix = "\\%" if pct else ""
    if abs(mean) >= 100 or (std is not None and abs(std) >= 100):
        fmt = "{:.0f}"
    m = f"{mean:+.1f}" if signed else fmt.format(mean)
    if std is None:
        return f"${m}{suffix}$"
    return f"${m}{{\\pm}}{fmt.format(std)}{suffix}$"


def _recipe_ok(run):
    """Headline recipe only: rho=.25, random init, no KD/corpus/slchan/hybrid
    variants, no audit reruns."""
    return ("ft500" in run and not re.search(r"_np\d+_gen\d+", run)
            and not re.search(r"kdo|oklmean|corpus|slchan|_si[a-z]+(?=_|$)", run)
            and not re.search(r"_sr0\.5(?=_|$)", run)
            and not ("shortgpt" in run and "_surrogate_" in run))


def _dedupe(group):
    """Keep the dominant recipe's runs, one per seed: gen/audit suffixes re-run
    the same cell, and a minority recipe can share the dose window.
    shortcut: collapses two same-seed variants that are genuinely different
    cells; upgrade by pinning exact runs per row."""
    def recipe(run):
        run = re.sub(r"_np\d+_gen\d+|_pboth|_g[\d.b\-]+-w\d+", "", run)
        return re.sub(r"_s\d{2}(?=_|$)", "", run)

    def seed(run):
        m = re.search(r"_s(\d{2})(?=_|$)", run)
        return m.group(1) if m else "00"

    by_recipe = {}
    for r in sorted(group, key=lambda r: r["run"]):
        by_recipe.setdefault(recipe(r["run"]), []).append(r)
    best = max(by_recipe.values(), key=len)
    seen, out = set(), []
    for r in best:
        if seed(r["run"]) not in seen:
            seen.add(seed(r["run"]))
            out.append(r)
    return out


def table_agg(stem, caption, specs, cells, *, mmlu_pct=True, tabcolsep=None,
              collapse_models=True, colspec="llrrrr"):
    """specs: (display, model_stem, arm_label, family, target_dose)."""
    rows = []
    prev_model = None
    for display, model, label, family, target in specs:
        g = _dedupe([r for r in cells
                     if r["model"] == model and _recipe_ok(r["run"])
                     and _family(r["run"]) == family
                     and abs((num(r, "dose") or -1) - target) <= 0.006])
        assert g, f"{stem}: no runs for {model}/{family}/{target}"
        if prev_model is not None and model != prev_model:
            rows.append("\\midrule")
        prev_model = model
        dose = statistics.mean(num(r, "dose") for r in g)
        dp, dps = _agg(g, "d_ppl")
        dz, dzs = _agg(g, "d_zs")
        dm, dms = _agg(g, "d_mmlu")
        rows.append([display, label, f"{100 * dose:.1f}\\%",
                     _pm(dp, dps, "{:.2f}"),
                     _pm(dz, dzs, "{:.1f}", pct=True),
                     _pm(dm, dms, "{:.1f}", pct=mmlu_pct, signed=True)])
        print(f"[paper_assets]   {model}/{family}: n={len(g)} dose={dose:.3f} "
              + ", ".join(r["run"].split(model + "_")[-1][:24] for r in g))
    if collapse_models:  # blank the model column after each first row
        seen, out = set(), []
        for r in rows:
            out.append(["" if r[0] in seen else r[0], *r[1:]]
                       if not (isinstance(r, str)) else r)
            if not isinstance(r, str):
                seen.add(r[0])
        rows = out
    write_paper_table(stem, caption, colspec,
                      ["\\textbf{Model} & \\textbf{Arm} & \\textbf{Dose} & "
                       "\\textbf{$\\Delta$ppl} & \\textbf{$\\Delta$ZS mean} & "
                       "\\textbf{$\\Delta$MMLU} \\\\", "\\midrule"],
                      rows, resize=True, tabcolsep=tabcolsep)


def _family(run):
    if "shortgpt" in run and "_surrogate_" not in run:
        return "bi"
    if "_surrogate_" in run:
        return "surrogate"
    if "_drop_" in run:
        return "drop"
    if "_mean_" in run:
        return "merge"
    return "other"


# ------------------------------------------------- audit table row specs
# (model label, arm label, exact run name); values come from audit.tsv.

OUTPUTS_GREEDY = [
    ("TinyLlama-1.1B", "merge", "tinyllama-1.1b_variance_tol0.25_mean_ft500_ev256_fit300_tail0.15_norm-bias_np8_gen256"),
    ("Qwen2.5-3B", "surrogate $\\rho{=}.25$", "qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_norm-bias_np8_gen256"),
    ("", "merge", "qwen2.5-3b_variance_tol0.4_mean_ft500_ev256_fit300_tail0.15_norm-bias_np8_gen256_g1.0-0.0-b0.35-w3"),
    ("Qwen2.5-7B", "drop", "qwen2.5-7b_variance_tol0.25_drop_ft500_ev128_fit300_tail0.15_norm-bias_np8_gen256"),
    ("Qwen2.5-14B", "surrogate $\\rho{=}.25$", "qwen2.5-14b_variance_tol0.25_surrogate_ft500_ev64_fit300_tail0.15_sr0.25_norm-bias_np8_gen256"),
    ("", "drop", "qwen2.5-14b_variance_tol0.25_drop_ft500_ev64_fit300_tail0.15_norm-bias_np8_gen256"),
    ("", "merge", "qwen2.5-14b_variance_tol0.25_mean_ft500_ev64_fit300_tail0.15_norm-bias_np8_gen256"),
]

OUTPUTS_SAMPLED = [
    ("TinyLlama-1.1B", "surrogate $\\rho{=}.25$", "tinyllama-1.1b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_norm-bias_np8_gen256_g1.0-0.0-b0.15-w3"),
    ("Qwen2.5-3B", "surrogate $\\rho{=}.25$", "qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_norm-bias_np8_gen256_g1.0-0.0-b0.1-w3"),
    ("Qwen2.5-3B", "surrogate $\\rho{=}.25$", "qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_s43_norm-bias_np8_gen256_g1.0-0.0-b0.1-w3"),
    ("Qwen2.5-3B", "surrogate $\\rho{=}.25$", "qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_s43_norm-bias_np8_gen256"),
    ("Qwen2.5-3B", "surrogate $\\rho{=}.25$, $2{\\times}$ recovery", "qwen2.5-3b_variance_tol0.25_surrogate_ft1000_ev256_fit300_tail0.15_sr0.25_norm-bias_kdo0.5_np8_gen256"),
    ("Qwen2.5-7B", "surrogate $\\rho{=}.25$", "qwen2.5-7b_variance_tol0.25_surrogate_ft500_ev128_fit300_tail0.15_sr0.25_norm-bias_np8_gen256_g1.0-0.0-b0.1-w3"),
    ("Qwen2.5-7B", "surrogate $\\rho{=}.25$, $4\\times$ recovery", "qwen2.5-7b_variance_tol0.25_surrogate_ft2000_ev128_fit300_tail0.15_sr0.25_norm-bias_kdo0.5_np8_gen256"),
    ("Qwen2.5-14B", "surrogate $\\rho{=}.25$", "qwen2.5-14b_variance_tol0.25_surrogate_ft500_ev64_fit300_tail0.15_sr0.25_norm-bias_np8_gen256_g1.0-0.0-b0.1-w3"),
]

QUALITY_ROWS = [  # (display, [runs whose sampled quality is aggregated])
    ("14B / $4.6\\%$", ["qwen2.5-14b_variance_tol0.25_surrogate_ft500_ev64_fit300_tail0.15_sr0.25_norm-bias_np8_gen256_g1.0-0.0-b0.1-w3"]),
    ("3B / $6.6\\%$", ["qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_s43_norm-bias_np8_gen256_pboth_g1.0-0.0-b0.1-w3"]),
    ("7B / $8.1\\%$", ["qwen2.5-7b_variance_tol0.25_surrogate_ft500_ev128_fit300_tail0.15_sr0.25_norm-bias_np8_gen256_g1.0-0.0-b0.1-w3"]),
    ("3B / $19.9\\%$", ["qwen2.5-3b_variance_tol0.25_surrogate_ft2000_ev256_fit300_tail0.15_sr0.25_norm-bias_kdo0.5_np8_gen256_pboth",
                        "qwen2.5-3b_variance_tol0.25_surrogate_ft2000_ev256_fit300_tail0.15_sr0.25_s43_norm-bias_kdo0.5_np8_gen256_pboth",
                        "qwen2.5-3b_variance_tol0.25_surrogate_ft2000_ev256_fit300_tail0.15_sr0.25_s44_norm-bias_kdo0.5_np8_gen256_pboth"]),
]

USABLE_STEMS = [  # (display, run-name stem minus seed suffix)
    ("TinyLlama-1.1B", "tinyllama-1.1b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_norm-bias_np8_gen256_g1.0-0.0-b0.15-w3"),
    ("Qwen2.5-3B", "qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_norm-bias_np8_gen256_g1.0-0.0-b0.1-w3"),
    ("Qwen2.5-7B", "qwen2.5-7b_variance_tol0.25_surrogate_ft500_ev128_fit300_tail0.15_sr0.25_norm-bias_np8_gen256_g1.0-0.0-b0.1-w3"),
    ("Qwen2.5-14B", "qwen2.5-14b_variance_tol0.25_surrogate_ft500_ev64_fit300_tail0.15_sr0.25_norm-bias_np8_gen256_g1.0-0.0-b0.1-w3"),
]

def table_outputs(cmap, amap):
    rows = []
    for model, label, run in OUTPUTS_GREEDY:
        a, c = amap.get(run, {}).get("greedy"), amap.get(run, {}).get("sampled")
        assert a, f"outputs: no greedy audit for {run}"
        if model and rows:
            rows.append("\\midrule")
        s = f"{c['rep3_c']} ({c['loops_c']})" if c else "--"
        rows.append([model, label, f"{100 * num(cmap[run], 'dose'):.1f}\\%",
                     a["rep3_b"], a["rep3_c"],
                     f"{a['loops_b']} $\\to$ {a['loops_c']}", s])
    rows.append("\\multicolumn{7}{@{}l}{\\textit{sampled-decode audit cells "
                "(both node classes; one row per cell)}} \\\\")
    for model, label, run in OUTPUTS_SAMPLED:
        a, c = amap.get(run, {}).get("greedy"), amap.get(run, {}).get("sampled")
        assert a and c, f"outputs: missing audit rows for {run}"
        rows.append([model, label, f"{100 * num(cmap[run], 'dose'):.1f}\\%",
                     a["rep3_b"], a["rep3_c"],
                     f"{a['loops_b']} $\\to$ {a['loops_c']}",
                     f"{c['rep3_c']} ({c['loops_c']})"])
    write_paper_table(
        "table_outputs", CAP_OUTPUTS, "@{}llrrrrr@{}",
        ["\\textbf{Model} & \\textbf{Arm} & \\textbf{Dose} & \\textbf{rep3} & "
         "\\textbf{rep3} & \\textbf{prompts looping} & \\textbf{sampled: rep3} \\\\",
         " & & & control & compressed & control $\\to$ compressed & (loops) \\\\",
         "\\midrule"], rows, star=True, tabcolsep="4pt")


def _side(vals, fmt="{:.2f}"):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return "--"
    if len(vals) == 1 or abs(vals[-1] - vals[0]) < 1e-9:
        return fmt.format(vals[0])
    return f"{fmt.format(vals[0])}--{fmt.format(vals[-1])}"


def _pair_cell(ctl, cmp):
    return f"${_side(ctl)} \\to {_side(cmp)}$"


def _loops_pairs(srows, key):
    out = []
    for r in srows:
        m = re.match(r"(\d+)/(\d+)$", r[key] or "")
        assert m, f"loops column {r[key]!r} not x/n"
        out.append((int(m.group(1)), int(m.group(2))))
    return out


def _loops_cell(ctl, cmp):
    def side(pairs):
        ns = {n for _, n in pairs}
        assert len(ns) == 1, f"prompt counts differ within row: {pairs}"
        return _side([c for c, _ in pairs], "{:.0f}"), ns.pop()
    c1, n1 = side(ctl)
    c2, n2 = side(cmp)
    assert n1 == n2
    return f"${c1} \\to {c2}/{n2}$"


def _side_tex(vals, fmt="{:.2f}"):
    """Single value bare; range as $a$--$b$ (house table style)."""
    v = sorted(x for x in vals if x is not None)
    assert v, "empty value set"
    if len(v) == 1 or abs(v[-1] - v[0]) < 1e-9:
        return fmt.format(v[0])
    return f"${fmt.format(v[0])}$--${fmt.format(v[-1])}$"


def _loops_tex(pairs):
    """Compressed-side loop count only: '1/8' or '0--1/8'."""
    ns = {n for _, n in pairs}
    assert len(ns) == 1, f"prompt counts differ within row: {pairs}"
    n = ns.pop()
    c = sorted(cc for cc, _ in pairs)
    s = str(c[0]) if c[0] == c[-1] else f"{c[0]}--{c[-1]}"
    return f"{s}/{n}"


def table_quality(amap):
    rows = []
    for display, runs in QUALITY_ROWS:
        srows = [amap[r].get("sampled") for r in runs]
        assert all(srows), f"quality: missing sampled audit in {runs}"
        rows.append([display] + [
            _pair_cell([num(r, b) for r in srows], [num(r, c) for r in srows])
            for b, c in (("sdup_b", "sdup_c"), ("spam_b", "spam_c"),
                         ("lang_b", "lang_c"), ("rouge_b", "rouge_c"),
                         ("ontopic_b", "ontopic_c"))] + [
            _loops_cell(_loops_pairs(srows, "loops_b"), _loops_pairs(srows, "loops_c")),
            _pair_cell([num(r, "rep3_b") for r in srows], [num(r, "rep3_c") for r in srows])])
    write_paper_table(
        "table_quality", CAP_QUALITY, "@{}lrrrrrrr@{}",
        ["\\textbf{Model / dose} & \\textbf{sent-dup} & \\textbf{spam} & "
         "\\textbf{lang} & \\textbf{ROUGE-L} & \\textbf{on-topic} & "
         "\\textbf{loops} & \\textbf{rep3} \\\\", "\\midrule"],
        rows, tabcolsep="3.2pt")


def table_usable(cells, cmap, amap):
    rows = []
    for display, stem in USABLE_STEMS:
        g = [r for r in cells if seed_stem(r["run"]) == stem]
        assert g, f"usable: no runs for {stem}"
        audits = [amap[r["run"]].get("sampled") for r in g if r["run"] in amap]
        audits = [a for a in audits if a]
        assert audits, f"usable: no sampled audit for {stem}"
        loops = _loops_pairs(audits, "loops_c")
        rows.append([display,
                     f"{100 * statistics.mean(num(r, 'dose') for r in g):.1f}\\%",
                     _side_tex([num(r, "d_ppl") for r in g]),
                     f"${statistics.mean(num(r, 'd_mmlu') for r in g):.1f}$",
                     _loops_tex(loops),
                     _side_tex([num(a, "rep3_c") for a in audits])])
    write_paper_table(
        "table_usable", CAP_USABLE, "@{}lrrrrr@{}",
        ["\\textbf{Model} & \\textbf{Dose} & \\textbf{$\\Delta$ppl} & "
         "\\textbf{$\\Delta$MMLU} & \\textbf{loops} & \\textbf{rep3} \\\\",
         "\\midrule"], rows, tabcolsep="3.5pt")


INSTR_COLS = [("mathqa_local", "MathQA"), ("logiqa_local", "LogiQA"),
              ("boolq", "BoolQ"), ("truthfulqa_mc1", "TQA-MC1"),
              ("blimp", "BLiMP")]


def _xacc(side, state, task):
    """Sidecar accuracy for one instrument (0-1; zero_shot stores acc =
    acc_norm preferred), None when the entry is missing or was skipped."""
    return (((side.get("zero_shot") or {}).get(state) or {}).get(task)
            or {}).get("acc")


def _xppl(side, state):
    return (((side.get("domain_ppl") or {}).get(state) or {}).get("ppl"))


def table_extended(xtra):
    """xtra: run -> extra_bench.json sidecar. Every cell is control ->
    collapsed (accuracy fractions; WikiText-103 ppl in the last column);
    multi-seed rows aggregate as min--max via _side."""
    rows = []
    for display, _model, cells_ in EXTENDED:
        if rows:
            rows.append("\\midrule")
        for i, (label, runs) in enumerate(cells_):
            row = [display if i == 0 else "", label]
            for key, _ in INSTR_COLS:
                b = [v for v in (_xacc(xtra[r], "baseline", key)
                                 for r in runs if r in xtra) if v is not None]
                c = [v for v in (_xacc(xtra[r], "collapsed", key)
                                 for r in runs if r in xtra) if v is not None]
                row.append(_pair_cell(b, c))
            pb = [v for v in (_xppl(xtra[r], "baseline")
                              for r in runs if r in xtra) if v is not None]
            pc = [v for v in (_xppl(xtra[r], "collapsed")
                              for r in runs if r in xtra) if v is not None]
            row.append(_pair_cell(pb, pc))
            rows.append(row)
            missing = [r for r in runs if r not in xtra]
            if missing:
                print(f"[paper_assets]   extended {display} {label}: "
                      f"{len(missing)}/{len(runs)} sidecar(s) pending")
    assert rows, "table_extended: no rows resolved"
    write_paper_table("table_extended", CAP_EXTENDED, "llrrrrrr",
                      ["\\textbf{Model} & \\textbf{Cell} & \\textbf{MathQA} & "
                       "\\textbf{LogIQA} & \\textbf{BoolQ} & "
                       "\\textbf{TQA-MC1} & \\textbf{BLiMP} & "
                       "\\textbf{ppl (WT-103)} \\\\", "\\midrule"],
                      rows, star=True, resize=True)


CAP_HEADLINE = (
    "\\textbf{The Fitted Surrogate Pays the Least Perplexity per Compression from "
    "1.1B to 14B.} $\\Delta$ppl is the held-out WikiText-2 perplexity increase over "
    "the control model; $\\Delta$ZS mean is the accuracy change over the five "
    "common-sense tasks; $\\Delta$MMLU is the \\ac{MMLU} accuracy change (percentage "
    "points); dose is the parameter reduction. Values are mean $\\pm$ std over seeds "
    "(3--5 per cell except where noted). BI = \\textit{ShortGPT} block influence "
    "under our full recovery recipe; its 3B and 7B rows are the matched-dose "
    "operating points (three seeds each), its 1.1B row the $12\\%$ dose-curve point. "
    "At matched dose BI pays more perplexity but retains more zero-shot and "
    "\\ac{MMLU} capability at 3B--7B (Section~\\ref{sec:54_external}); the 14B rows "
    "are the matched-dose study of Section~\\ref{sec:51_operator} (two seeds except "
    "removal), whose baseline benchmarks are shared across runs of the same "
    "uncompressed model. The surrogate cells use the random-weight initialization; "
    "the magnitude initialization matches it within noise "
    "(Section~\\ref{sec:55_init}).")

CAP_CROSSARCH = (
    "\\textbf{Cross-Architecture Triangle on Two Non-Qwen 12B-Class Models.} Two "
    "seeds per cell; $\\Delta$ppl on held-out WikiText-2, $\\Delta$ZS mean over five "
    "common-sense tasks, $\\Delta$MMLU in percentage points. Doses differ per arm at "
    "these budget points (surrogate $0.20$, removal $0.20$, merging $0.30$), so read "
    "quality per dose. Merging destabilized Mistral-Nemo-12B in both seeds "
    "($\\Delta$ppl $72.9$ and $2321$). Pythia-12B's control sits at chance on "
    "\\ac{MMLU} ($0.241$) before compression, so its near-zero $\\Delta$MMLU is a "
    "floor effect; Mistral-Nemo-12B's control is $0.646$. Control perplexities are "
    "$8.41$ and $12.40$.")

CAP_OUTPUTS = (
    "\\textbf{Long-Form Generations: the Controls Already Degenerate Under Greedy "
    "Decoding, Compression Amplifies It, Sampling Removes It.} One audit cell per "
    "row: eight WikiText-2 title prompts continued for 256 tokens each by the "
    "control model and by the compressed model; the prompt-extended cells add eight "
    "held-out test-split sentence prompts, and entries count looping continuations "
    "over the audited set ($x$/$n$). rep3 is the fraction of 3-gram occurrences in a "
    "continuation that repeat an earlier 3-gram (1.0 is a pure loop); a continuation "
    "counts as looping at rep3 $\\ge 0.5$, and the entries are the mean rep3 over the "
    "prompts with the number of looping prompts in parentheses. Greedy continuation "
    "text is deterministic given the hardware but not portable across it: the same "
    "control model scores rep3 $0.36$ ($2$ of $8$ cycling) on our H100-PCIe nodes "
    "and $0.49$ ($4$ of $8$) on H100-SXM5 nodes, so control entries are constant "
    "within a node class (the older rows) but not across classes. The "
    "compression-amplifies gap holds in both classes (e.g. $2/8 \\to 7/8$ and "
    "$4/8 \\to 8/8$ for the 3B surrogate at 19.9\\%). The sampled column "
    "(temperature $0.8$, top-p $0.9$, same prompts) shows the cycle disappearing: "
    "at most $1$ of $8$ prompts loops at every audited dose and scale; dashes mark "
    "rows audited before the sampled decode was added. The claim is scoped to "
    "greedy decoding for the amplification effect; the \\ac{BI} arm was not audited.")

CAP_QUALITY = (
    "\\textbf{Text Quality Under Sampling: Near-Duplication Is the Only Metric "
    "Compression Moves.} Control $\\to$ compressed continuation quality on the run's "
    "own sampled generations (temperature $0.8$, top-p $0.9$): duplicated sentences "
    "(sent-dup), markup spam, language consistency, ROUGE-L against the reference "
    "continuation, on-topic overlap, looping continuations, and rep3. Eight title "
    "prompts of 256 tokens for the 7B and 14B rows; the 3B rows add eight held-out "
    "test-split sentence prompts (sixteen continuations per decode per cell, three "
    "seeds at $19.9\\%$ shown as ranges).")

CAP_USABLE = (
    "\\textbf{The Usable Operating Point: One Collapsed Span per Scale.} The "
    "smallest dose the gate can realize (whole-span granularity) at each model "
    "scale, with quality against the run's own control and long-form generation "
    "under standard sampling (temperature $0.8$, top-p $0.9$, eight WikiText-2 "
    "prompts of 256 tokens). $\\Delta$MMLU is the mean over the cell's "
    "audited seeds (two seeds at Qwen2.5-3B, one elsewhere). At these doses "
    "the models are nearly intact and their sampled text is usable (at most $1$ of "
    "$8$ prompts loops).")

EXTENDED = [  # (display, model, [(cell label, [runs feeding the cell])])
    ("TinyLlama-1.1B", "tinyllama-1.1b", [
        ("$10.0\\%$ (usable)",
         ["tinyllama-1.1b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_norm-bias_np8_gen256_g1.0-0.0-b0.15-w3"]),
    ]),
    ("Qwen2.5-3B", "qwen2.5-3b", [
        ("$6.6\\%$ (usable)",
         ["qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_norm-bias_np8_gen256_g1.0-0.0-b0.1-w3"]),
        ("$19.9\\%$, 500-step",
         ["qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_norm-bias_np8_gen256"]),
        ("$19.9\\%$, 500-step $+$ on-policy \\ac{KL}",
         ["qwen2.5-3b_variance_tol0.25_surrogate_ft500_ev256_fit300_tail0.15_sr0.25_norm-bias_kdo0.5_np8_gen256"]),
        ("$19.9\\%$, 1000-step $+$ on-policy \\ac{KL}",
         ["qwen2.5-3b_variance_tol0.25_surrogate_ft1000_ev256_fit300_tail0.15_sr0.25_norm-bias_kdo0.5_np8_gen256"]),
        ("$19.9\\%$, 2000-step $+$ on-policy \\ac{KL}",
         ["qwen2.5-3b_variance_tol0.25_surrogate_ft2000_ev256_fit300_tail0.15_sr0.25_norm-bias_kdo0.5_np8_gen256_pboth",
          "qwen2.5-3b_variance_tol0.25_surrogate_ft2000_ev256_fit300_tail0.15_sr0.25_s43_norm-bias_kdo0.5_np8_gen256_pboth",
          "qwen2.5-3b_variance_tol0.25_surrogate_ft2000_ev256_fit300_tail0.15_sr0.25_s44_norm-bias_kdo0.5_np8_gen256_pboth"]),
    ]),
    ("Qwen2.5-7B", "qwen2.5-7b", [
        ("$8.1\\%$ (usable)",
         ["qwen2.5-7b_variance_tol0.25_surrogate_ft500_ev128_fit300_tail0.15_sr0.25_norm-bias_np8_gen256_g1.0-0.0-b0.1-w3"]),
        ("$16.3\\%$, 2000-step recovery",
         ["qwen2.5-7b_variance_tol0.25_surrogate_ft2000_ev128_fit300_tail0.15_sr0.25_norm-bias_kdo0.5_np8_gen256"]),
    ]),
    ("Qwen2.5-14B", "qwen2.5-14b", [
        ("$4.6\\%$ (usable)",
         ["qwen2.5-14b_variance_tol0.25_surrogate_ft500_ev64_fit300_tail0.15_sr0.25_norm-bias_np8_gen256_g1.0-0.0-b0.1-w3"]),
        ("$13.9\\%$",
         ["qwen2.5-14b_variance_tol0.25_surrogate_ft500_ev64_fit300_tail0.15_sr0.25_norm-bias_g1.0-0.0-b0.2-w3"]),
    ]),
]

CAP_EXTENDED = (
    "Likelihood-scored instruments for base models (the extended-benchmark "
    "pass): every cell gives control $\\to$ collapsed accuracy, and the last "
    "column held-out perplexity on a WikiText-103 sample. \\textit{MathQA} "
    "covers quantitative reasoning (AQuA-RAT is unavailable in our harness "
    "and MathQA covers the same problem family), \\textit{LogIQA} logical "
    "reasoning, \\textit{BoolQ} reading comprehension, \\textit{TruthfulQA} "
    "MC1 factuality, and the \\textit{BLiMP} suite (67 grammaticality "
    "subtasks, 250 items each) syntax. Scoring is by continuation "
    "likelihood, so no answer extraction is involved and, unlike GSM8K and "
    "MATH, every instrument scores base models directly. Chance level is "
    "$0.20$ for MathQA and $0.25$ for LogIQA and TruthfulQA MC1; rows whose "
    "control sits at chance are floor-limited and are read as such in the "
    "text. Multi-seed rows aggregate as min--max; cells marked "
    "$--$ have no completed pass yet."
)

HEADLINE = [
    ("1.1B", "tinyllama-1.1b", "surrogate $\\rho{=}.25$", "surrogate", 0.100),
    ("1.1B", "tinyllama-1.1b", "drop", "drop", 0.120),
    ("1.1B", "tinyllama-1.1b", "merge", "merge", 0.120),
    ("1.1B", "tinyllama-1.1b", "BI (\\textit{ShortGPT})", "bi", 0.120),
    ("3B", "qwen2.5-3b", "surrogate $\\rho{=}.25$", "surrogate", 0.199),
    ("3B", "qwen2.5-3b", "drop", "drop", 0.225),
    ("3B", "qwen2.5-3b", "merge", "merge", 0.175),
    ("3B", "qwen2.5-3b", "BI (\\textit{ShortGPT})", "bi", 0.200),
    ("7B", "qwen2.5-7b", "surrogate $\\rho{=}.25$", "surrogate", 0.163),
    ("7B", "qwen2.5-7b", "drop", "drop", 0.184),
    ("7B", "qwen2.5-7b", "merge", "merge", 0.122),
    ("7B", "qwen2.5-7b", "BI (\\textit{ShortGPT})", "bi", 0.153),
    ("14B", "qwen2.5-14b", "surrogate $\\rho{=}.25$", "surrogate", 0.139),
    ("14B", "qwen2.5-14b", "drop", "drop", 0.224),
    ("14B", "qwen2.5-14b", "merge", "merge", 0.149),
]

CROSSARCH = [
    ("Mistral-Nemo-12B", "mistral-nemo-12b", "surrogate $\\rho{=}.25$", "surrogate", 0.112),
    ("", "mistral-nemo-12b", "drop", "drop", 0.134),
    ("", "mistral-nemo-12b", "merge", "merge", 0.178),
    ("Pythia-12B", "pythia-12b", "surrogate $\\rho{=}.25$", "surrogate", 0.133),
    ("", "pythia-12b", "drop", "drop", 0.159),
    ("", "pythia-12b", "merge", "merge", 0.159),
]

def main():
    # 1. data TSVs
    collect_results.main()
    cells = load_tsv(HERE / "paper_assets/tables/cells.tsv")
    audit = load_tsv(HERE / "paper_assets/tables/audit.tsv")
    cmap, amap = cell_map(cells), audit_map(audit)

    # 2. figures (make_figures) -> paper_assets/figures -> paper/Figures
    reports = [d for d in (make_figures._load(p) for p in
                           sorted((HERE / "runs").glob("*/report.json"))) if d]
    xtra = {p.parent.name: json.loads(p.read_text())
            for p in sorted((HERE / "runs").glob("*/extra_bench.json"))}
    recs = make_figures.collapse_records(HERE / "runs")
    print(f"[paper_assets] {len(recs)} collapse runs, {len(reports)} reports, "
          f"{len(xtra)} extended sidecars")
    figs_dir = HERE / "paper_assets/figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    for fn in (make_figures.fig1_quality_compression,
               make_figures.fig2_capability_cliff,
               make_figures.fig3_seed_stability,
               make_figures.fig4_recovery,
               make_figures.fig5_efficiency):
        fn(recs, figs_dir)
    make_figures.fig6_extended(cells, figs_dir)
    for p in sorted(figs_dir.glob("*.pdf")):
        shutil.copy2(p, PAPER / "Figures" / p.name)
        print(f"[paper_assets] copied {p.name} -> paper/Figures")

    # 3. paper tables
    table_control_metrics(cells, reports)
    table_agg("table_headline", CAP_HEADLINE, HEADLINE, cells,
              collapse_models=False)
    table_agg("table_crossarch", CAP_CROSSARCH, CROSSARCH, cells, mmlu_pct=False,
              tabcolsep="3pt", colspec="@{}llrrrr@{}")
    table_outputs(cmap, amap)
    table_quality(amap)
    table_usable(cells, cmap, amap)
    table_extended(xtra)

    # self-check: every paper asset exists and carries content
    for stem in ("control_metrics", "headline", "crossarch", "outputs",
                 "quality", "usable", "extended"):
        p = PAPER / "Tables" / f"table_{stem}.tex"
        assert p.exists() and p.stat().st_size > 400, f"missing/empty {p}"
    assert len(list(figs_dir.glob("*.pdf"))) >= 6, "figure suite incomplete"
    print("[paper_assets] OK: data, figures, and 7 tables regenerated")


if __name__ == "__main__":
    main()





