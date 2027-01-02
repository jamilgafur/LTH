"""Shared figure style, ported from poison_analysis/apso/plotting.py.

Three modes: draft (sans 10pt whitegrid, 300dpi PNG), IEEE production (Times
serif 8pt, 600dpi PNG + vector PDF, Type 42 embedding), and proposal (Times
10pt at the UIowa proposal's 6.14in text width; SVG text as paths so
\\includesvg renders identically anywhere). IEEE_MODE / PROPOSAL_MODE are set
by --ieee / --proposal on the plot scripts.
"""
import os

import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt
import seaborn as sns

IEEE_MODE = False  # set by --ieee in the plot scripts
PROPOSAL_MODE = False  # set by --proposal in the plot scripts
PROPOSAL_WIDTH_IN = 6.14  # letterpaper minus the proposal's 30mm margins


def configure_plot_style():
    """Sets consistent publication-quality styling across all figures."""
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.title_fontsize": 9.5,
        "figure.titlesize": 13.5,
        "figure.titleweight": "bold",
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.8,
        "axes.axisbelow": True,
        "grid.color": "#EEEEEE",
        "grid.linestyle": "--",
        "grid.alpha": 0.7
    })
    if IEEE_MODE:
        # IEEE: Times family, 8pt base, TrueType (Type 42) font embedding so text
        # stays editable and passes IEEE Xplore's font checks.
        plt.rcParams.update({
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
            "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
            "xtick.labelsize": 7, "ytick.labelsize": 7,
            "legend.fontsize": 7, "legend.title_fontsize": 7,
            "figure.titlesize": 9,
            "pdf.fonttype": 42, "ps.fonttype": 42,
        })
    if PROPOSAL_MODE:
        # Proposal: Times 10pt (the body font); SVG text as paths so the
        # template's \includesvg cannot lose the fonts.
        plt.rcParams.update({
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
            "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
            "xtick.labelsize": 9, "ytick.labelsize": 9,
            "legend.fontsize": 9, "legend.title_fontsize": 9,
            "figure.titlesize": 11,
            "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path",
        })


def bar_label_size():
    """Value-label font size on bars/annotations (matches poison_analysis)."""
    return 6.5 if IEEE_MODE else 8


def save_figure(fig, filename):
    """Saves PNG always (300dpi draft / 600dpi otherwise); vector PDF in IEEE
    and proposal modes.

    filename may carry any extension; both outputs are written next to it.
    """
    stem = os.path.splitext(filename)[0]
    out_dir = os.path.dirname(stem)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(f"{stem}.png", dpi=600 if IEEE_MODE or PROPOSAL_MODE else 300,
                bbox_inches="tight")
    fig.savefig(f"{stem}.svg", bbox_inches="tight")
    if IEEE_MODE or PROPOSAL_MODE:
        fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def add_suptitle(fig, text, y=0.98):
    """Draft-mode 'Figure N: ...' banner. Suppressed in IEEE mode."""
    if not IEEE_MODE:
        fig.suptitle(text, y=y)


def ieee_size(n_panels, ieee_h, draft_w_per_panel=7.8, draft_h=6.2, ieee_width=7.16):
    """Figure size helper: IEEE text width (7.16in) in production, the proposal's
    6.14in text width in proposal mode, roomy drafts otherwise."""
    if PROPOSAL_MODE:
        return PROPOSAL_WIDTH_IN, ieee_h
    if IEEE_MODE:
        return ieee_width, ieee_h
    return draft_w_per_panel * n_panels, draft_h
