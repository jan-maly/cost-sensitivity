import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import matplotlib.cm as cm

# ---------------------------------------------------------------
# CONFIG — tune these to your template
# ---------------------------------------------------------------

# \the\columnwidth for common templates, in inches:
#   IEEEtran (two-column):        ~3.5 in (252 pt)
#   ACM sigconf (two-column):     ~3.33 in (241 pt)
#   LNCS (single-column article): ~4.9 in (347 pt)
# Set this to match your document; when in doubt, run
#   \showthe\columnwidth
# in your LaTeX file and convert pt -> in (1 in = 72.27 pt).
COLUMN_WIDTH_IN = 3.4
FIG_HEIGHT_IN = 2          # kept short so it doesn't dominate the column
DPI = 300

BASE_FONT_SIZE = 8           # matches typical 9-10pt body text at this size
MARKER_MIN, MARKER_MAX = 8, 70   # marker area range (points^2), scaled by num_inliers

SHOW_THRESHOLD_LINE = False  # set True + THRESHOLD_X to reproduce the original vertical guide line
THRESHOLD_X = 0.6

SHOW_WEIGHTED_MEDIAN_LINE = True  # vertical line at the inlier-ratio-weighted median slope

OUTPUT_BASENAME = "slope_fit_single_column"

# ---------------------------------------------------------------


def weighted_median(values, weights):
    """Weighted median: smallest x such that the cumulative weight reaches
    half of the total weight, using the standard sorted-cumsum definition."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cum_weights = np.cumsum(weights)
    cutoff = weights.sum() / 2.0
    idx = np.searchsorted(cum_weights, cutoff)
    idx = min(idx, len(values) - 1)
    return values[idx]


def make_plot(csv_path):
    df = pd.read_csv(csv_path)

    required = {"slope", "r2_inliers", "num_inliers", "inlier_ratio"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    df = df.dropna(subset=["slope", "r2_inliers", "num_inliers", "inlier_ratio"])

    # --- rcParams for LaTeX-friendly, compact typography ---
    plt.rcParams.update({
        "font.size": BASE_FONT_SIZE,
        "font.family": "serif",       # matches typical LaTeX body font
        "axes.titlesize": BASE_FONT_SIZE,
        "axes.labelsize": BASE_FONT_SIZE,
        "xtick.labelsize": BASE_FONT_SIZE - 1,
        "ytick.labelsize": BASE_FONT_SIZE - 1,
        "legend.fontsize": BASE_FONT_SIZE - 1,
        "pdf.fonttype": 42,           # embed fonts properly (no Type 3)
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
    })

    # --- marker size scaling by num_inliers ---
    n = df["num_inliers"].to_numpy(dtype=float)
    if n.max() > n.min():
        sizes = MARKER_MIN + (n - n.min()) / (n.max() - n.min()) * (MARKER_MAX - MARKER_MIN)
    else:
        sizes = np.full_like(n, (MARKER_MIN + MARKER_MAX) / 2)

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, FIG_HEIGHT_IN))

    sc = ax.scatter(
        df["slope"], df["r2_inliers"],
        s=sizes, c=df["inlier_ratio"], cmap="viridis",
        edgecolors="white", linewidths=0.3, alpha=0.9,
    )

    if SHOW_THRESHOLD_LINE:
        ax.axvline(THRESHOLD_X, color="#4c72b0", linewidth=0.8, alpha=0.7)

    if SHOW_WEIGHTED_MEDIAN_LINE:
        wm = weighted_median(df["slope"], df["inlier_ratio"])
        ax.axvline(wm, color="#d55e00", linewidth=1.0, linestyle="--",
                   label=f"Weighted median slope = {wm:.2f}")
        ax.legend(loc="lower right", frameon=False, handlelength=1.2,
          borderaxespad=0.2, labelspacing=0.3, fontsize=BASE_FONT_SIZE - 2)

    ax.set_xlabel("Slope")
    ax.set_ylabel(r"Inlier $R^2$")
    ax.set_title("Slope vs. fit among inliers", pad=4)

    cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.06)
    cbar.set_label("Inlier ratio", size=BASE_FONT_SIZE - 1)
    cbar.ax.tick_params(labelsize=BASE_FONT_SIZE - 2)

    ax.tick_params(direction="out", length=2.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.4)

    pdf_path = f"{OUTPUT_BASENAME}.pdf"
    png_path = f"{OUTPUT_BASENAME}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    make_plot(sys.argv[1])