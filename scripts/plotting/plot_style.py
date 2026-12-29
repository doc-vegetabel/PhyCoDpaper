"""Unified Nature Communications publication figure style & 6-model color palette."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA_FROZEN = ROOT / "metrics" / "nrel5mw_core"
OUT_P1 = ROOT / "metrics" / "six_model_benchmark" / "derivatives_and_efficiency"
OUT_P2 = ROOT / "metrics" / "six_model_benchmark" / "comparators"
OUT_P3 = ROOT / "metrics" / "cross_blade_iea10_15_22mw"
FIG_OUT = ROOT / "outputs" / "figures"
FIG_MAIN = FIG_OUT / "main"
FIG_SI = FIG_OUT / "si"
FIG_MAIN.mkdir(parents=True, exist_ok=True)
FIG_SI.mkdir(parents=True, exist_ok=True)

SEEDS = [20240515, 20240516, 20240517]
REP_SEED = 20240517

# Ordered consistently across ALL figures: 5 strictly causal models first, non-causal 1D-FNO* last
MODELS_6 = ["PhyCoD", "PhyCNN", "RT", "DeepONet", "RL", "1D-FNO"]
MODELS_CAUSAL_FIRST = ["PhyCoD", "PhyCNN", "RT", "DeepONet", "RL", "1D-FNO"]

MODEL_LABELS = {
    "Ref": "Ref. (BeamDyn)",
    "EB": "EB baseline",
    "PhyCoD": "PhyCoD",
    "1D-FNO": "1D-FNO*",
    "PhyCNN": "PhyCNN",
    "RT": "RT",
    "DeepONet": "DeepONet",
    "RL": "RL",
}

# Strictly preserves existing paper palette for Ref/PhyCoD/RT/RL/EB and adds 3 high-contrast distinct hues
PALETTE = {
    "Ref": "#171717",        # Black
    "PhyCoD": "#0066CC",     # Royal blue (hero)
    "1D-FNO": "#7B3294",     # Deep violet
    "PhyCNN": "#E66101",     # Vivid burnt orange
    "RT": "#D62728",         # Crimson red
    "DeepONet": "#008B8B",   # Dark teal
    "RL": "#B8860B",         # Dark goldenrod
    "EB": "#008A3B",         # Forest green
}

LINESTYLES = {
    "Ref": "-",
    "PhyCoD": (0, (5.5, 1.8)),
    "1D-FNO": (0, (3.2, 1.4, 1.0, 1.4)),
    "PhyCNN": (0, (2.2, 1.3)),
    "RT": (0, (1.1, 1.3)),
    "DeepONet": (0, (4.5, 1.5, 1.0, 1.5, 1.0, 1.5)),
    "RL": (0, (6.0, 1.6, 1.4, 1.6)),
    "EB": (0, (4.5, 1.8)),
}

MARKERS = {
    "PhyCoD": "o",
    "1D-FNO": "s",
    "PhyCNN": "^",
    "RT": "D",
    "DeepONet": "v",
    "RL": "P",
    "EB": "X",
}

FROZEN_MAP = {
    "PhyCoD": "phycod",
    "RT": "residual_transformer",
    "RL": "residual_lstm",
}
COMPARATOR_MAP = {
    "1D-FNO": "fno1d",
    "PhyCNN": "phycnn",
    "DeepONet": "deeponet",
}


def apply_nc_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 10.2,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "xtick.labelsize": 9.4,
        "ytick.labelsize": 9.4,
        "legend.fontsize": 9.0,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.70,
        "ytick.major.width": 0.70,
        "xtick.minor.width": 0.50,
        "ytick.minor.width": 0.50,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "grid.color": "#DCDCDC",
        "grid.linewidth": 0.55,
        "grid.linestyle": "-",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "hatch.linewidth": 0.65,
    })


def make_bar_legend_handles(models=MODELS_6, hatch_density: str = "////") -> list:
    """Build bar-chart legend patches with dense diagonal hatching on non-causal 1D-FNO*."""
    from matplotlib.patches import Patch
    handles = []
    for m in models:
        hatch = hatch_density if m == "1D-FNO" else None
        handles.append(
            Patch(
                facecolor=PALETTE[m], edgecolor="#1F1F1F", linewidth=0.55,
                alpha=0.90, hatch=hatch, label=MODEL_LABELS[m],
            )
        )
    return handles


def style_box_axes(ax, grid_axis: str = "y", minor_grid: bool = False) -> None:
    """Enclosed thin frame, subtle light-gray grid, inward ticks."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.75)
        sp.set_color("#222222")
    ax.tick_params(which="both", top=True, right=True, direction="in", color="#222222")
    if grid_axis:
        ax.grid(True, which="major", axis=grid_axis, color="#E2E2E2", linewidth=0.55, zorder=0)
        if minor_grid:
            ax.grid(True, which="minor", axis=grid_axis, color="#F0F0F0", linewidth=0.40, zorder=0)
    ax.set_axisbelow(True)


def add_panel_label(ax, letter: str, dx: float = -0.10, dy: float = 1.06) -> None:
    ax.text(
        dx, dy, letter, transform=ax.transAxes,
        fontsize=12.8, fontweight="bold", va="bottom", ha="left", color="#111111",
    )


def load_nrel_prediction(split: str, model: str, seed: int, case_name: str) -> dict:
    """Load saved NREL 5-MW prediction .npz for any of the 6 models."""
    if model in FROZEN_MAP:
        split_dir = {
            "main31": "01_main31",
            "continuation20s": "04_continuation20s",
            "engineering9_A": "02_engineering9_A",
        }[split]
        p = DATA_FROZEN / split_dir / FROZEN_MAP[model] / f"seed_{seed}" / f"{case_name}_prediction.npz"
    else:
        p = OUT_P2 / "runs" / COMPARATOR_MAP[model] / f"seed_{seed}" / "predictions" / split / f"{case_name}_prediction.npz"
    d = np.load(p)
    return {
        "time": np.asarray(d["time"], dtype=np.float64),
        "u_pred": np.asarray(d["u_pred"], dtype=np.float64),
        "u_ref": np.asarray(d["u_teacher"], dtype=np.float64),
        "u_eb": np.asarray(d["u_base_static"], dtype=np.float64),
    }


def second_deriv(arr: np.ndarray, dt: float = 0.01) -> np.ndarray:
    v = np.gradient(arr, dt, axis=0, edge_order=2)
    return np.gradient(v, dt, axis=0, edge_order=2)


def save_fig_pair(fig, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = out_dir / f"{stem}.pdf"
    png_p = out_dir / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[SAVED] {pdf_p.name} & {png_p.name}", flush=True)
    return pdf_p, png_p
