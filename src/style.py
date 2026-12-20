"""One chart style for every figure: validated categorical slots, quiet axes."""
import matplotlib.pyplot as plt

ARM_COLORS = {"control": "#8c8c8c", "mens": "#257de0", "womens": "#f47230"}
ARM_LABELS = {"control": "No email", "mens": "Men's email", "womens": "Women's email"}
ARMS = ["control", "mens", "womens"]
INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"


def apply() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": GRID, "axes.labelcolor": QUIET, "axes.titlecolor": INK,
        "xtick.color": QUIET, "ytick.color": QUIET, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False,
    })
