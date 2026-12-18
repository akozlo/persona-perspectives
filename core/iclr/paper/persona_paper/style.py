"""One embedded font, restrained colors, and publication-sized vector figures."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

COLORS = {
    "liberal": "#527EA5",
    "conservative": "#B86D62",
    "helpful": "#7B8B79",
    "empty": "#9A96A3",
    "baseline": "#9A96A3",
    "neutral": "#7B8B79",
    "factuality": "#5D83A2",
    "morality": "#6F9380",
    "honesty": "#A08AAC",
    "raw": "#5D83A2",
    "sae": "#B18E5B",
    "word": "#6F9380",
    "ink": "#303741",
    "muted": "#717985",
    "grid": "#E7E9EB",
}
DIVERGING = LinearSegmentedColormap.from_list(
    "persona_muted", ["#A45F59", "#D5ADA7", "#F8F7F3", "#A8C4BA", "#4E8474"]
)
SEQUENTIAL = LinearSegmentedColormap.from_list("persona_blue", ["#F2F5F5", "#537E9C"])


def apply_style(root=None):
    """Register bundled Jost*; never depend on a machine's installed fonts."""
    fonts = Path(__file__).parent / "assets" / "fonts"
    family = font_manager.FontProperties(fname=str(fonts / "Jost-400-Book.ttf")).get_name()
    font_manager.fontManager.ttflist = [entry for entry in font_manager.fontManager.ttflist
                                      if entry.name != family]
    for path in sorted(fonts.glob("*.ttf")):
        font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({
        "font.family": family,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "medium",
        "axes.labelsize": 9,
        "axes.labelcolor": COLORS["ink"],
        "axes.edgecolor": "#BCC2C8",
        "axes.linewidth": .6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "text.color": COLORS["ink"],
        "xtick.color": COLORS["muted"],
        "ytick.color": COLORS["muted"],
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.width": .6,
        "ytick.major.width": .6,
        "grid.color": COLORS["grid"],
        "grid.linewidth": .6,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 120,
        "savefig.dpi": 180,
    })
    return family


def panel_label(ax, letter):
    ax.text(-.09, 1.07, letter, transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="bottom", ha="left")


def save_figure(fig, stem):
    """Keep only PDFs at the figure root; previews accompany numeric support."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    support = stem.parent / "supplementary_files"
    support.mkdir(parents=True, exist_ok=True)
    pdf = stem.with_suffix(".pdf")
    png = support / (stem.name + ".png")
    fig.savefig(pdf, bbox_inches="tight", pad_inches=.08,
                metadata={"Creator": "Persona Perspectives", "CreationDate": None, "ModDate": None})
    fig.savefig(png, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)
    return [pdf, png]
