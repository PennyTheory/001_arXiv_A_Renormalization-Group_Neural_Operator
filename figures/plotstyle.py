"""Journal figure style: clean, colour-blind-safe, vector output, no overlapping text.
constrained_layout is used everywhere to prevent label/element collisions."""
import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe-Ito colour-blind-safe palette
C = dict(rgno="#0072B2", rgno_untied="#D55E00", fno="#009E73",
         fno_diss="#56B4E9", unet="#CC79A7", dns="#000000", ref="#666666")
LABEL = dict(rgno="RG-NO (ours)", rgno_untied="RG-NO untied (ablation)",
             fno="FNO", fno_diss="FNO + dissipation", unet="U-Net", dns="DNS")


def setup():
    mpl.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 600,
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "lines.linewidth": 1.8,
        "legend.frameon": False, "figure.constrained_layout.use": True,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, path):
    fig.savefig(path + ".png")
    fig.savefig(path + ".pdf")
    plt.close(fig)
