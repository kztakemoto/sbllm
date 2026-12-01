"""Run the figure scripts and export the figures of the paper as vector EPS into figs_ir/eps
(or $EPS_OUTDIR), named as in the paper (fig1, fig2, figS1-figS8).

EPS (PostScript) cannot represent transparency, so converters rasterize any
figure that uses alpha. Here each figure script is run as is; whenever it
saves a PDF, the same figure is also written as EPS after every translucent
colour is blended onto the white background (alpha -> opaque colour).
"""
import os, runpy, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.collections import Collection
from matplotlib.text import Text

plt.rcParams["ps.fonttype"] = 42      # embed TrueType fonts (text stays text)

OUTDIR = os.environ.get("EPS_OUTDIR", "figs_ir/eps")
NAMES = [  # (prefix of the PDF written by the scripts, EPS name)
    ("fig1_main", "fig1"),
    ("fig6_nstar_vs_size", "fig2"),
    ("figS_thr_sweep", "figS1"),
    ("fig3_nstar_G_vs_N_social", "figS2"),
    ("figS2_nstar_G_vs_N_machine", "figS3"),
    ("fig4_nstar_length_control", "figS4"),
    ("fig5_nstar_G_vs_size", "figS5"),
    ("figS6_api.", "figS6"),
    ("figS7_moe", "figS7"),
    ("figS8_beta_validation", "figS8"),
]
# fig_nstar.py first: it writes figs_ir/nstar_cells.csv, which fig_main.py reads
SCRIPTS = ["fig_nstar.py", "fig_main.py", "nstar_thr_sweep.py", "fig_moe.py",
           "fig_beta_validation.py"]


def _blend(rgba, alpha=None, bg=(1, 1, 1)):
    r, g, b, a = to_rgba(rgba)
    if alpha is not None:
        a = a * alpha
    if a == 0:
        return (0, 0, 0, 0)
    return tuple(a * c + (1 - a) * w for c, w in zip((r, g, b), bg)) + (1.0,)


def _blend_array(arr, alpha):
    arr = np.atleast_2d(np.asarray(arr, dtype=float))
    if arr.size == 0:
        return arr
    return np.array([_blend(tuple(c), alpha) for c in arr])


def flatten_alpha(fig):
    for art in fig.findobj():
        al = art.get_alpha() if hasattr(art, "get_alpha") else None
        if isinstance(art, Line2D):
            art.set_color(_blend(art.get_color(), al))
            for get, set_ in (("get_markerfacecolor", "set_markerfacecolor"),
                              ("get_markeredgecolor", "set_markeredgecolor")):
                c = getattr(art, get)()
                if not (isinstance(c, str) and c == "none"):
                    getattr(art, set_)(_blend(c, al))
            art.set_alpha(None)
        elif isinstance(art, Collection):
            # get_facecolor() of collections and patches already includes alpha
            art.set_facecolor(_blend_array(art.get_facecolor(), None))
            art.set_edgecolor(_blend_array(art.get_edgecolor(), None))
            art.set_alpha(None)
        elif isinstance(art, Patch):
            art.set_facecolor(_blend(art.get_facecolor(), None))
            art.set_edgecolor(_blend(art.get_edgecolor(), None))
            art.set_alpha(None)
        elif isinstance(art, Text):
            art.set_color(_blend(art.get_color(), al))
            art.set_alpha(None)


_orig = Figure.savefig


def savefig(self, fname, *args, **kw):
    out = _orig(self, fname, *args, **kw)
    base = os.path.basename(str(fname))
    if base.endswith(".pdf"):
        for prefix, name in NAMES:
            if base.startswith(prefix):
                flatten_alpha(self)
                kw.pop("dpi", None)
                _orig(self, os.path.join(OUTDIR, name + ".eps"), *args,
                      format="eps", **kw)
                print("wrote", name + ".eps", "from", base)
    return out


Figure.savefig = savefig

if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)
    for s in SCRIPTS:
        sys.argv = [s]
        runpy.run_path(s, run_name="__main__")
        plt.close("all")
