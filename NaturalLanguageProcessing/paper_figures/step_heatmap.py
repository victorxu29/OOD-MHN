# heatmaps for 5.2 and 5.3: how one reading changes at the cut step or the language step, layer by layer, for all seven models
# left panel = encoder w length taken out, right panel = cross-attention vs the same sentence uncut
# only pairs of at most 58 pieces, each cell is the mean over the four cut strengths
# run:  python step_heatmap.py entropy_start cut        (reading, then cut or language)
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

SPEC = sys.argv[1] if len(sys.argv) > 1 else "entropy_start"
# two readings w a comma = one per panel, e.g. entropy_start,effective_basins (encoder, cross)
SPECS = SPEC.split(",") * 2 if "," not in SPEC else SPEC.split(",")
ROOT = "../landscapes"
MODELS = [("tied", "Tied small"), ("untied", "Untied small"), ("tied_large", "Tied large"), ("untied_large", "Untied large"),
          ("marian", "Helsinki base"), ("marian_big", "Helsinki big"), ("nllb", "NLLB-200")]
STEP = sys.argv[2] if len(sys.argv) > 2 else "cut"       # "cut" or "language"
PANELS = {"cut": [("enc", "fragmentation_adjusted_inrange_stats", "Encoder (length taken out)"),
                  ("cross", "fragmentation_trained_stats", "Cross-attention (vs. the same sentence uncut)")],
          # language step: the foreign sentence vs English cut to the same number of pieces
          "language": [("enc", "language_trained_stats", "Encoder (foreign vs. cut-up English, equal pieces)"),
                       ("cross", "language_trained_stats", "Cross-attention (foreign vs. cut-up English, equal pieces)")]}[STEP]
NAMES = {"entropy_start": "attention entropy", "effective_basins": "effective basins", "largest_basin": "largest basin share",
         "averaging_ratio": "averaging ratio"}
LIMIT = 1.5            # colours stop at x1.5 and x1/1.5, the numbers in the cells are not clipped

def grid(part, fn, spec):
    # change[model, layer], and whether at least 3 of the 4 languages are significant in that cell
    change, sig = np.full((len(MODELS), 12), np.nan), np.zeros((len(MODELS), 12), bool)
    for r, (tag, _) in enumerate(MODELS):
        d = pd.read_csv(f"{ROOT}/{tag}-landscapes_centred/{fn}.csv")
        d = d[(d.part == part) & (d.spec == spec)]
        for layer, x in d.groupby("layer"):
            change[r, layer], sig[r, layer] = x.change.mean(), x.significant.sum() >= 3
    return change, sig

# blue = lower, red = higher, gray = no change
cmap = LinearSegmentedColormap.from_list("bgr", ["#2a78d6", "#f0efec", "#e34948"])
cmap.set_bad("white")
norm = TwoSlopeNorm(0, -np.log(LIMIT), np.log(LIMIT))

plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(11, 2.9), sharey=True, constrained_layout=True)
for ax, (part, fn, title), spec in zip(axes, PANELS, SPECS):
    change, sig = grid(part, fn, spec)
    if "," in SPEC: title = f"{NAMES.get(spec, spec).capitalize()}: {title[0].lower() + title[1:]}"
    im = ax.imshow(np.log(change), cmap=cmap, norm=norm, aspect="auto")
    for r in range(change.shape[0]):
        for c in range(12):
            if np.isnan(change[r, c]): continue
            txt = f"{change[r, c]:.2f}" if sig[r, c] else f"({change[r, c]:.2f})"
            ax.text(c, r, txt, ha="center", va="center", fontsize=7, color="#1a1a19")
    ax.set_title(title, fontsize=9)
    ax.set_xticks(range(12)); ax.set_xlabel("layer")
    ax.set_yticks(range(len(MODELS))); ax.set_yticklabels([n for _, n in MODELS])
    # white gaps between cells, thicker lines between the three groups of models
    ax.set_xticks(np.arange(-.5, 12), minor=True); ax.set_yticks(np.arange(-.5, len(MODELS)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5); ax.tick_params(which="both", length=0)
    for y in (3.5, 5.5): ax.axhline(y, color="#1a1a19", linewidth=0.8)
    for s in ax.spines.values(): s.set_visible(False)
    print(title); print(pd.DataFrame(change, index=[n for _, n in MODELS]).round(2).to_string(na_rep=""))
ticks = [1 / 1.5, 0.8, 1, 1.25, 1.5]
bar = fig.colorbar(im, ax=axes, ticks=np.log(ticks), shrink=0.9, pad=0.01)
bar.ax.set_yticklabels([f"{t:.2f}x" for t in ticks]); bar.outline.set_visible(False)
bar.set_label("change" if "," in SPEC else f"change in {NAMES.get(SPEC, SPEC)}")
out = f"{STEP}_step_{SPEC.replace('/', '_').replace(',', '+')}"
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=200)
print("saved", out)
