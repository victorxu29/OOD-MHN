# energy landscape figure for the paper, vision version of NaturalLanguageProcessing/paper_figures/energy_landscape_figure.py:
# one head, three inputs side by side. uses the notebook's own code (cells are run from the .ipynb, nothing is rewritten)
# run:  python energy_landscape_figure.py MHN-GViT-B16 6 paired defocus_blur-5 contrast-5
#           -> clean | defocus | contrast, the SAME image in all three
#       python energy_landscape_figure.py MHN-GViT-B16-224 6 sets ssb_hard openimage_o textures
#           -> three datasets, a different image in each (there is no "same image" in another dataset)
# add skip=79,12 to leave out images that should not be printed (the pick is otherwise automatic)
import sys, os, json, io, contextlib, pickle, numpy as np
NB, LAYER, MODE = sys.argv[1], int(sys.argv[2]), sys.argv[3]
NAMES = [a for a in sys.argv[4:] if not a.startswith("skip=")]
SKIP = {int(i) for a in sys.argv[4:] if a.startswith("skip=") for i in a[5:].split(",")}     # image numbers not to use (e.g. skip=79)
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(f"{HERE}/../notebooks")
src = ["".join(c["source"]) for c in json.load(open(NB + ".ipynb"))["cells"] if c["cell_type"] == "code"]
g = {}
with contextlib.redirect_stdout(io.StringIO()):
    for i in range(3):                                           # model, image sets, recording + checks
        exec(src[i], g)
    exec(src[3].split("# check FastMHN")[0].split("# One file per set")[0], g)   # the measuring functions, w/o loading every database
    exec(src[6], g)                                              # slice_plane ... energy_slice, thumbnail
import plotly.graph_objects as go
from plotly.subplots import make_subplots
OUT, TAG, ID = g["OUT"], g["TAG"], g.get("ID", "cifar10")
PANELS = ([ID] if MODE == "paired" else []) + NAMES
PRETTY = {"imagenet": "Clean image", "cifar10": "Clean image", "ssb_hard": "SSB-hard", "ninco": "NINCO", "openimage_o": "OpenImage-O",
          "inaturalist": "iNaturalist", "textures": "Textures", "cifar100": "CIFAR-100", "svhn": "SVHN", "fashion_mnist": "Fashion-MNIST"}
CNAME = {"gaussian_noise": "Gaussian noise", "defocus_blur": "Defocus blur", "frost": "Frost", "contrast": "Contrast", "jpeg_compression": "JPEG compression"}
def title(name):
    return PRETTY[name] if name in PRETTY else f"{CNAME[name.rsplit('-', 1)[0]]}, strength {name.rsplit('-', 1)[1]}"
db = {n: pickle.load(open(f"{OUT}/db_{n}.pkl", "rb"))[LAYER] for n in dict.fromkeys(PANELS + [ID])}

# the notebook keeps one set of recorded activations at a time (2 GB on the base models). here only one layer is
# needed, so each set is recorded once and only that layer is kept
_logs = {}
def layer_logs(name):
    if name not in _logs:
        logs = g["record_set"](g["model"], g["SETS"][name])
        _logs[name] = {"h": {LAYER: logs["h"][LAYER]}, "out": {LAYER: logs["out"][LAYER]}}
    return _logs[name]
g["load_logs"] = layer_logs

# how the example is picked, so it is typical and not just the prettiest one (same idea as the language figure):
#  paired: every head + image of this layer, ranked by how close its change in effective basins (corrupted / clean)
#          is to the layer's median change, for all corruptions shown at once. the 30 closest are tried.
#  sets:   the head whose median effective basins on each set, relative to clean, is closest to the layer's typical
#          ratios. then for each set the 30 images closest to that head's median for the set are tried.
#  in both: of the 30, the one whose 2D slice shows the most of the query paths (in its worst panel) is drawn
eb = lambda n, h: db[n][h]["effective_basins"].astype(float)
def draw_set(cands):
    best = None
    for c in cands[:30]:
        Ls = [g["landscape"](n, LAYER, h, im, max_paths=40) for n, h, im in c]
        slices = [g["energy_slice"](L) for L in Ls]
        kept = min(s[4] for s in slices)
        if best is None or kept > best[0]:
            best = (kept, c, Ls, slices)
    return best
if MODE == "paired":
    rows = []
    for h in db[ID]:
        ch = np.stack([eb(n, h) / eb(ID, h) for n in NAMES])                 # (corruptions, images)
        rows += [(h, im, *ch[:, im]) for im in range(ch.shape[1])]
    rows = np.array(rows); ok = np.isfinite(rows[:, 2:]).all(1) & ~np.isin(rows[:, 1], list(SKIP)); rows = rows[ok]
    med = np.median(rows[:, 2:], axis=0)
    rows = rows[np.argsort(np.abs(np.log(rows[:, 2:] / med)).sum(1))]
    kept, pick, Ls, slices = draw_set([[(n, int(h), int(im)) for n in PANELS] for h, im, *_ in rows])
    head = pick[0][1]
    print(f"{TAG} layer {LAYER}: median change in effective basins " + ", ".join(f"{n} {m:.2f}x" for n, m in zip(NAMES, med))
          + f"; picked head {head}, image {pick[0][2]} (worst slice holds {kept:.0%})")
else:
    ratio = np.array([[np.nanmedian(eb(n, h)) / np.nanmedian(eb(ID, h)) for n in NAMES] for h in db[ID]])
    head = int(np.argmin(np.abs(np.log(ratio / np.median(ratio, axis=0))).sum(1)))
    Ls, slices, pick, kept = [], [], [], 1.0
    for n in NAMES:
        v = eb(n, head); order = [im for im in np.argsort(np.abs(v - np.nanmedian(v))) if im not in SKIP]
        k, c, L, s = draw_set([[(n, head, int(im))] for im in order])
        Ls += L; slices += s; pick += c; kept = min(kept, k)
    print(f"{TAG} layer {LAYER}: head {head} (median effective basins on clean {np.nanmedian(eb(ID, head)):.2f}; relative to clean: "
          + ", ".join(f"{n} {r:.2f}x" for n, r in zip(NAMES, ratio[head])) + f"), worst slice holds {kept:.0%}")

fig = make_subplots(rows=1, cols=3, specs=[[{"type": "scene"}] * 3], horizontal_spacing=0.0)
zmax = max(s[2].max() for s in slices)
for col, ((name, h, im), L, (S, T, E, lift, k)) in enumerate(zip(pick, Ls, slices), start=1):
    show = col == 1
    # look in from the lowest corner of the surface so a ridge does not sit in front of the basins
    hh = E.shape[0] // 2
    corners = {(-1, -1): E[:hh, :hh].mean(), (1, -1): E[:hh, hh:].mean(), (-1, 1): E[hh:, :hh].mean(), (1, 1): E[hh:, hh:].mean()}
    ex, ey = min(corners, key=corners.get)
    fig.update_scenes(camera=dict(eye=dict(x=1.25 * ex, y=1.25 * ey, z=1.0), center=dict(x=0, y=0, z=-0.15)), row=1, col=col)
    fig.add_trace(go.Surface(x=S, y=T, z=E, colorscale="Viridis", opacity=0.8, showscale=False), 1, col)
    s, t, e = lift(L["X"])
    fig.add_trace(go.Scatter3d(x=s, y=t, z=e, mode="markers", marker=dict(size=2, color="white", opacity=0.75, line=dict(width=1, color="black")),
                               name="keys", showlegend=show), 1, col)
    for q in L["draw"]:
        s, t, e = lift(L["traj"][:, :, q].T)
        fig.add_trace(go.Scatter3d(x=s, y=t, z=e, mode="lines", line=dict(width=4, color="orange"),
                                   name="query paths", showlegend=bool(show and q == L["draw"][0])), 1, col)
    s, t, e = lift(L["traj"][1][:, list(L["draw"])])              # where one update (= the attention step) puts each query
    fig.add_trace(go.Scatter3d(x=s, y=t, z=e, mode="markers", marker=dict(size=3, color="#ff2fd0", symbol="x"),
                               name="after one step (attention)", showlegend=show), 1, col)
    s, t, e = lift(L["fixed_points"])
    fig.add_trace(go.Scatter3d(x=s, y=t, z=e, mode="markers", marker=dict(size=8, color="red", symbol="diamond"),
                               name="fixed points", showlegend=show), 1, col)
    shares = np.bincount(L["labels"]) / len(L["labels"])
    entropy = np.nanmean(db[name][h]["entropy_start"][im])
    note = (f"<b>{title(name)}</b><br>{L['net'].N} keys, {L['fixed_points'].shape[1]} fixed points, "
            f"{1 / np.sum(shares ** 2):.1f} effective basins, entropy {entropy:.2f}")
    fig.add_annotation(text=note, xref="paper", yref="paper", x=(col - 0.5) / 3, y=1.0, xanchor="center", yanchor="top",
                       showarrow=False, font=dict(size=15, family="Times New Roman"))
    # the input image, in the panel's top left corner
    fig.add_layout_image(source=g["thumbnail"](name, im, size=160), xref="paper", yref="paper", x=(col - 1) / 3 + 0.004, y=0.30,
                         xanchor="left", yanchor="top", sizex=0.07, sizey=0.21, sizing="contain", layer="above")
    print(f"  {name:16s} image {im:3d} N={L['net'].N} fixed points={L['fixed_points'].shape[1]} effective basins={1 / np.sum(shares ** 2):.2f} "
          f"largest={shares.max():.2f} entropy={entropy:.3f} slice holds {k:.0%}")
axis = dict(title="", showticklabels=False, backgroundcolor="white", gridcolor="#dddddd")
fig.update_scenes(xaxis=axis, yaxis=axis, zaxis=dict(title="", range=[0, zmax], backgroundcolor="white", gridcolor="#dddddd"),
                  aspectmode="cube",   # same height scale in all three
                  domain_y=[0.0, 0.9])                                                    # room for the titles above the surfaces
fig.update_layout(width=1500, height=500, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="white", font=dict(family="Times New Roman", size=13),
                  legend=dict(orientation="h", x=0.5, xanchor="center", y=0.0, yanchor="bottom"))
out = f"{HERE}/landscape_{TAG}_layer{LAYER}_{'+'.join(n.replace('_', '') for n in NAMES)}"
fig.write_image(out + ".pdf"); fig.write_image(out + ".png", scale=2)
print("saved", out)
