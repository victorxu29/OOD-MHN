# energy landscape figure for the paper: one head, one sentence, three inputs side by side
# (normal English | the same English cut up | the same sentence in the foreign language)
# uses the notebook's own code (cells are run from the .ipynb, nothing in the project is rewritten)
# run:  python energy_landscape_figure.py MHN-Tied-seq2seq cross 1 fr cut
#       python energy_landscape_figure.py MHN-helsinki-reg enc 5 fi language
# last word = which change the example should show:
#   cut       effective basins, cut-up English / normal English
#   language  attention entropy, foreign / cut-up English
import sys, os, json, io, contextlib, pickle, numpy as np
NB, PART, LAYER, LANG, MODE = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(f"{HERE}/../notebooks")
src = ["".join(c["source"]) for c in json.load(open(NB + ".ipynb"))["cells"] if c["cell_type"] == "code"]
g = {}
with contextlib.redirect_stdout(io.StringIO()):
    for i in range(5):                                           # setup, data, cut-up sets, loaders, logs
        exec(src[i].replace('pd.concat(SETS, names=["set", "i"]).to_csv(f"{OUT}/sets.csv")', "pass"), g)
    exec(src[5].split("# One file per set")[0], g)               # the measuring functions, w/o loading every database
    exec(src[12].split("def side_panel")[0], g)                  # slice_plane ... energy_slice
import plotly.graph_objects as go
from plotly.subplots import make_subplots
OUT, TAG = g["OUT"], g["OUT"].rstrip("/").split("/")[-1].replace("-landscapes_centred", "")
NAMES = ["english", f"frag_en({LANG})", LANG]
TITLES = ["Normal English", "Cut-up English", {"fr": "French", "it": "Italian", "da": "Danish", "fi": "Finnish"}[LANG]]
db = {n: pickle.load(open(f"{OUT}/db_{n}.pkl", "rb"))[PART][LAYER] for n in NAMES}

# how the example is picked, so it is typical and not just the prettiest one:
#  1. take every head + sentence of this layer the model was trained to handle (cut-up version at most 58 pieces)
#  2. keep the 30 whose change is closest to the median change, among sentences of 12-20 pieces uncut (readable)
#     and w no unknown-token pieces in any of the three inputs
#  3. of those, take the one whose 2D slice shows the most of the query paths in its worst panel
rows = []
for head in db["english"]:
    en, cut, lang = (db[n][head] for n in NAMES)
    n_en, n_cut = np.nanmax(en["N"], axis=1), np.nanmax(cut["N"], axis=1)
    if MODE == "cut":
        change = cut["effective_basins"] / en["effective_basins"]
    else:
        change = np.nanmean(lang["entropy_start"], axis=1) / np.nanmean(cut["entropy_start"], axis=1)
    rows += [(head, s, n_en[s], n_cut[s], change[s]) for s in range(len(change))]
rows = np.array(rows)
ok = (rows[:, 3] <= 58) & np.isfinite(rows[:, 4])
median = np.median(rows[ok, 4])
pool = rows[ok & (rows[:, 2] >= 12) & (rows[:, 2] <= 20)]
pool = pool[np.argsort(np.abs(pool[:, 4] - median))]
best, tried, used = None, 0, []
for head, sentence, _, _, change in pool:
    if tried == 30: break
    Ls = [g["landscape"](name, PART, LAYER, int(head), int(sentence), max_paths=40) for name in NAMES]
    if any("<unk>" in L["pieces"] for L in Ls): continue        # Helsinki big has no pieces for some accented letters: skip those sentences
    tried += 1; used.append(change)
    slices = [g["energy_slice"](L) for L in Ls]
    kept = min(s[4] for s in slices)
    if best is None or kept > best[0]:
        best = (kept, int(head), int(sentence), change, Ls, slices)
kept, head, sentence, change, Ls, slices = best
what = "effective basins, cut / normal" if MODE == "cut" else "entropy, foreign / cut"
print(f"{TAG} {PART} layer {LAYER} {LANG}: median change in {what} = {median:.2f}x; picked head {head}, sentence {sentence} "
      f"(its change {change:.2f}x, the 30 candidates span {min(used):.2f}-{max(used):.2f}x, worst slice holds {kept:.0%})")

fig = make_subplots(rows=1, cols=3, specs=[[{"type": "scene"}] * 3], horizontal_spacing=0.0)
zmax = max(s[2].max() for s in slices)
for col, (name, L, (S, T, E, lift, k)) in enumerate(zip(NAMES, Ls, slices), start=1):
    show = col == 1
    # look in from the lowest corner of the surface so a ridge does not sit in front of the basins
    h = E.shape[0] // 2
    corners = {(-1, -1): E[:h, :h].mean(), (1, -1): E[:h, h:].mean(), (-1, 1): E[h:, :h].mean(), (1, 1): E[h:, h:].mean()}
    ex, ey = min(corners, key=corners.get)
    fig.update_scenes(camera=dict(eye=dict(x=1.25 * ex, y=1.25 * ey, z=1.0), center=dict(x=0, y=0, z=-0.15)), row=1, col=col)
    fig.add_trace(go.Surface(x=S, y=T, z=E, colorscale="Viridis", opacity=0.8, showscale=False), 1, col)
    s, t, e = lift(L["X"])
    fig.add_trace(go.Scatter3d(x=s, y=t, z=e, mode="markers", marker=dict(size=4, color="white", line=dict(width=1.5, color="black")),
                               name="keys", showlegend=show), 1, col)
    for q in L["draw"]:
        s, t, e = lift(L["traj"][:, :, q].T)
        fig.add_trace(go.Scatter3d(x=s, y=t, z=e, mode="lines", line=dict(width=5, color="orange"),
                                   name="query paths", showlegend=show and q == 0), 1, col)
    s, t, e = lift(L["traj"][1][:, list(L["draw"])])              # where one update (= the attention step) puts each query
    fig.add_trace(go.Scatter3d(x=s, y=t, z=e, mode="markers", marker=dict(size=3.5, color="#ff2fd0", symbol="x"),
                               name="after one step (attention)", showlegend=show), 1, col)
    s, t, e = lift(L["fixed_points"])
    fig.add_trace(go.Scatter3d(x=s, y=t, z=e, mode="markers", marker=dict(size=7, color="red", symbol="diamond"),
                               name="fixed points", showlegend=show), 1, col)
    shares = np.bincount(L["labels"]) / len(L["labels"])
    entropy = np.nanmean(db[name][head]["entropy_start"][sentence])
    note = (f"<b>{TITLES[col - 1]}</b><br>{L['net'].N} keys, {L['fixed_points'].shape[1]} fixed points, "
            f"{1 / np.sum(shares ** 2):.1f} effective basins, entropy {entropy:.2f}")
    fig.add_annotation(text=note, xref="paper", yref="paper", x=(col - 0.5) / 3, y=1.0, xanchor="center", yanchor="top",
                       showarrow=False, font=dict(size=15, family="Times New Roman"))
    print(f"  {name:12s} N={L['net'].N} fixed points={L['fixed_points'].shape[1]} effective basins={1 / np.sum(shares ** 2):.2f} "
          f"largest={shares.max():.2f} entropy={entropy:.3f} slice holds {k:.0%} | {' '.join(L['pieces'])}")
axis = dict(title="", showticklabels=False, backgroundcolor="white", gridcolor="#dddddd")
fig.update_scenes(xaxis=axis, yaxis=axis, zaxis=dict(title="", range=[0, zmax], backgroundcolor="white", gridcolor="#dddddd"),
                  aspectmode="cube")   # same height scale in all three
fig.update_layout(width=1500, height=500, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="white", font=dict(family="Times New Roman", size=13),
                  legend=dict(orientation="h", x=0.5, xanchor="center", y=0.0, yanchor="bottom"))
out = f"{HERE}/landscape_{TAG}_{PART}{LAYER}_{LANG}"
fig.write_image(out + ".pdf"); fig.write_image(out + ".png", scale=2)
print("saved", out)
