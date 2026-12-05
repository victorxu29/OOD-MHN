# tied vs untied on the same normal English sentence: where one attention step leaves each query (pink x)
# compared w where the query ends up if the update is repeated (red diamond)
# run:  python tied_untied_figure.py enc 1
import sys, os, numpy as np
from tied_untied_paths import load, HERE
import plotly.graph_objects as go
from plotly.subplots import make_subplots
PART, LAYER = sys.argv[1], int(sys.argv[2])
MODELS = [("MHN-Tied-seq2seq", "Tied small"), ("MHN-Untied-seq2seq", "Untied small")]
G = [load(nb)[0] for nb, _ in MODELS]

def left_after_one(L):
    T = L["traj"]
    return np.median(np.linalg.norm(T[-1] - T[1], axis=0) / np.maximum(np.linalg.norm(T[-1] - T[0], axis=0), 1e-12))

# same sentence for both models. for every candidate sentence take each model's head closest to that model's
# median "share of the path left after one step", and keep the sentence where both are typical and both slices are readable
rng = np.random.default_rng(0)
cand = {}
for s in rng.choice(300, 40, replace=False):
    row = []
    for g in G:
        Ls = [g["landscape"]("english", PART, LAYER, h, int(s), max_paths=40) for h in range(g["CONFIG"]["n_heads"])]
        row.append([(left_after_one(L), g["slice_plane"](L)[3], L) for L in Ls if np.ndim(L["fixed_points"]) == 2])
    if 12 <= row[0][0][2]["net"].N <= 20: cand[int(s)] = row
med = [np.median([v[0] for row in cand.values() for v in row[m]]) for m in range(2)]
medk = [np.median([v[1] for row in cand.values() for v in row[m]]) for m in range(2)]
best = None
for s, row in cand.items():
    picks = [min((v for v in row[m] if v[1] >= medk[m]), key=lambda v: abs(v[0] - med[m]), default=None) for m in range(2)]
    if None in picks: continue
    score = sum(abs(p[0] - med[m]) for m, p in enumerate(picks))
    if best is None or score < best[0]: best = (score, s, picks)
_, sentence, picks = best
print(f"{PART} layer {LAYER}, sentence {sentence}: median share left after one step tied {med[0]:.2f}, untied {med[1]:.2f}; median slice {medk[0]:.2f}, {medk[1]:.2f}")

fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}] * 2], horizontal_spacing=0.0)
for col, ((nb, title), g, (left, kept, L)) in enumerate(zip(MODELS, G, picks), start=1):
    S, T, E, lift, kept = g["energy_slice"](L)
    h = E.shape[0] // 2
    corners = {(-1, -1): E[:h, :h].mean(), (1, -1): E[:h, h:].mean(), (-1, 1): E[h:, :h].mean(), (1, 1): E[h:, h:].mean()}
    ex, ey = min(corners, key=corners.get)
    show = col == 1
    fig.add_trace(go.Surface(x=S, y=T, z=E, colorscale="Viridis", opacity=0.8, showscale=False), 1, col)
    s, t, e = lift(L["X"])
    fig.add_trace(go.Scatter3d(x=s, y=t, z=e, mode="markers", marker=dict(size=4, color="white", line=dict(width=1.5, color="black")), name="keys", showlegend=show), 1, col)
    for q in L["draw"]:
        s, t, e = lift(L["traj"][:, :, q].T)
        fig.add_trace(go.Scatter3d(x=s, y=t, z=e, mode="lines", line=dict(width=5, color="orange"), name="query paths", showlegend=show and q == 0), 1, col)
    s, t, e = lift(L["traj"][1][:, list(L["draw"])])
    fig.add_trace(go.Scatter3d(x=s, y=t, z=e, mode="markers", marker=dict(size=4.5, color="#ff2fd0", symbol="x"), name="after one step (attention)", showlegend=show), 1, col)
    s, t, e = lift(L["fixed_points"])
    fig.add_trace(go.Scatter3d(x=s, y=t, z=e, mode="markers", marker=dict(size=7, color="red", symbol="diamond"), name="fixed points", showlegend=show), 1, col)
    steps = np.median((np.linalg.norm(np.diff(L["traj"], axis=0), axis=1) > 1e-6).sum(0))
    fig.add_annotation(text=f"<b>{title}</b><br>{left:.0%} of the path left after one step, {steps:.0f} steps to converge<br>{L['fixed_points'].shape[1]} fixed points, slice shows {kept:.0%} of the paths",
                       xref="paper", yref="paper", x=(col - 0.5) / 2, y=1.0, xanchor="center", yanchor="top", showarrow=False, font=dict(size=15, family="Times New Roman"))
    axis = dict(title="", showticklabels=False, backgroundcolor="white", gridcolor="#dddddd")
    fig.update_scenes(xaxis=axis, yaxis=axis, zaxis=dict(title="", backgroundcolor="white", gridcolor="#dddddd"), aspectmode="cube",
                      camera=dict(eye=dict(x=1.25 * ex, y=1.25 * ey, z=1.0), center=dict(x=0, y=0, z=-0.15)), row=1, col=col)
    print(f"  {title}: head {L and [h for h in range(g['CONFIG']['n_heads'])][0]}.. left {left:.2f} steps {steps:.0f} fixed points {L['fixed_points'].shape[1]} slice {kept:.2f} | {' '.join(L['pieces'])}")
fig.update_layout(width=1200, height=560, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="white", font=dict(family="Times New Roman", size=13),
                  legend=dict(orientation="h", x=0.5, xanchor="center", y=0.0, yanchor="bottom"))
out = f"{HERE}/landscape_tied_vs_untied_{PART}{LAYER}"
fig.write_image(out + ".pdf"); fig.write_image(out + ".png", scale=2); print("saved", out)
