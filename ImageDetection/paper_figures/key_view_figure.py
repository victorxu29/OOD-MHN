# top-down key view for the paper: the centred keys of one head, clean vs one corruption (the SAME image),
# for two models side by side. the companion of energy_landscape_figure.py: that one shows the surface, this
# one looks straight down on it, so what the corruption does to the keys themselves can be seen
# run:  python key_view_figure.py frost-5 MHN-Untied-ViT:10 MHN-GViT-B16:10
# add skip=MHN-GViT-B16:79,12 to leave out images that should not be printed
# uses the notebooks' own code (cells are run from the .ipynb). only ONE image per panel goes through the model
import sys, os, json, io, contextlib, pickle, numpy as np, torch
CORR = sys.argv[1]
MODELS = [(a.split(":")[0], int(a.split(":")[1])) for a in sys.argv[2:] if not a.startswith("skip=")]
SKIP = {a[5:].split(":")[0]: {int(i) for i in a[5:].split(":")[1].split(",")} for a in sys.argv[2:] if a.startswith("skip=")}
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(f"{HERE}/../notebooks")
CNAME = {"gaussian_noise": "Gaussian noise", "defocus_blur": "Defocus blur", "frost": "Frost", "contrast": "Contrast", "jpeg_compression": "JPEG compression"}
PRETTY = {"untied": "Untied small", "tied": "Tied small", "untied_large": "Untied large", "tied_large": "Tied large", "deit_small": "DeiT-S",
          "deit3_small": "DeiT-III-S", "vit_b16_in1k": "ViT-B/16 1k", "vit_b16_in21k": "ViT-B/16 21k"}
ctitle = f"{CNAME[CORR.rsplit('-', 1)[0]]}, strength {CORR.rsplit('-', 1)[1]}"

def nearest(X):
    # distance from each key to its nearest other key
    G = X.T @ X; sq = np.diag(G); D2 = sq[:, None] + sq[None, :] - 2 * G
    np.fill_diagonal(D2, np.inf)
    return np.sqrt(np.maximum(D2.min(axis=1), 0))

def extract(nb, layer):
    src = ["".join(c["source"]) for c in json.load(open(nb + ".ipynb"))["cells"] if c["cell_type"] == "code"]
    g = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(3):                                           # model, image sets, recording + checks
            exec(src[i], g)
        exec(src[3].split("# check FastMHN")[0].split("# One file per set")[0], g)   # the measuring functions, w/o loading every database
        exec(src[6], g)                                              # thumbnail
    OUT, TAG, ID, beta = g["OUT"], g["TAG"], g.get("ID", "cifar10"), g["beta"]
    db = {n: pickle.load(open(f"{OUT}/db_{n}.pkl", "rb"))[layer] for n in (ID, CORR)}
    # the example: the head + image whose change in key separation AND in effective basins is closest to the
    # layer's median change, so it is typical and not just the prettiest one
    rows = []
    for h in db[ID]:
        ks = db[CORR][h]["sym_separation"] / db[ID][h]["sym_separation"]
        eb = db[CORR][h]["effective_basins"] / db[ID][h]["effective_basins"]
        rows += [(h, im, ks[im], eb[im]) for im in range(len(ks))]
    rows = np.array(rows, float); rows = rows[np.isfinite(rows).all(1) & ~np.isin(rows[:, 1], list(SKIP.get(nb, ())))]
    med = np.median(rows[:, 2:], axis=0)
    head, im = rows[np.argmin(np.abs(np.log(rows[:, 2:] / med)).sum(1))][:2].astype(int)
    print(f"{TAG} layer {layer}: median change, key separation {med[0]:.2f}x, effective basins {med[1]:.2f}x; picked head {head}, image {im}")
    MHN = g.get("FastMHN", g["MHN"])
    panels = []
    for name in (ID, CORR):
        with contextlib.redirect_stdout(io.StringIO()):
            logs = g["record_set"](g["model"], torch.utils.data.Subset(g["SETS"][name], [int(im)]))      # just this one image
        X, Xi = g["get_mhn_inputs"](logs, layer, head, 0)
        net = MHN(beta, X)
        final, steps, _ = net.run(Xi, max_steps=g["MAX_STEPS"])
        done = steps < g["MAX_STEPS"]
        fixed, labels = g["merge_fixed_points"](final[:, done], radius=g["merge_radius"](X))
        shares = np.bincount(labels) / len(labels)
        sep = g["sym_separation"](X)
        saved = db[name][head]["sym_separation"][im]                  # must be the number in the database
        assert abs(sep - saved) < 1e-3 * abs(saved) + 1e-6, (sep, saved)
        panels.append(dict(name=name, net=net, X=X, fixed=fixed, shares=shares, sep=sep, eb=1 / np.sum(shares ** 2),
                           thumb=g["thumbnail"](name, int(im), size=160)))
        print(f"  {name:10s} N={X.shape[1]} key separation={sep:.3f} fixed points={fixed.shape[1]} effective basins={1 / np.sum(shares ** 2):.2f} "
              f"largest={shares.max():.2f} averaging ratio={db[name][head]['averaging_ratio'][im]:.2f} median nearest-key distance={np.median(nearest(X)):.2f}")
    # one plane for both panels: the two directions the clean AND corrupted keys spread most in. both sets of keys are
    # already centred on their own mean, so the origin is the keys' mean in both
    U = np.linalg.svd(np.concatenate([p["X"] for p in panels], axis=1), full_matrices=False)[0][:, :2]
    pts = np.concatenate([U.T @ np.concatenate([p["X"], p["fixed"]], axis=1) for p in panels], axis=1)
    r = 1.15 * np.abs(pts).max()
    S, T = np.meshgrid(np.linspace(-r, r, 121), np.linspace(-r, r, 121))
    for p in panels:
        E = p["net"].energy(U @ np.stack([S.ravel(), T.ravel()])).reshape(S.shape)
        p.update(E=E - E.min(), keys=U.T @ p["X"], fp=U.T @ p["fixed"], nn=nearest(p["X"]))
        p["in_plane"] = np.sum((U.T @ p["X"]) ** 2) / np.sum(p["X"] ** 2)
        del p["net"]
    print(f"  the plane holds {panels[0]['in_plane']:.0%} (clean) and {panels[1]['in_plane']:.0%} (corrupted) of the keys' spread")
    return dict(tag=TAG, layer=layer, head=head, r=r, panels=panels)

data = [extract(nb, layer) for nb, layer in MODELS]

import plotly.graph_objects as go
from plotly.subplots import make_subplots
n = len(data)
WIDTH, HEIGHT, MARGIN = 1500, 660, dict(l=45, r=10, t=78, b=50)
PLOT_W, PLOT_H = WIDTH - MARGIN["l"] - MARGIN["r"], HEIGHT - MARGIN["t"] - MARGIN["b"]
fig = make_subplots(rows=2, cols=2 * n, row_heights=[0.74, 0.26], vertical_spacing=0.11, horizontal_spacing=0.012,
                    specs=[[{}] * (2 * n), [{"colspan": 2}, None] * n])
for m, d in enumerate(data):
    zmax = max(p["E"].max() for p in d["panels"])
    for j, p in enumerate(d["panels"]):
        col = 2 * m + j + 1
        ax = np.linspace(-d["r"], d["r"], 121)
        fig.add_trace(go.Contour(x=ax, y=ax, z=p["E"], zmin=0, zmax=zmax, colorscale="Viridis", opacity=0.85, showscale=False, ncontours=14,
                                 line=dict(width=0.4, color="rgba(255,255,255,0.5)")), 1, col)
        show = m == 0 and j == 0
        fig.add_trace(go.Scatter(x=p["keys"][0], y=p["keys"][1], mode="markers", name="keys", showlegend=show,
                                 marker=dict(size=5, color="white", line=dict(width=0.8, color="black"))), 1, col)
        # fixed points: the bigger the diamond, the more of the queries end there
        fig.add_trace(go.Scatter(x=p["fp"][0], y=p["fp"][1], mode="markers", name="fixed points (size = share of queries)", showlegend=show,
                                 marker=dict(size=9 + 22 * np.sqrt(p["shares"]), color="red", symbol="diamond", line=dict(width=1, color="white"))), 1, col)
        fig.update_xaxes(range=[-d["r"], d["r"]], showticklabels=False, showgrid=False, zeroline=False, constrain="domain", row=1, col=col)
        fig.update_yaxes(range=[-d["r"], d["r"]], showticklabels=False, showgrid=False, zeroline=False, constrain="domain",
                         scaleanchor=f"x{col if col > 1 else ''}", row=1, col=col)
        dom_x = fig.layout[f"xaxis{col if col > 1 else ''}"].domain; dom_y = fig.layout[f"yaxis{col if col > 1 else ''}"].domain
        # the panel is drawn square inside its slot, so work out where the square really sits (for the image and the title)
        side = min((dom_x[1] - dom_x[0]) * PLOT_W, (dom_y[1] - dom_y[0]) * PLOT_H)
        dom_x = [(dom_x[0] + dom_x[1]) / 2 - side / 2 / PLOT_W, (dom_x[0] + dom_x[1]) / 2 + side / 2 / PLOT_W]
        dom_y = [(dom_y[0] + dom_y[1]) / 2 - side / 2 / PLOT_H, (dom_y[0] + dom_y[1]) / 2 + side / 2 / PLOT_H]
        note = (f"<b>{'Clean image' if j == 0 else ctitle}</b><br>key separation {p['sep']:.2f}, {p['eb']:.1f} effective basins")
        fig.add_annotation(text=note, xref="paper", yref="paper", x=(dom_x[0] + dom_x[1]) / 2, y=dom_y[1] + 0.005, xanchor="center", yanchor="bottom",
                           showarrow=False, font=dict(size=14, family="Times New Roman"))
        # the input image, in whichever corner of the panel has the fewest keys under it
        pts = np.concatenate([p["keys"], p["fp"]], axis=1) / d["r"]
        cx, cy = min([(-1, -1), (1, -1), (-1, 1), (1, 1)], key=lambda c: np.sum((pts[0] * c[0] > 0.45) & (pts[1] * c[1] > 0.45)))
        fig.add_layout_image(source=p["thumb"], xref="paper", yref="paper", x=dom_x[0] + 0.003 if cx < 0 else dom_x[1] - 0.003,
                             y=dom_y[0] + 0.006 if cy < 0 else dom_y[1] - 0.006, xanchor="left" if cx < 0 else "right",
                             yanchor="bottom" if cy < 0 else "top", sizex=0.055, sizey=0.155, sizing="contain", layer="above")
    # under the pair: what key separation measures, each key's distance to its nearest other key
    hcol = 2 * m + 1
    top = max(p["nn"].max() for p in d["panels"])
    for j, (p, colour, label) in enumerate(zip(d["panels"], ["#8a8a8a", "#1f6fd0"], ["clean", ctitle.split(",")[0].lower()])):
        fig.add_trace(go.Histogram(x=p["nn"], xbins=dict(start=0, end=top * 1.0001, size=top / 28), marker_color=colour, opacity=0.6,
                                   name=label, showlegend=m == 0), 2, hcol)
        fig.add_vline(x=float(np.median(p["nn"])), line=dict(color=colour, width=2, dash="dash"), row=2, col=hcol)
    fig.update_xaxes(title_text="distance from each key to its nearest key (dashed: median)", title_font=dict(size=13), range=[0, top * 1.02], row=2, col=hcol)
    fig.update_yaxes(title_text="keys", title_font=dict(size=13), row=2, col=hcol)
    left = fig.layout[f"xaxis{2 * m + 1 if m else ''}"].domain[0]; right = fig.layout[f"xaxis{2 * m + 2}"].domain[1]
    fig.get_subplot(2, hcol).xaxis.domain = [left + 0.025, right - 0.02]       # keep the two histograms apart
    fig.add_annotation(text=f"<b>{PRETTY.get(d['tag'], d['tag'])}</b>, layer {d['layer']}, {d['panels'][0]['X'].shape[1]} keys", xref="paper", yref="paper",
                       x=(left + right) / 2, y=1.095, xanchor="center", yanchor="bottom", showarrow=False, font=dict(size=17, family="Times New Roman"))
fig.update_layout(width=WIDTH, height=HEIGHT, margin=MARGIN, paper_bgcolor="white", plot_bgcolor="white", barmode="overlay",
                  font=dict(family="Times New Roman", size=13), legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.115, yanchor="top"))
out = f"{HERE}/keys_{CORR.replace('_', '')}_" + "+".join(f"{d['tag']}_layer{d['layer']}" for d in data)
fig.write_image(out + ".pdf"); fig.write_image(out + ".png", scale=2)
print("saved", out)
