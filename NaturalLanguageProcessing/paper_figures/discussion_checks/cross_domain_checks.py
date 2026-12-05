# checks for the discussion section, from the saved statistics of all 15 models. prints only
import pandas as pd, numpy as np, glob, os, warnings
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
V = "/Users/victor/Desktop/isef/ImageDetection/landscapes"; L = "/Users/victor/Desktop/isef/NaturalLanguageProcessing/landscapes"
VT = ["tied", "untied", "tied_large", "untied_large", "deit_small", "deit3_small", "vit_b16_in1k", "vit_b16_in21k"]
LT = ["tied", "untied", "tied_large", "untied_large", "marian", "marian_big", "nllb"]
pd.set_option("display.width", 250)

# ---------- 1. do the key readings and the query readings move together? one cell = model x set x layer (x attention type)
cells = []
for t in VT:
    for fn in ["ood_stats", "c_stats"]:
        d = pd.read_csv(f"{V}/{t}-landscapes_centred/{fn}.csv"); d = d[~d.set.str.endswith("_null")]
        d["cell"] = "V|" + t + "|" + d.set + "|" + d.layer.astype(str); d["domain"] = "vision"; d["model"] = t
        cells.append(d[["domain", "model", "cell", "spec", "auc", "significant"]])
for t in LT:
    for fn, part in [("fragmentation_adjusted_inrange_stats", "enc"), ("fragmentation_trained_stats", "cross"), ("language_trained_stats", "enc"), ("language_trained_stats", "cross")]:
        d = pd.read_csv(f"{L}/{t}-landscapes_centred/{fn}.csv"); d = d[d.part == part]
        d["cell"] = "L|" + t + "|" + fn[:4] + "|" + part + "|" + d.set + "|" + d.layer.astype(str); d["domain"] = "language"; d["model"] = t
        cells.append(d[["domain", "model", "cell", "spec", "auc", "significant"]])
C = pd.concat(cells)
A = C.pivot_table(index=["domain", "model", "cell"], columns="spec", values="auc") - 0.5
S = C.pivot_table(index=["domain", "model", "cell"], columns="spec", values="significant", aggfunc="first").astype(bool)
print("1. agreement between readings over all cells (model x set x layer)")
print("   pair                                   expect   domain    cells  spearman | both significant: n, share w expected sign")
for a, b, same in [("averaging_ratio", "effective_basins", True), ("averaging_ratio", "largest_basin", False), ("averaging_ratio", "entropy_start", False),
                   ("sym_separation", "entropy_start", False), ("sym_separation", "effective_basins", True), ("entropy_start", "effective_basins", False)]:
    for dom in ["language", "vision"]:
        x, y = A.loc[dom][a], A.loc[dom][b]; ok = x.notna() & y.notna()
        both = ok & S.loc[dom][a] & S.loc[dom][b]
        agree = ((np.sign(x[both]) == np.sign(y[both])) == same).mean()
        print(f"   {a:16s} vs {b:17s} {'same' if same else 'opposite':8s} {dom:9s} {ok.sum():5d}  {spearmanr(x[ok], y[ok])[0]:+.2f}    | {both.sum():5d}  {agree:.2f}")

# ---------- 2. how many heads sit below the averaging boundary (ratio < 1), baseline vs shifted
print("\n2. share of heads w averaging ratio < 1 (head means)")
for t in VT:
    m = pd.read_csv(f"{V}/{t}-landscapes_centred/metrics_by_head.csv")
    base = "cifar10" if "cifar10" in set(m.set) else "imagenet"
    f = lambda sets: (m[m.set.isin(sets)].groupby(["set", "layer", "head"]).averaging_ratio.mean() < 1).groupby("set").mean()
    ds = [s for s in m.set.unique() if s not in (base, base + "_null") and "-" not in s]
    r = f(ds); s5 = f([s for s in m.set.unique() if s.endswith("-5")]); s1 = f([s for s in m.set.unique() if s.endswith("-1")])
    print(f"   vision {t:14s} clean {f([base]).iloc[0]:.2f} | datasets " + " ".join(f"{k[:9]} {v:.2f}" for k, v in r.items()) + f" | strength 1 {s1.mean():.2f} | strength 5 {s5.mean():.2f} (" + " ".join(f"{k.split('-')[0][:6]} {v:.2f}" for k, v in s5.items()) + ")")
for t in LT:
    m = pd.read_csv(f"{L}/{t}-landscapes_centred/metrics_by_head.csv")
    for part in ["enc", "cross"]:
        g = (m[m.part == part].groupby(["set", "layer", "head"]).averaging_ratio.mean() < 1).groupby("set").mean()
        print(f"   language {t:13s} {part:5s} english {g['english']:.2f} | cut-up {np.mean([g[k] for k in g.index if k.startswith('frag')]):.2f} | foreign {np.mean([g[k] for k in ['fr', 'it', 'da', 'fi']]):.2f}")

# ---------- 3. vision: entropy AUC by layer, far datasets and strength 5 (where do reversals sit)
print("\n3. vision, attention entropy AUC by layer (0.50 = no change; below = sharper)")
for t in VT:
    o = pd.read_csv(f"{V}/{t}-landscapes_centred/ood_stats.csv"); c = pd.read_csv(f"{V}/{t}-landscapes_centred/c_stats.csv")
    far = o[o.set.isin(["textures", "inaturalist", "svhn"]) & (o.spec == "entropy_start")].groupby("layer").auc.mean()
    s5 = c[(c.severity == 5) & (c.spec == "entropy_start")].groupby("layer").auc.mean()
    print(f"   {t:14s} far datasets " + " ".join(f"{v:.2f}" for v in far) + "\n   " + " " * 14 + " strength 5   " + " ".join(f"{v:.2f}" for v in s5))

# ---------- 4. graded response: mean distance of the AUC from 0.50 over all readings and layers
print("\n4. vision, mean |AUC - 0.50| over readings and layers")
for t in VT:
    o = pd.read_csv(f"{V}/{t}-landscapes_centred/ood_stats.csv"); c = pd.read_csv(f"{V}/{t}-landscapes_centred/c_stats.csv")
    o = o[o.spec != "N"]; c = c[c.spec != "N"]
    d = (o.auc - 0.5).abs().groupby(o.set).mean().sort_values()
    s = (c.auc - 0.5).abs().groupby(c.severity).mean()
    print(f"   {t:14s} datasets: " + " ".join(f"{k[:10]} {v:.2f}" for k, v in d.items()) + " | strength 1-5: " + " ".join(f"{v:.2f}" for v in s))
