# does the landscape shift only when the model loses confidence?  per image, from vision_<model>.pkl (made by vision_per_image.py)
import pickle, glob, os, numpy as np
from scipy.stats import spearmanr, mannwhitneyu
HERE = os.path.dirname(os.path.abspath(__file__))
VT = ["tied", "untied", "tied_large", "untied_large", "deit_small", "deit3_small", "vit_b16_in1k", "vit_b16_in21k"]
R = ["averaging_ratio", "effective_basins", "largest_basin", "k90/N", "entropy_start"]
auc = lambda a, b: mannwhitneyu(a, b).statistic / (len(a) * len(b)) if len(a) >= 8 else np.nan
print("AUC of shifted images against clean images, split by whether the shifted image is at least as confident as the median clean image")
print("(0.50 = no difference)   n = shifted images in each group, pooled over the sets\n")
for kind in ["far datasets", "corruptions, strength 5"]:
    print(kind)
    print(f"  {'model':14s} {'clean conf':>10s} {'shifted conf':>12s} | {'n conf':>6s} {'n unconf':>8s} | " + " | ".join(f"{r[:15]:>15s}" for r in R) + "   (confident / unconfident)")
    for t in VT:
        D = pickle.load(open(f"{HERE}/vision_{t}.pkl", "rb")); specs, sets = D["specs"], D["sets"]
        base = "cifar10" if "cifar10" in sets else "imagenet"
        val = lambda name, r: np.nanmean(sets[name]["vals"][specs.index(r)], axis=0)          # mean over layers -> one number per image
        c0 = np.median(sets[base]["conf"])
        names = [n for n in sets if n.endswith("-5")] if kind.startswith("corr") else [n for n in sets if n in ("textures", "inaturalist", "svhn", "openimage_o")]
        conf = np.concatenate([sets[n]["conf"] for n in names]); hi = conf >= c0
        out = []
        for r in R:
            v = np.concatenate([val(n, r) for n in names]); b = val(base, r)
            out.append(f"{auc(v[hi], b):.2f} / {auc(v[~hi], b):.2f}")
        print(f"  {t:14s} {c0:10.2f} {np.median(conf):12.2f} | {hi.sum():6d} {(~hi).sum():8d} | " + " | ".join(f"{o:>15s}" for o in out))
    print()
print("corruptions at strength 5: images the model gets WRONG while at least as confident as the median clean image, against their own clean versions (paired)")
print(f"  {'model':14s} {'n':>4s} | share where the reading moved toward consolidation: averaging ratio down, effective basins down, largest basin up, k90/N up")
for t in VT:
    D = pickle.load(open(f"{HERE}/vision_{t}.pkl", "rb")); specs, sets = D["specs"], D["sets"]
    base = "cifar10" if "cifar10" in sets else "imagenet"; c0 = np.median(sets[base]["conf"])
    val = lambda name, r: np.nanmean(sets[name]["vals"][specs.index(r)], axis=0)
    rows = {r: [] for r in R}; n = 0; allrows = {r: [] for r in R}
    for name in [n_ for n_ in sets if n_.endswith("-5")]:
        s = sets[name]; m = (s["pred"] != s["label"]) & (s["conf"] >= c0); n += m.sum()
        for r in R:
            d = val(name, r) - val(base, r); rows[r] += list(d[m]); allrows[r] += list(d)
    f = lambda d, sign: np.mean(np.sign(d) == sign) if len(d) else np.nan
    print(f"  {t:14s} {n:4d} | {f(rows['averaging_ratio'], -1):.2f}  {f(rows['effective_basins'], -1):.2f}  {f(rows['largest_basin'], 1):.2f}  {f(rows['k90/N'], 1):.2f}"
          f"   (all images: {f(allrows['averaging_ratio'], -1):.2f}  {f(allrows['effective_basins'], -1):.2f}  {f(allrows['largest_basin'], 1):.2f}  {f(allrows['k90/N'], 1):.2f})")
print("\nwithin shifted sets: Spearman(confidence, reading) over images, median over the far datasets and strength-5 corruptions")
for t in VT:
    D = pickle.load(open(f"{HERE}/vision_{t}.pkl", "rb")); specs, sets = D["specs"], D["sets"]
    val = lambda name, r: np.nanmean(sets[name]["vals"][specs.index(r)], axis=0)
    names = [n for n in sets if n.endswith("-5") or n in ("textures", "inaturalist", "svhn", "openimage_o")]
    print(f"  {t:14s} " + "  ".join(f"{r[:15]} {np.median([spearmanr(sets[n]['conf'], val(n, r))[0] for n in names]):+.2f}" for r in R))
