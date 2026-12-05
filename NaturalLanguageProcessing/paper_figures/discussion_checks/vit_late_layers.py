# late-layer sharpening in the ViTs: where do the queries END UP?  a fixed point that blends few keys and sits far from the key mean
# = a few specific tokens; one that blends many keys near the mean = the global average.  reads the vision databases only
import pickle, numpy as np
ROOT = "/Users/victor/Desktop/isef/ImageDetection/landscapes"
SETS = ["imagenet", "gaussian_noise-5", "frost-5", "textures"]
for t in ["deit_small", "deit3_small", "vit_b16_in1k", "vit_b16_in21k", "untied_large"]:
    out = {}
    for name in SETS:
        db = pickle.load(open(f"{ROOT}/{t}-landscapes_centred/db_{name}.pkl", "rb"))
        r = {}
        for s in ["entropy_start", "k90_start/N", "k90_end/N", "dist_start", "dist_end", "largest_basin"]:
            def val(d):
                if "/" in s: return np.nanmean(d[s.split("/")[0]] / d["N"])
                return np.nanmean(d[s])
            r[s] = np.array([np.nanmean([val(db[l][h]) for h in db[l]]) for l in sorted(db)])
        out[name] = r; del db
    f = lambda v: " ".join(f"{x:5.2f}" for x in v)
    print(f"\n{t}                 layer " + " ".join(f"{i:5d}" for i in range(12)))
    for s in out["imagenet"]:
        print(f"  {s:14s} clean      {f(out['imagenet'][s])}")
        for name in SETS[1:]:
            print(f"  {'':14s} {name[:10]:10s} {f(out[name][s] / out['imagenet'][s])}")
