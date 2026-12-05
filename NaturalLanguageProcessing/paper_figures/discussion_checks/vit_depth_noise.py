# by layer, clean vs Gaussian noise strength 5: attention distance (how far away the attended patches are),
# entropy, effective basins, largest basin.  reads the vision databases only
import pickle, numpy as np
ROOT = "/Users/victor/Desktop/isef/ImageDetection/landscapes"
for t in ["deit3_small", "vit_b16_in1k", "vit_b16_in21k", "tied_large", "untied_large"]:
    base = "imagenet"
    out = {}
    for name in [base, "gaussian_noise-5", "textures"]:
        db = pickle.load(open(f"{ROOT}/{t}-landscapes_centred/db_{name}.pkl", "rb"))
        r = {}
        for s in ["attn_dist_start", "entropy_start", "effective_basins", "largest_basin", "sym_separation"]:
            r[s] = [np.nanmean([np.nanmean(db[l][h][s]) if s in db[l][h] else np.nan for h in db[l]]) for l in sorted(db)]
        out[name] = r; del db
    print(f"\n{t}")
    f = lambda v, d=2: " ".join(f"{x:6.{d}f}" for x in v)
    print("  layer                       " + " ".join(f"{i:6d}" for i in range(12)))
    for s in ["attn_dist_start", "entropy_start", "effective_basins", "largest_basin"]:
        print(f"  {s:16s} clean      {f(out[base][s])}")
        for name in ["gaussian_noise-5", "textures"]:
            print(f"  {'':16s} {name[:10]:10s} {f(np.array(out[name][s]) / np.array(out[base][s]))}  (ratio)")
