# how each reading changes w the number of keys on NORMAL English, sentence by sentence
# (the earlier version of this check used metrics_by_head.csv, which has one row per head and no spread in N, so it was wrong)
# for every head: slope of log(reading) on log(pieces) over the 300 test sentences of 12-47 pieces; reported as the change for 2x the keys
import pickle, numpy as np, sys
ROOT = "/Users/victor/Desktop/isef/NaturalLanguageProcessing/landscapes"
T = ["tied", "untied", "tied_large", "untied_large", "marian", "marian_big", "nllb"]
S = ["entropy_start", "k90/N", "rho_start", "one_step_gap", "dist_start", "averaging_ratio", "sym_separation", "effective_basins", "largest_basin", "n_fixed_points"]
for part in ["cross", "enc"]:
    print(f"\n{part}: change for 2x the keys (median over heads), then Spearman(N, reading) median over heads")
    print(f"{'':17s}" + " ".join(f"{t[:12]:>13s}" for t in T))
    out = {s: [] for s in S}
    for t in T:
        db = pickle.load(open(f"{ROOT}/{t}-landscapes_centred/db_english.pkl", "rb"))[part]
        res = {s: [] for s in S}
        for layer in db:
            for head in db[layer]:
                d = db[layer][head]
                N = np.nanmax(d["N"], axis=1)
                ok = (N >= 12) & (N <= 47)
                for s in S:
                    if s == "k90/N": v = np.nanmean(d["k90_start"] / d["N"], axis=1)
                    else:
                        v = d[s]; v = np.nanmean(v, axis=1) if v.ndim == 2 else v
                    m = ok & np.isfinite(v) & (v > 0)
                    if m.sum() < 50: continue
                    res[s].append(np.polyfit(np.log(N[m]), np.log(v[m]), 1)[0])
        for s in S: out[s].append(f"{2 ** np.median(res[s]):.2f}x" if res[s] else "  -  ")
        del db
    for s in S: print(f"{s:17s}" + " ".join(f"{v:>13s}" for v in out[s]))
