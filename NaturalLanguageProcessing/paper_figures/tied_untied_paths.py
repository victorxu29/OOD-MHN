# tied vs untied: how far one attention step gets a query, how many steps the rest takes,
# and how much of the query paths a 2D slice can show.  scratch-style check, prints only
import sys, os, json, io, contextlib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(f"{HERE}/../notebooks")
def load(nb):
    src = ["".join(c["source"]) for c in json.load(open(nb + ".ipynb"))["cells"] if c["cell_type"] == "code"]
    g = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(5): exec(src[i].replace('pd.concat(SETS, names=["set", "i"]).to_csv(f"{OUT}/sets.csv")', "pass"), g)
        exec(src[5].split("# One file per set")[0], g); exec(src[12].split("def side_panel")[0], g)
    return g, src
if __name__ == "__main__":
    g, src = load("MHN-Tied-seq2seq")
    print([l for l in src[5].split("\n") if "one_step_gap" in l or "dist_start" in l][:6])
    rng = np.random.default_rng(0)
    for nb in (sys.argv[1:] or ["MHN-Tied-seq2seq", "MHN-Untied-seq2seq", "MHN-Tied-large-seq2seq", "MHN-Untied-large-seq2seq"]):
        g, _ = load(nb); C = g["CONFIG"]
        for part in ["enc", "cross"]:
            kept, first, steps, dims = [], [], [], []
            for s in rng.choice(300, 15, replace=False):
                for layer in range(C["n_layers"]):
                    for head in range(C["n_heads"]):
                        L = g["landscape"]("english", part, layer, head, int(s))
                        if np.ndim(L["fixed_points"]) < 2 or L["fixed_points"].shape[1] == 0: continue    # no query converged
                        kept.append(g["slice_plane"](L)[3])
                        T = L["traj"]                                  # (steps, d, queries)
                        total = np.linalg.norm(T[-1] - T[0], axis=0); one = np.linalg.norm(T[1] - T[0], axis=0)
                        left = np.linalg.norm(T[-1] - T[1], axis=0)
                        first.append(np.median(left / np.maximum(total, 1e-12)))   # share of the way still to go after one step
                        d = np.diff(T, axis=0); moved = np.linalg.norm(d, axis=1) > 1e-6
                        steps.append(np.median(moved.sum(0)))
                        P = T.transpose(1, 0, 2).reshape(T.shape[1], -1); P = P - P.mean(1, keepdims=True)
                        sv = np.linalg.svd(P, compute_uv=False) ** 2
                        dims.append(sv.sum() ** 2 / (sv ** 2).sum())                 # effective number of directions the paths use
            print(f"{nb:26s} {part:5s} n={len(kept):4d} slice holds {np.mean(kept):.2f} (median {np.median(kept):.2f}) | "
                  f"left after one step {np.mean(first):.2f} | steps {np.mean(steps):.1f} | path dimensions {np.mean(dims):.2f}", flush=True)
