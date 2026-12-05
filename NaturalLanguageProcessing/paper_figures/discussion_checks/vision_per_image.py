# per image: output confidence + landscape readings by layer, for the clean set, every other dataset and every corruption at strength 5
# reads the vision databases only (nothing in ImageDetection is written); saves one small file per model here
import pickle, glob, os, sys, numpy as np, torch
ROOT = "/Users/victor/Desktop/isef/ImageDetection/landscapes"
OUT = os.path.dirname(os.path.abspath(__file__))
SPECS = ["entropy_start", "k90/N", "rho_start", "effective_basins", "largest_basin", "averaging_ratio", "sym_separation"]
for folder in sorted(glob.glob(f"{ROOT}/*-landscapes_centred")):
    tag = os.path.basename(folder).replace("-landscapes_centred", "")
    if os.path.exists(f"{OUT}/vision_{tag}.pkl"): continue
    res = {}
    for path in sorted(glob.glob(f"{folder}/db_*.pkl")):
        name = os.path.basename(path)[3:-4]
        if name[-2] == "-" and name[-1] != "5": continue           # corruptions: strength 5 only
        db = pickle.load(open(path, "rb"))
        vals = np.full((len(SPECS), len(db), 150), np.nan)          # reading x layer x image, mean over heads (and tokens)
        for li, layer in enumerate(sorted(db)):
            per_head = {s: [] for s in SPECS}
            for head in db[layer]:
                d = db[layer][head]
                for s in SPECS:
                    v = d["k90_start"] / d["N"] if s == "k90/N" else d[s]
                    per_head[s].append(np.nanmean(v, axis=1) if v.ndim == 2 else v)
            for si, s in enumerate(SPECS):
                v = np.nanmean(np.stack(per_head[s]), axis=0); vals[si, li, :len(v)] = v
        p = torch.load(f"{folder}/preds_{name}.pt", weights_only=False)
        prob = torch.softmax(p["logits"].float(), -1)
        res[name] = dict(vals=vals, conf=prob.max(-1).values.numpy(), pred=prob.argmax(-1).numpy(), label=np.asarray(p["labels"]))
        del db
        print(tag, name, "done", flush=True)
    pickle.dump(dict(specs=SPECS, sets=res), open(f"{OUT}/vision_{tag}.pkl", "wb"))
