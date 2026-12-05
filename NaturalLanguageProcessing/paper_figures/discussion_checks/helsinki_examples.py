# sample outputs of Helsinki base on foreign input, for a table that shows the copying
# picks, per language, short sentences whose copy share is closest to that language's median (typical, not the most striking)
import json, io, os, re, contextlib, pickle, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir("/Users/victor/Desktop/isef/NaturalLanguageProcessing/notebooks")
cells = ["".join(c["source"]) for c in json.load(open("MHN-helsinki-reg.ipynb"))["cells"] if c["cell_type"] == "code"]
cells[3] = cells[3].replace('pd.concat(SETS, names=["set", "i"]).to_csv(f"{OUT}/sets.csv")', "pass")
g = {}
with contextlib.redirect_stdout(io.StringIO()):
    for c in cells[:4]: exec(c, g)
model, tok = g["model"].to("mps"), g["tok"]
w = lambda s: re.findall(r"[^\W\d_]+", str(s).lower())
out = {}
for name in ["english", "fr", "it", "da", "fi"]:
    hyps = []
    with torch.no_grad():
        for s, tg, sl, tl in g["make_loader"](name):
            sm = (torch.arange(s.shape[1])[None] < sl[:, None]).to("mps")
            hyps += tok.batch_decode(model.generate(input_ids=s.to("mps"), attention_mask=sm, num_beams=1, do_sample=False, max_new_tokens=100), skip_special_tokens=True)
    src, ref = list(g["SETS"][name]["source"]), list(g["SETS"][name]["spanish"])
    cp = np.array([np.mean([x in set(w(t)) for x in w(h)]) if w(h) else np.nan for h, t in zip(hyps, src)])
    out[name] = dict(src=src, ref=ref, hyp=hyps, copy=cp)
pickle.dump(out, open(f"{HERE}/helsinki_examples.pkl", "wb"))
for name in ["fr", "it", "da", "fi"]:
    o = out[name]; med = np.nanmedian(o["copy"])
    short = [i for i in range(300) if 30 <= len(o["src"][i]) <= 62 and len(o["hyp"][i]) <= 75]
    best = sorted(short, key=lambda i: abs(o["copy"][i] - med))[:4]
    print(f"\n{name}: median copy share {med:.2f}, mean {np.nanmean(o['copy']):.2f}")
    for i in best:
        print(f"  [{i}] copy {o['copy'][i]:.2f}\n     IN : {o['src'][i]}\n     OUT: {o['hyp'][i]}\n     EN : {out['english']['src'][i]}\n     ES*: {out['english']['hyp'][i]}")
