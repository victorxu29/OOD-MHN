# does Helsinki base copy foreign input through to the output?  share of output words that also appear in the input sentence
import json, io, os, re, contextlib, numpy as np, torch
os.chdir("/Users/victor/Desktop/isef/NaturalLanguageProcessing/notebooks")
cells = ["".join(c["source"]) for c in json.load(open("MHN-helsinki-reg.ipynb"))["cells"] if c["cell_type"] == "code"]
cells[3] = cells[3].replace('pd.concat(SETS, names=["set", "i"]).to_csv(f"{OUT}/sets.csv")', "pass")
g = {}
with contextlib.redirect_stdout(io.StringIO()):
    for c in cells[:4]: exec(c, g)
model, tok = g["model"].to("mps"), g["tok"]
w = lambda s: re.findall(r"[^\W\d_]+", str(s).lower())
for name in ["english", "frag_en(fi)", "fr", "it", "da", "fi"]:
    hyps = []
    with torch.no_grad():
        for s, tg, sl, tl in g["make_loader"](name):
            sm = (torch.arange(s.shape[1])[None] < sl[:, None]).to("mps")
            hyps += tok.batch_decode(model.generate(input_ids=s.to("mps"), attention_mask=sm, num_beams=1, do_sample=False, max_new_tokens=100), skip_special_tokens=True)
    src, ref = list(g["SETS"][name]["source"]), list(g["SETS"][name]["spanish"])
    cp = lambda a, b: np.nanmean([np.mean([x in set(w(t)) for x in w(h)]) if w(h) else np.nan for h, t in zip(a, b)])
    print(f"marian base {name:12s} copied from input {cp(hyps, src):.2f} (reference {cp(ref, src):.2f}) | IN: {src[3][:70]} | OUT: {hyps[3][:70]}", flush=True)
