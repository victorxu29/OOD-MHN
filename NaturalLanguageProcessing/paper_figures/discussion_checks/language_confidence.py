# how confident each translation model is in its OWN greedy output, per sentence, on each input form
# confidence = mean probability the model gives the tokens it chose (greedy), up to the end of the sentence
# reads the notebooks' code + checkpoints, writes only language_confidence.pkl here
import json, sys, pickle, io, os, contextlib, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir("/Users/victor/Desktop/isef/NaturalLanguageProcessing/notebooks")
NB = {"tied": "MHN-Tied-seq2seq", "untied": "MHN-Untied-seq2seq", "tied_large": "MHN-Tied-large-seq2seq", "untied_large": "MHN-Untied-large-seq2seq", "marian": "MHN-helsinki-reg", "marian_big": "MHN-helsinki-large", "nllb": "MHN-nllb"}
SETS = ["english"] + [f"frag_en({l})" for l in ["fr", "it", "da", "fi"]] + ["fr", "it", "da", "fi"]
out = pickle.load(open(f"{HERE}/language_confidence.pkl", "rb")) if os.path.exists(f"{HERE}/language_confidence.pkl") else {}
for tag in sys.argv[1:] or list(NB):
    if tag in out and all(n in out[tag] for n in SETS): continue
    cells = ["".join(c["source"]) for c in json.load(open(NB[tag] + ".ipynb"))["cells"] if c["cell_type"] == "code"]
    cells[3] = cells[3].replace('pd.concat(SETS, names=["set", "i"]).to_csv(f"{OUT}/sets.csv")', "pass")
    g = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for c in cells[:4]: exec(c, g)
    model = g["model"].to("mps"); res = out.get(tag, {})
    for name in SETS:
        if name in res: continue
        conf, length = [], []
        with torch.no_grad():
            for batch in g["make_loader"](name):
                if tag.startswith("marian") or tag == "nllb":
                    s, tg, sl, tl = batch
                    sm = (torch.arange(s.shape[1])[None] < sl[:, None]).to("mps"); s = s.to("mps")
                    seq = model.generate(input_ids=s, attention_mask=sm, num_beams=1, do_sample=False, max_new_tokens=100, **({"forced_bos_token_id": g["TGT_LANG_ID"]} if tag == "nllb" else {}))
                    logits = model(input_ids=s, attention_mask=sm, decoder_input_ids=seq[:, :-1]).logits       # feed its own output back in
                    toks = seq[:, 1:]
                    p = torch.softmax(logits.float(), -1).gather(-1, toks[..., None])[..., 0]
                    alive = torch.cumsum((toks == model.config.eos_token_id).int(), 1) - (toks == model.config.eos_token_id).int() == 0   # up to and incl the first EOS
                else:
                    src = batch[0].to("mps")
                    hyp = model.translate(src)                                  # BOS ... EOS PAD
                    logits = model(src, hyp[:, :-1])
                    p = torch.softmax(logits.float(), -1).gather(-1, hyp[:, 1:, None])[..., 0]
                    toks = hyp[:, 1:]
                    alive = torch.cumsum((toks == g["EOS"]).int(), 1) - (toks == g["EOS"]).int() == 0
                if tag == "nllb": alive[:, 0] = False                     # the forced Spanish tag is not a choice
                conf += ((p * alive).sum(1) / alive.sum(1)).cpu().tolist(); length += alive.sum(1).cpu().tolist()
                torch.mps.empty_cache()
        res[name] = dict(conf=np.array(conf), length=np.array(length))
        print(f"{tag:13s} {name:12s} confidence in own output {np.mean(conf):.3f} (median {np.median(conf):.3f}), output length {np.mean(length):.1f}", flush=True)
    out[tag] = res
    pickle.dump(out, open(f"{HERE}/language_confidence.pkl", "wb"))
