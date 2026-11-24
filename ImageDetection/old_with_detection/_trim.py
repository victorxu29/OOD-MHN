# one-off: cut the ViT landscape notebooks down to the specs and tables the translation notebooks have
import json, re, ast, sys, nbformat

def sub(s, old, new, count=1):
    assert s.count(old) == count, (s.count(old), old[:80])
    return s.replace(old, new)

def cut(s, start, end, new=''):
    # replace everything from the line starting with `start` up to (not including) the line starting with `end`
    i = s.index(start); j = s.index(end, i + len(start))
    return s[:i] + new + s[j:]

def trim(path):
    nb = json.load(open(path, encoding='utf-8'))
    src = [''.join(c['source']) for c in nb['cells']]
    assert len(src) == 14, len(src)
    real = 'ID = "imagenet"' in src[1]
    IDQ = 'ID' if real else '"cifar10"'
    NULL = 'f"{ID}_null"' if real else '"cifar10_null"'
    C = 'ImageNet-C' if real else 'CIFAR-10-C'

    # ---- stage 0: header + imports
    s = src[0]
    s = re.sub(r'#   STAGE 5b[^\n]*\n#   STAGE 5c[^\n]*\n', '', s)
    s = re.sub(r'(#   STAGE 5  statistics: [^\n]*\(paired)\)\n', r'\1, severity 1 to 5),\n#            and the CLS query on its own\n', s)
    assert 'STAGE 5b' not in s and 'CLS query on its own' in s
    s = sub(s, 'from scipy.stats import mannwhitneyu, wilcoxon, spearmanr', 'from scipy.stats import mannwhitneyu, wilcoxon')
    s = sub(s, '# %% STAGE 0: model', '# The specs and the tables are the same ones as in the translation notebooks (NaturalLanguageProcessing/notebooks),\n'
               '# so the two can be read side by side. Anything only an image has (patch distances, basins on the grid,\n'
               '# OOD detection) is left out here; the older copies in old_with_detection/ still have it.\n\n# %% STAGE 0: model')
    src[0] = s

    # ---- stage 3
    s = src[3]
    s = cut(s, 'SIDE = cfg["img_size"]', 'def measure_queries(')
    s = cut(s, 'def measure_queries(', 'def merge_radius(', '''def measure_queries(net, Xi):
    final, steps, traj = net.run(Xi, max_steps=MAX_STEPS)
    one_step = traj[1]                                        # one update = the step attention takes
    # share of the distance to the fixed point still left after that one step (0 = arrived)
    gap = np.linalg.norm(one_step - final, axis=0) / (np.linalg.norm(Xi - final, axis=0) + 1e-12)
    P = net.weights(Xi)
    table = {
        "N": np.full(net.N, net.N),
        "n_eff_start": n_eff(net, Xi), "n_eff_end": n_eff(net, final),
        "rho_start": net.spectral_radius(Xi), "rho_end": net.spectral_radius(final),
        "energy_start": net.energy(Xi), "energy_end": net.energy(final),
        "energy_drop": net.energy(Xi) - net.energy(final),
        "one_step_gap": gap, "steps": steps,
        "entropy_start": normalized_entropy(net, Xi),
        "dist_start": distance_to_mean(net, Xi), "dist_end": distance_to_mean(net, final),
        "k90_start": k90(P), "k90_end": k90(net.weights(final)),
    }
    return table, final, steps

''')
    s = cut(s, 'def basin_r2(', 'def measure_landscape(')
    s = cut(s, 'def measure_landscape(', 'def sym_separation(', '''def measure_landscape(final, steps, X, rel_radius=1e-3):
    # basins from converged queries only, merge radius scales w key spread
    radius = merge_radius(X, rel_radius)
    done = steps < MAX_STEPS
    if not done.any():
        return {"n_fixed_points": np.nan, "largest_basin": np.nan, "effective_basins": np.nan, "unconverged": 1.0}
    _, labels = merge_fixed_points(final[:, done], radius=radius)
    shares = np.bincount(labels) / len(labels)
    return {"n_fixed_points": len(shares), "largest_basin": shares.max(),
            "effective_basins": 1 / np.sum(shares ** 2), "unconverged": 1 - done.mean()}

''')
    s = cut(s, 'def theory_specs(', 'class FastMHN(' if real else 'def head_network(', '''def theory_specs(X, Xi):
    theory = head_theory(X, Xi, beta)                         # Ramsauer et al. numbers
    del theory["N"]
    theory["sym_separation"] = sym_separation(X)
    return {k: (v if np.isfinite(v) else np.nan) for k, v in theory.items()}

''')
    net = 'FastMHN' if real else 'MHN'
    s = cut(s, 'def head_network(', 'def image_task(', f'''def head_network(X, Xi):
    # one network: the image's keys for one head, every token is a query
    net = {net}(beta, X)
    table, final, steps = measure_queries(net, Xi)
    return table, {{**measure_landscape(final, steps, X), **theory_specs(X, Xi)}}

def image_inputs(logs, image):
    # everything one image's networks need, as numpy: [(layer, head, X, Xi)]
    jobs = []
    for layer in LAYERS:
        h = logs["h"][layer][image:image + 1]
        Q, K = (project_all(layer, w, h)[0].numpy() for w in "qk")            # (heads, tokens, d_head)
        for head in HEADS:
            X = K[head].T - (K[head].mean(axis=0)[:, None] if CENTER else 0)
            jobs.append((layer, head, X, Q[head].T))
    return jobs

''')
    s = sub(s, "    # what the baselines in Stage 5c need: logits, labels and the classifier's CLS feature",
               "    # the model's own answers for the set: logits, labels and the CLS feature the classifier reads")
    s = sub(s, ', attn_dist_start (NaN for CLS), value_gap', '')
    s = sub(s, 'effective_basins, basin_coherence, coherence_lift, basin_consistency,', 'effective_basins,')
    s = sub(s, 'sym_separation, offset_norm,', 'sym_separation,')
    s = s.rstrip('\n') + f'''
# (database files built before the specs were cut down to the translation notebooks' list also hold a few
#  image-only specs; Stage 4 leaves those out)

# how the model itself does on every set, like the loss / accuracy table in the translation notebooks.
# accuracy only where the labels are the model's own classes (ID, null, {C}); confidence = mean top probability
def quality(name, labelled):
    z = torch.load(f"{{OUT}}/preds_{{name}}.pt", weights_only=True)
    return {{"accuracy": (z["logits"].argmax(-1) == z["labels"]).float().mean().item() if labelled else np.nan,
            "confidence": z["logits"].softmax(-1).max(-1).values.mean().item()}}

print("\\nthe model on each set:")
print(pd.DataFrame({{name: quality(name, name in ({IDQ}, {NULL})) for name in DATASETS}}).T.round(3).to_string())
by_severity = pd.DataFrame([{{"corruption": c, "severity": s, **quality(c_name(c, s), True)}} for c in CORRUPTIONS for s in SEVERITIES])
print("\\n{C}, accuracy by severity (clean = the first row above):")
print(by_severity.pivot(index="corruption", columns="severity", values="accuracy").loc[CORRUPTIONS].round(3).to_string())
print("\\n{C}, confidence by severity:")
print(by_severity.pivot(index="corruption", columns="severity", values="confidence").loc[CORRUPTIONS].round(3).to_string())'''
    src[3] = s

    # ---- stage 4: the spec lists live here now, and only those specs are summarised
    s = src[4]
    s = sub(s, '''KEY_SPECS = ["global_condition", "averaging_ratio", "frac_separated", "separation_margin", "sym_separation",
             "offset_norm"]                                    # keys only''',
        '''# the same specs, in the same order, as the translation notebooks
QUERY_SPECS = ["n_eff_start", "n_eff_end", "rho_start", "rho_end", "energy_start", "energy_end",
               "energy_drop", "one_step_gap", "steps", "entropy_start", "dist_start", "dist_end",
               "k90_start", "k90_end"]                         # one value per query
IMAGE_SPECS = ["n_fixed_points", "largest_basin", "effective_basins", "k90_frac", "class"]   # one value per image
KEY_SPECS = ["global_condition", "averaging_ratio", "frac_separated", "separation_margin", "sym_separation"]   # keys only
SPECS = ["N"] + QUERY_SPECS + IMAGE_SPECS + KEY_SPECS         # N is a check: the same for every image, so always 0.50
SHOWN = SPECS + ["unconverged"]''')
    s = sub(s, '''                for spec, values in specs.items():
''', '''                for spec, values in specs.items():
                    if spec not in SHOWN:
                        continue
''')
    src[4] = s

    # ---- stage 5
    s = src[5]
    s = cut(s, 'QUERY_SPECS = [', 'def image_values(')
    s = cut(s, '# B. ', '# C. The CLS query alone', f'''# B. {C} vs the same clean images, paired like the language tables in the translation notebooks.
#    One table per corruption w severity 1 -> 5 across: mild to strong, the way the languages go from close to far.
#    One Bonferroni over all {{len(C_SETS)}} sets. Everything is in c_stats.csv
c_results = compare(list(C_SETS), {IDQ}, paired=True)
c_results[["corruption", "severity"]] = [C_META[name] for name in c_results["set"]]
c_results.to_csv(f"{{OUT}}/c_stats.csv", index=False)
top = max(SEVERITIES)
for c in CORRUPTIONS:
    print(f"\\nB. {C}, {{c}}: severity 1 to {{top}} vs the same clean images (paired, Bonferroni over all {{len(C_SETS)}} sets)")
    show_comparison(c_results, [c_name(c, s) for s in SEVERITIES], columns=[f"sev {{s}}" for s in SEVERITIES])

'''.replace('{len(C_SETS)} sets. Everything', '25 sets. Everything'))
    s = re.sub(r'# p, OOD datasets:', '# Columns go from near to far (datasets) and from mild to strong (severity).\n# p, OOD datasets:', s, count=1)
    assert 'Columns go from near' in s
    src[5] = s

    # ---- stage 6: imports that used to come from the severity cell, no grid spec in the basin map
    s = src[8]
    s = sub(s, 'import base64, html, io\n', 'import base64, html, io\nimport plotly.graph_objects as go\nfrom plotly.subplots import make_subplots\n')
    s = sub(s, 'def slice_plane(L):', 'SIDE = cfg["img_size"] // cfg["patch"]                       # patches per side, for the basin maps\n\ndef slice_plane(L):')
    s = re.sub(r'''        spec = database\[name\]\[layer\]\[head\]\n        fig\.add_annotation\(text=f"\{L\['fixed_points'\]\.shape\[1\]\} basins, CLS → \{cls\}<br>"\n\s+f"coherence lift \{spec\['coherence_lift'\]\[image\]:\.2f\}",''',
               '''        fig.add_annotation(text=f"{L['fixed_points'].shape[1]} basins, CLS → {cls}",''', s)
    assert 'coherence' not in s
    src[8] = s

    keep = [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13]
    out = [src[i] for i in keep]
    alltext = '\n'.join(out)
    for bad in ['attention_distance', 'PATCH_DIST', 'NEIGHBOURS', 'basin_r2', 'value_gap', 'coherence', 'offset_norm', 'load_preds',
                'spearmanr', 'sklearn', 'v_mean', 'k_mean', 'attn_dist', 'Stage 5b', 'Stage 5c', 'basin_consistency', 'plot_severity']:
        assert bad not in alltext, (path, bad)
    for o in out:
        ast.parse(o)
    new = nbformat.v4.new_notebook(); new.metadata = nb['metadata']
    new.cells = [nbformat.v4.new_code_cell(o.rstrip('\n')) for o in out]
    nbformat.validate(new); nbformat.write(new, path)
    print('trimmed', path, len(out), 'cells')

for p in sys.argv[1:]:
    trim(p)
