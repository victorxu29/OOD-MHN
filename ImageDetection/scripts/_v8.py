# vision data for all 8 models from the saved result files, in the artifact's own layout
import json, numpy as np, pandas as pd, torch, warnings
warnings.simplefilter('ignore')
FOLD = {'tied':'landscapes/tied-landscapes_centred','untied':'landscapes/untied-landscapes_centred','tied_large':'landscapes/tied_large-landscapes_centred',
        'untied_large':'landscapes/untied_large-landscapes_centred','deit_small':'landscapes/deit_small-landscapes_centred','deit3_small':'landscapes/deit3_small-landscapes_centred',
        'vit_b16_in1k':'landscapes/vit_b16_in1k-landscapes_centred','vit_b16_in21k':'landscapes/vit_b16_in21k-landscapes_centred'}
C = ['gaussian_noise','defocus_blur','frost','contrast','jpeg_compression']
def build(m):
    f = FOLD[m]; small = m in ('tied','untied'); ID = 'cifar10' if small else 'imagenet'
    o = pd.read_csv(f'{f}/ood_stats.csv'); c = pd.read_csv(f'{f}/c_stats.csv'); r = pd.concat([o, c])
    csets = [f'{k}-{s}' for k in C for s in range(1, 6)]
    dsets = [s for s in o.set.unique()]
    key = lambda s: 'null' if s.endswith('_null') else s
    auc = {}
    for (spec, s), g in r[r.set.isin(dsets + csets)].groupby(['spec', 'set']):
        g = g.sort_values('layer')
        sig = ''.join('-' if not bool(x) else ('u' if a > 0.5 else 'd') for x, a in zip(g.significant, g.auc))
        auc.setdefault(spec, {})[key(s)] = [[None if np.isnan(a) else round(float(a), 3) for a in g.auc], sig]
    h = pd.read_csv(f'{f}/metrics_by_head.csv')
    raw = {}
    hm = h[h.set.isin([ID] + dsets + csets)].drop(columns=['layer', 'head']).groupby('set').mean()
    for spec in hm.columns:
        raw[spec] = {('id' if s == ID else key(s)): float(hm.loc[s, spec]) for s in hm.index}
    q = {}
    for s in [ID] + dsets + csets:
        z = torch.load(f'{f}/preds_{s}.pt', weights_only=True)
        lab = s == ID or s.endswith('_null') or s in csets
        acc = (z['logits'].argmax(-1) == z['labels']).float().mean().item() if lab else None
        q['id' if s == ID else key(s)] = [None if acc is None else round(acc, 3), round(z['logits'].softmax(-1).max(-1).values.mean().item(), 3), len(z['labels'])]
    sets = ['id'] + [key(s) for s in dsets] + csets
    return auc, raw, q, sets
if __name__ == '__main__':
    V = json.load(open('scripts/_artifact_D.json'))['V']
    auc, raw, q, sets = build('untied_large')
    bad = 0; n = 0
    for spec in V['auc']:
        for s, (a, sg) in V['auc'][spec]['untied_large'].items():
            n += 1
            if not (np.allclose(np.array(a, float), np.array(auc[spec][s][0], float), atol=2e-3, equal_nan=True) and sg == auc[spec][s][1]): bad += 1
    print('auc cells', n, 'mismatch', bad, '| e.g.', V['auc']['entropy_start']['untied_large']['ssb_hard'], auc['entropy_start']['ssb_hard'])
    rb = [(spec, s, v, raw[spec].get(s)) for spec in V['raw'] for s, v in V['raw'][spec]['untied_large'].items() if raw.get(spec, {}).get(s) is None or abs(v - raw[spec][s]) > 1e-3 * max(1, abs(v))]
    print('raw mismatches', len(rb), rb[:3], '| raw keys', list(V['raw']['entropy_start']['untied_large'])[:4], V['raw']['entropy_start']['untied_large']['id'] if 'id' in V['raw']['entropy_start']['untied_large'] else 'no id key')
    print('q', V['q']['untied_large'] == q, {k: (V['q']['untied_large'][k], q[k]) for k in list(q)[:3]})
    print('sets', V['sets']['untied_large'] == sets, V['sets']['untied_large'][:8], sets[:8])
