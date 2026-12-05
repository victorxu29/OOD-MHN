import sys, json, numpy as np, pandas as pd, warnings
sys.path.insert(0, 'scripts'); warnings.simplefilter('ignore')
from _v8 import build, FOLD, C
M = ['tied','untied','tied_large','untied_large','deit_small','deit3_small','vit_b16_in1k','vit_b16_in21k']
B = {m: build(m) for m in M}
json.dump({m: {'auc': B[m][0], 'raw': B[m][1], 'q': B[m][2], 'sets': B[m][3]} for m in M}, open('scripts/_v8.json', 'w'))
pd.set_option('display.width', 260)
specs = [s for s in B['tied'][0] if s != 'N']
A = lambda m, sp, s: np.array(B[m][0][sp][s][0], float)
ds = lambda m: [s for s in B[m][3] if '-' not in s and s not in ('id', 'null')]
R5 = ['entropy_start', 'averaging_ratio', 'effective_basins', 'largest_basin', 'class', 'n_fixed_points', 'dist_start', 'energy_start', 'rho_start']
print('== clean acc/conf, null acc'); print(pd.DataFrame({m: {'acc': B[m][2]['id'][0], 'conf': B[m][2]['id'][1], 'null acc': B[m][2]['null'][0], 'conf OOD min': min(B[m][2][s][1] for s in ds(m)), 'conf OOD max': max(B[m][2][s][1] for s in ds(m))} for m in M}).T.to_string())
print('== acc at strength 5'); print(pd.DataFrame({m: {c: B[m][2][f'{c}-5'][0] for c in C} for m in M}).T.to_string())
print('== acc mean over corruptions by strength'); print(pd.DataFrame({m: [round(np.mean([B[m][2][f'{c}-{k}'][0] for c in C]), 3) for k in range(1, 6)] for m in M}, index=[1,2,3,4,5]).T.to_string())
raw = lambda m, sp, ss: np.mean([B[m][1][sp][s] for s in ss])
print('== raw: clean | other datasets mean | strength 5 mean')
print(pd.DataFrame({m: {sp: f"{raw(m, sp, ['id']):.2f} | {raw(m, sp, ds(m)):.2f} | {raw(m, sp, [f'{c}-5' for c in C]):.2f}" for sp in R5} for m in M}).T.to_string())
print('== raw per dataset (far): textures'); print(pd.DataFrame({m: {sp: f"{raw(m, sp, ['id']):.2f} > {raw(m, sp, ['textures']):.2f}" for sp in R5[:5]} for m in M}).T.to_string())
auc = lambda m, sp, ss: np.mean([A(m, sp, s).mean() for s in ss])
print('== AUC layer mean: datasets | strength 5')
print(pd.DataFrame({m: {sp: f"{auc(m, sp, ds(m)):.2f} | {auc(m, sp, [f'{c}-5' for c in C]):.2f}" for sp in R5} for m in M}).T.to_string())
dist = lambda m, s: np.mean([np.abs(A(m, sp, s) - .5).mean() for sp in specs])
sig = lambda m, s: np.mean([ch != '-' for sp in specs for ch in B[m][0][sp][s][1]])
order = ['null', 'cifar100', 'svhn', 'fashion_mnist', 'ssb_hard', 'ninco', 'openimage_o', 'inaturalist', 'textures']
print('== distance from 0.5 (share significant)'); print(pd.DataFrame({m: {s: f"{dist(m, s):.2f} ({sig(m, s):.0%})" for s in order if s in B[m][3]} for m in M}).reindex(order).to_string())
print('== distance by strength, mean over corruptions'); print(pd.DataFrame({m: [round(np.mean([dist(m, f'{c}-{k}') for c in C]), 3) for k in range(1, 6)] for m in M}, index=[1,2,3,4,5]).T.to_string())
print('== share significant by strength'); print(pd.DataFrame({m: [round(np.mean([sig(m, f'{c}-{k}') for c in C]), 2) for k in range(1, 6)] for m in M}, index=[1,2,3,4,5]).T.to_string())
print('== distance at strength 5 per corruption'); print(pd.DataFrame({m: {c: round(dist(m, f'{c}-5'), 2) for c in C} for m in M}).T.to_string())
def vec(m, ss): return np.concatenate([A(m, sp, s) for sp in specs for s in ss])
for a, b in [('tied', 'untied'), ('tied_large', 'untied_large'), ('vit_b16_in1k', 'vit_b16_in21k'), ('deit_small', 'deit3_small')]:
    ss = [s for s in B[a][3] if s not in ('id', 'null')]
    va, vb = vec(a, ss), vec(b, ss)
    sa = np.concatenate([[ch for ch in B[a][0][sp][s][1]] for sp in specs for s in ss]); sb = np.concatenate([[ch for ch in B[b][0][sp][s][1]] for sp in specs for s in ss])
    both = (sa != '-') & (sb != '-')
    print(f'{a} vs {b}: corr {np.corrcoef(va, vb)[0,1]:.3f} | both significant {both.sum()} cells, same direction {np.mean(sa[both] == sb[both]):.3f} | mean dist {np.abs(va-.5).mean():.3f} vs {np.abs(vb-.5).mean():.3f}')
big = M[2:]; sh = ['ssb_hard', 'ninco', 'openimage_o', 'inaturalist', 'textures'] + [f'{c}-{k}' for c in C for k in range(1, 6)]
print(pd.DataFrame(np.corrcoef([vec(m, sh) for m in big]), big, big).round(2).to_string())
print('== entropy by layer, datasets mean'); print(pd.DataFrame({m: np.mean([A(m, 'entropy_start', s) for s in ds(m)], axis=0) for m in M}).T.round(2).to_string(header=False))
print('== entropy by layer, strength 5 mean'); print(pd.DataFrame({m: np.mean([A(m, 'entropy_start', f'{c}-5') for c in C], axis=0) for m in M}).T.round(2).to_string(header=False))
# threshold check on clean images, per head
for m in M:
    h = pd.read_csv(f'{FOLD[m]}/metrics_by_head.csv'); ID = 'cifar10' if m in ('tied', 'untied') else 'imagenet'
    hc = h[h.set == ID]; below = hc[hc.averaging_ratio < 1]
    allsets = h[h.averaging_ratio < 1]
    print(f"{m:14s} clean: averaging ratio mean {hc.averaging_ratio.mean():.2f} median {hc.averaging_ratio.median():.2f} | heads below 1: {len(below)}/{len(hc)} | of those eff basins < 1.5: {np.mean(below.effective_basins < 1.5) if len(below) else float('nan'):.2f} | all sets: {len(allsets)} head-set cells below 1, {np.mean(allsets.effective_basins < 1.5):.2f} under 1.5 basins | clean eff basins {hc.effective_basins.mean():.2f}, largest {hc.largest_basin.mean():.2f}, entropy {hc.entropy_start.mean():.2f}")
