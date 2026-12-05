# vision entries for the comparison page: [auc per layer, significance string, change per layer, tie share per layer]
#   corruption sets: paired AUC, median per-pair change, share of identical pairs
#   other datasets:  Mann-Whitney AUC, ratio (or difference) of medians, no ties
import sys, json, numpy as np, pandas as pd, warnings
from scipy.stats import mannwhitneyu
sys.path.insert(0, 'scripts'); warnings.simplefilter('ignore')
from _v8 import FOLD, C
DIFF = {'rho_end', 'dist_end', 'separation_margin', 'class'}
r3 = lambda v: None if not np.isfinite(v) else round(float(v), 3)
r4 = lambda v: None if not np.isfinite(v) else float(f'{v:.4g}')
def build(m, specs):
    Z = np.load(f'scripts/_perimage_{m}.npz'); small = m in ('tied', 'untied'); ID = 'cifar10' if small else 'imagenet'
    sig = pd.concat([pd.read_csv(f'{FOLD[m]}/ood_stats.csv'), pd.read_csv(f'{FOLD[m]}/c_stats.csv')]).set_index(['set', 'spec', 'layer']).significant
    sets = sorted({k.split('|')[0] for k in Z.files} - {ID})
    out = {sp: {} for sp in specs}
    for s in sets:
        paired = '-' in s; key = 'null' if s.endswith('_null') else s
        for sp in specs:
            a, b = Z[f'{s}|{sp}'].astype(float), Z[f'{ID}|{sp}'].astype(float)
            auc, ch, tz, st = [], [], [], ''
            for l in range(a.shape[0]):
                x, y = a[l], b[l]
                if paired:
                    ok = ~(np.isnan(x) | np.isnan(y)); x, y = x[ok], y[ok]
                    u = np.mean((x > y) + 0.5 * (x == y)) if len(x) else np.nan
                    c = np.median(x - y) if sp in DIFF else np.median(x[y != 0] / y[y != 0]) if (y != 0).any() else np.nan
                    t = np.mean(x == y) if len(x) else np.nan
                else:
                    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
                    u = 0.5 if np.ptp(np.r_[x, y]) == 0 else mannwhitneyu(x, y).statistic / (len(x) * len(y))
                    c = np.median(x) - np.median(y) if sp in DIFF else np.median(x) / np.median(y) if np.median(y) != 0 else np.nan
                    t = 0.0
                auc.append(r3(u)); ch.append(r4(c)); tz.append(r3(t))
                s_ = bool(sig.get((s, sp, l), False))
                st += '-' if (not s_ or u is None or not np.isfinite(u) or u == 0.5) else ('u' if u > 0.5 else 'd')
            out[sp][key] = [auc, st, ch, tz]
    return out
if __name__ == '__main__':
    old = json.load(open('scripts/_v8.json'))
    M = list(old); specs = list(old['tied']['auc'])
    new = {m: build(m, specs) for m in M}
    json.dump(new, open('scripts/_page_v.json', 'w'))
    # ---- numbers quoted in the page's vision conclusions, under the new definitions
    sp_ = [s for s in specs if s != 'N']
    A = lambda m, sp, s: np.array(new[m][sp][s][0], float)
    ds = lambda m: [s for s in new[m]['entropy_start'] if '-' not in s and s != 'null']
    dist = lambda m, s: np.mean([np.abs(A(m, sp, s) - .5).mean() for sp in sp_])
    print('non-monotone steps:', [(m, c, k) for m in M for c in C for k in range(1, 5) if dist(m, f'{c}-{k+1}') <= dist(m, f'{c}-{k}') + 0.0005])
    print('jpeg max', round(max(dist(m, f'jpeg_compression-{k}') for m in M for k in range(1, 6)), 3))
    print('contrast/noise s5', sorted(round(dist(m, f'{c}-5'), 2) for m in M for c in ('contrast', 'gaussian_noise')))
    print('strength 1 / 5 mean distance:', {m: (round(np.mean([dist(m, f'{c}-1') for c in C]), 2), round(np.mean([dist(m, f'{c}-5') for c in C]), 2)) for m in M})
    au = lambda m, sp, ss: np.mean([A(m, sp, s).mean() for s in ss])
    for sp in ['dist_start', 'largest_basin', 'n_fixed_points', 'effective_basins', 'averaging_ratio', 'entropy_start', 'energy_start', 'rho_start']:
        d = [au(m, sp, ds(m)) for m in M]; s5 = [au(m, sp, [f'{c}-5' for c in C]) for m in M]
        print(f'{sp:18s} datasets {min(d):.2f}-{max(d):.2f} | s5 all {min(s5):.2f}-{max(s5):.2f} | ours4 {min(s5[:4]):.2f}-{max(s5[:4]):.2f} | 1k-three {min(s5[4:7]):.2f}-{max(s5[4:7]):.2f} | 21k {s5[7]:.2f}')
    print('late-layer min entropy s5 (mean over corruptions) per model:', {m: round(float(np.mean([A(m, 'entropy_start', f'{c}-5') for c in C], axis=0)[6:11].min()), 2) for m in M})
    def vec(m, ss): return np.concatenate([A(m, sp, s) for sp in sp_ for s in ss])
    for a, b in [('tied', 'untied'), ('tied_large', 'untied_large')]:
        ss = [s for s in new[a]['entropy_start'] if s != 'null']
        sa = np.concatenate([list(new[a][sp][s][1]) for sp in sp_ for s in ss]); sb = np.concatenate([list(new[b][sp][s][1]) for sp in sp_ for s in ss])
        both = (sa != '-') & (sb != '-')
        print(a, b, 'corr', round(np.corrcoef(vec(a, ss), vec(b, ss))[0, 1], 3), 'same sign', round(np.mean(sa[both] == sb[both]), 3), both.sum())
    print('share of significant cells that kept the old direction:', {m: round(np.mean([x == y for sp in sp_ for s in new[m][sp] for x, y in zip(new[m][sp][s][1], old[m]['auc'][sp][s][1]) if x != '-' or y != '-']), 3) for m in M})
