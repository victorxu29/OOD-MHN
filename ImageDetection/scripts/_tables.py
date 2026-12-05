# AUC with relative change, from the per-image cache.
#   other datasets (unpaired): Mann-Whitney AUC, ratio of medians
#   corruptions (paired):      share of matched pairs where corrupted > clean (ties 0.5), median per-pair ratio
import numpy as np, pandas as pd, warnings, json
from scipy.stats import mannwhitneyu
warnings.simplefilter('ignore'); pd.set_option('display.width', 260)
M = ['tied', 'untied', 'tied_large', 'untied_large', 'deit_small', 'deit3_small', 'vit_b16_in1k', 'vit_b16_in21k']
NAME = dict(zip(M, ['Tied small', 'Untied small', 'Tied large', 'Untied large', 'DeiT-S', 'DeiT-III-S', 'ViT-B/16 1k', 'ViT-B/16 21k']))
C = ['gaussian_noise', 'defocus_blur', 'frost', 'contrast', 'jpeg_compression']
Z = {m: np.load(f'scripts/_perimage_{m}.npz') for m in M}
ID = lambda m: 'cifar10' if m in ('tied', 'untied') else 'imagenet'
DS = lambda m: ['cifar100', 'svhn', 'fashion_mnist', 'textures'] if m in ('tied', 'untied') else ['ssb_hard', 'ninco', 'openimage_o', 'inaturalist', 'textures']
V = lambda m, s, sp: Z[m][f'{s}|{sp}'].astype(float)
def unpaired(a, b):                       # per layer: AUC, ratio of medians
    out = []
    for x, y in zip(a, b):
        x, y = x[~np.isnan(x)], y[~np.isnan(y)]
        auc = 0.5 if np.ptp(np.r_[x, y]) == 0 else mannwhitneyu(x, y).statistic / (len(x) * len(y))
        out.append((auc, np.median(x) / np.median(y)))
    return np.array(out)
def paired(a, b):                         # per layer: paired AUC, median per-pair ratio
    out = []
    for x, y in zip(a, b):
        ok = ~(np.isnan(x) | np.isnan(y)); x, y = x[ok], y[ok]
        out.append((np.mean((x > y) + 0.5 * (x == y)), np.median(x / y)))
    return np.array(out)
def cell(m, sp, sets, layers, kind):
    f = unpaired if kind == 'u' else paired
    r = np.mean([f(V(m, s, sp), V(m, ID(m), sp))[layers] for s in sets], axis=(0, 1))
    return f'{r[0]:.2f} ({r[1]:.2f}x)'
ALL = slice(0, 12)
R = [('entropy_start', 'Entropy'), ('k90_frac', 'k90/N'), ('dist_start', 'Query distance'), ('rho_start', 'Spectral radius'),
     ('effective_basins', 'Eff. basins'), ('largest_basin', 'Largest basin'), ('averaging_ratio', 'Avg. ratio'), ('sym_separation', 'Key separation')]
def table(title, sets_of, layers, kind, readings=R, models=M):
    print('\n### ' + title)
    print(pd.DataFrame({NAME[m]: {lab: cell(m, sp, sets_of(m), layers, kind) for sp, lab in readings} for m in models}).T.to_string())
if __name__ == '__main__':
    B = json.load(open('scripts/_v8.json'))
    chk = max(abs(unpaired(V(m, 'textures', 'entropy_start'), V(m, ID(m), 'entropy_start'))[:, 0] - np.array(B[m]['auc']['entropy_start']['textures'][0])).max() for m in M)
    print('check vs saved unpaired AUCs, max difference:', round(chk, 4))
    table('A. Other datasets, all layers (unpaired AUC, ratio of medians)', DS, ALL, 'u')
    table('B. Corruptions at strength 5, all layers (paired AUC, median per-pair change)', lambda m: [f'{c}-5' for c in C], ALL, 'p')
    table('C. Layers 7-10, other datasets', DS, slice(7, 11), 'u')
    table('D. Layers 7-10, corruptions at strength 5 (paired)', lambda m: [f'{c}-5' for c in C], slice(7, 11), 'p')
    table('E. Layers 1-6, corruptions at strength 5 (paired)', lambda m: [f'{c}-5' for c in C], slice(1, 7), 'p', R[:1] + R[4:7])
    for k in (1, 3, 5):
        table(f'F. Layers 8-10 at strength {k} (paired)', lambda m, k=k: [f'{c}-{k}' for c in C], slice(8, 11), 'p', [R[0], R[6], R[4]])
    for c in C:
        table(f'G. {c} at strength 5, all layers (paired)', lambda m, c=c: [f'{c}-5'], ALL, 'p', [R[0], R[4], R[5], R[6]])
