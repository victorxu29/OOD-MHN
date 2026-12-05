# one value per image, layer and reading for every set of every model (mean over the image's queries, then heads),
# cached in scripts/_perimage_<model>.npz so paired statistics need no database reload
import pickle, sys, os, glob, time, warnings, numpy as np
warnings.simplefilter('ignore')
sys.path.insert(0, 'scripts')
from _v8 import FOLD
def reduce(db):
    layers = sorted(db); specs = sorted(db[layers[0]][next(iter(db[layers[0]]))])
    out = {}
    for sp in specs:
        rows = []
        for l in layers:
            per = []
            for h in db[l].values():
                v = h[sp].astype(float); per.append(np.nanmean(v, axis=1) if v.ndim == 2 else v)
            rows.append(np.nanmean(per, axis=0))
        out[sp] = np.stack(rows).astype(np.float32)          # (layers, images)
    return out
if __name__ == '__main__':
    for m, f in FOLD.items():
        path = f'scripts/_perimage_{m}.npz'
        if os.path.exists(path): continue
        t = time.time(); store = {}
        for p in sorted(glob.glob(f'{f}/db_*.pkl')):
            s = os.path.basename(p)[3:-4]
            if '-' in s and s.split('-')[0] not in ('gaussian_noise', 'defocus_blur', 'frost', 'contrast', 'jpeg_compression'): continue
            for sp, a in reduce(pickle.load(open(p, 'rb'))).items(): store[f'{s}|{sp}'] = a
        np.savez_compressed(path, **store); print(m, len(store), 'arrays', round(time.time() - t), 's', flush=True)
