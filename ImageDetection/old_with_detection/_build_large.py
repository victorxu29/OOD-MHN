# builds MHN-Tied-large-ViT.ipynb / MHN-Untied-large-ViT.ipynb from the trimmed small-pair and real-model notebooks
import json, re, ast, sys, copy, nbformat
R = [''.join(c['source']) for c in json.load(open('MHN-DeiT-small.ipynb'))['cells']]
S = [''.join(c['source']) for c in json.load(open('MHN-Tied-ViT.ipynb'))['cells']]
META = json.load(open('MHN-Tied-ViT.ipynb'))['metadata']

def sub(s, old, new, count=1):
    assert s.count(old) == count, (s.count(old), old[:90])
    return s.replace(old, new)

def cut(s, start, end, new=''):
    i = s.index(start); j = s.index(end, i + len(start))
    return s[:i] + new + s[j:]

# ------------------------------------------------------------------ cell 0
i = R[0].index('def find_notebook(name):'); j = R[0].index('globals().update(import_notebook("ModernHopfieldNetwork.ipynb"))')
finders = R[0][i:j]
c0 = '''# Attention energy landscapes on the large ViT: ImageNet-1k at 64x64 (ID) vs OOD image sets
#
#   STAGE 0  load the trained ViT (TIED picks the tied or the untied model)
#   STAGE 1  image sets: the same ones as the real-model notebooks, shrunk to 64 px: ImageNet val (ID), a second
#            ImageNet sample (null), SSB-hard, NINCO, iNaturalist, OpenImage-O, Textures, and ImageNet-C:
#            the SAME ImageNet images under 5 corruptions x 5 severities
#   STAGE 2  record every attention block (redone when needed, a forward pass takes seconds), exactness checks
#   STAGE 3  build the landscape database (one file per set, resumes after a stop; images run in parallel)
#   STAGE 4  print the metrics
#   STAGE 5  statistics: OOD datasets vs ImageNet (unpaired), ImageNet-C vs the same clean images (paired, severity 1 to 5),
#            and the CLS query on its own
#   STAGE 6  pictures: energy slices, 3D basins, basin maps on the patch grid
#   STAGE 6b pictures with no projection: disconnectivity graphs, energy along each query's path
#
# The "large" pair: our own ViT (ViT-Large.ipynb: 512 wide, 8 heads, 12 layers), trained on ImageNet-1k at 64x64.
# The model code and the hooks are the ones of the small CIFAR pair (MHN-Tied-ViT.ipynb), the images are the ones
# of the real-model notebooks (MHN-DeiT-small.ipynb ...), so it sits between the two.
# Every image has 65 tokens (CLS + 8x8 patches). MHN-Tied-large-ViT.ipynb and MHN-Untied-large-ViT.ipynb are
# the same code, only TIED differs.

# The specs and the tables are the same ones as in the translation notebooks (NaturalLanguageProcessing/notebooks),
# so the two can be read side by side.

# %% STAGE 0: model ---------------------------------------------------------------------------
import glob, io, json, os, pickle, time, math, warnings, zipfile
from functools import lru_cache
import numpy as np, pandas as pd, torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from PIL import Image
from scipy.stats import mannwhitneyu, wilcoxon
from joblib import Parallel, delayed

''' + finders + '''globals().update(import_notebook("ViT-Large.ipynb"))
globals().update(import_notebook("ModernHopfieldNetwork.ipynb"))

TIED = True                   # False = analyze the untied model
# Keys are CENTRED before every MHN is built (each key minus the mean of that image's 65 keys, for that head).
#   Attention can't see a shift shared by all keys (softmax cancels it), so this is the only landscape that is
#   the same for every network with the same attention. Queries are never shifted: a query bias does change
#   the attention weights. See ../NaturalLanguageProcessing/centering_summary.md.
# CENTER = False gives the raw-key landscape instead (written to its own folder).
CENTER = True
TAG = "tied" if TIED else "untied"
WORK = "."
DATA_ROOT = f"{WORK}/data"
OUT = f"{WORK}/{TAG}_large-landscapes_{'centred' if CENTER else 'raw'}"   # databases, stats and plots go here
os.makedirs(OUT, exist_ok=True)
device = "cpu"                    # record in float32 on the CPU: the same activations every run, so a resumed run matches
N_JOBS = max(1, (os.cpu_count() or 2) - 2)

def find_checkpoint():
    # tied-large/ and untied-large/, best.pt or best.zip
    return sorted(glob.glob(f"{WORK}/{TAG}-large/best.*"))[0]

def load_checkpoint(path):
    # best.pt as ViT-Large.ipynb saved it, or a zip w that file inside (how one of them came off the cloud machine)
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except Exception:
        with zipfile.ZipFile(path) as z:
            inner = [n for n in z.namelist() if n.endswith(".pt")][0]
            return torch.load(io.BytesIO(z.read(inner)), map_location=device, weights_only=False)

ck = load_checkpoint(find_checkpoint())
cfg = ck["config"]                # use the checkpoint's sizes, not whatever ViT-Large.ipynb is set to
# check the weights, not only the config: in the tied model Wv IS Wk
ck_tied = all(torch.equal(ck["model"][f"blocks.{i}.attn.Wk.weight"], ck["model"][f"blocks.{i}.attn.Wv.weight"])
              for i in range(cfg["n_layers"]))
assert ck_tied == cfg["tied"] == TIED, f"TIED={TIED} but {find_checkpoint()} is {'tied' if ck_tied else 'untied'}"
model = build_model(cfg).to(device)
model.load_state_dict(ck["model"])
model.eval()
assert all((blk.attn.Wv is blk.attn.Wk) == TIED for blk in model.blocks)
MEAN, STD = IMAGENET_MEAN, IMAGENET_STD          # what the model was trained with
print(f"{TAG}: {find_checkpoint()} | epoch {ck['epoch']}, best val loss {ck['best_val_loss']:.4f} | "
      f"{cfg['n_layers']} layers x {cfg['n_heads']} heads, d_head {cfg['d_model'] // cfg['n_heads']} | "
      f"keys {'centred' if CENTER else 'raw'} -> {OUT}")'''

# ------------------------------------------------------------------ cell 1 (the real-model one, at 64 px)
c1 = R[1]
c1 = cut(c1, '# every image, ID or OOD, goes through the exact same steps', 'class ZipImages:', '''# every image, ID or OOD, goes through the exact same steps, and they are the steps the training set was made w
# (benjamin-paine/imagenet-1k-64x64): centre square, Lanczos down to 256, 128 and 64, saved as a JPEG at quality 75.
# The JPEG step matters: the model only ever saw 64 px JPEGs, and without it top-1 on val drops about 2 points.
# (checked on 60 val images: these pixels are within 0.25 grey levels of the dataset's own, 6 without the JPEG step.)
# Then ImageNet's mean/std. So no set gets special treatment, and these are the same photos the real-model
# notebooks use, only smaller.
TO_MODEL = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

def to_base(img):
    # any PIL image -> (64, 64, 3) uint8
    img = img.convert("RGB")
    side = min(img.size)
    left, top = (img.width - side) // 2, (img.height - side) // 2
    img = img.crop((left, top, left + side, top + side))
    for size in (256, 128, SIZE):
        img = img.resize((size, size), Image.LANCZOS)
    buffer = io.BytesIO()
    img.save(buffer, "JPEG", quality=75)
    return np.asarray(Image.open(buffer).convert("RGB"))

''')
c1 = sub(c1, '''# ImageNet-C (Hendrycks & Dietterich 2019), made here instead of downloaded: the same recipe and the same
# strengths as their make_imagenet_c.py (cv2 swapped for scipy), put on OUR 150 clean images at 224 px.''',
'''# ImageNet-C (Hendrycks & Dietterich 2019), made here instead of downloaded: the recipe and the strengths of
# their make_tinyimagenet_c.py, which is the 64 px version (cv2 swapped for scipy / PIL), put on OUR 150 clean
# images. The strengths are not the 224 px ones: the same noise or blur does a lot more damage to a small image.''')
c1 = sub(c1, '''    photo = np.asarray(Image.open(path).convert("RGB"))
''', '''    photo = Image.open(path).convert("RGB")
    photo = np.asarray(photo.resize((round(0.3 * photo.width), round(0.3 * photo.height)), Image.BILINEAR))   # their 64 px recipe shrinks it
''')
c1 = sub(c1, '    # pixels (224, 224, 3) uint8 -> the corrupted image, uint8.', '    # pixels (64, 64, 3) uint8 -> the corrupted image, uint8.')
c1 = sub(c1, 'scale = [0.08, 0.12, 0.18, 0.26, 0.38][severity - 1]', 'scale = [0.04, 0.08, 0.12, 0.15, 0.18][severity - 1]')
c1 = sub(c1, 'kernel = blur_disk(*[(3, 0.1), (4, 0.5), (6, 0.5), (8, 0.5), (10, 0.5)][severity - 1])',
             'kernel = blur_disk(*[(0.5, 0.6), (1, 0.1), (1.5, 0.1), (2.5, 0.01), (3, 0.1)][severity - 1])')
c1 = sub(c1, 'keep, add = [(1, 0.4), (0.8, 0.6), (0.7, 0.7), (0.65, 0.7), (0.6, 0.75)][severity - 1]',
             'keep, add = [(1, 0.3), (0.9, 0.4), (0.8, 0.45), (0.75, 0.5), (0.7, 0.55)][severity - 1]')
c1 = sub(c1, 'quality=[25, 18, 15, 10, 7][severity - 1]', 'quality=[65, 58, 50, 40, 25][severity - 1]')
c1 = sub(c1, 'what the model sees before normalization, (224, 224, 3) uint8.', 'what the model sees before normalization, (64, 64, 3) uint8.')
c1 = sub(c1, "    # same as timm / torchvision / the model's own output order", "    # same as the training set and the model's own output order")
assert 'left = [0.4, 0.3, 0.2, 0.1, 0.05][severity - 1]' in c1          # contrast: the same at both sizes

# ------------------------------------------------------------------ cell 2 (the small pair's: the model logs itself)
c2 = S[2].replace('"cifar10"', 'ID')
c2 = sub(c2, '''for name in DATASETS:
    logs = load_logs(name)
    if name in (ID, "cifar10_null"):
        acc = (logs["logits"].argmax(-1) == logs["labels"]).float().mean().item()
        print(f"{name:14s} accuracy {acc:.3f} (expect about {'0.87' if TIED else '0.86'})")''',
'''# only 150 images each, so this is rough (on all 50,000 val images both models get about 0.59)
for name in (ID, f"{ID}_null"):
    logs = load_logs(name)
    acc = (logs["logits"].argmax(-1) == logs["labels"]).float().mean().item()
    print(f"{name:14s} top-1 {acc:.3f}")''')
assert 'cifar' not in c2.lower()

# ------------------------------------------------------------------ cells 3.. (the real-model ones, w the plain MHN)
c3 = R[3]
c3 = cut(c3, 'class FastMHN(MHN):', 'def head_network(')
c3 = sub(c3, 'net = FastMHN(beta, X)', 'net = MHN(beta, X)')
c3 = cut(c3, '# check FastMHN against the original', '# One file per set', '')
c3 = cut(c3, '# One file per set', 'database = {}', '# One file per set, so a stop only loses the set that was running. 32 sets, the time per set is printed\n')
c3 = sub(c3, "load_logs.cache_clear()            # the recorded activations aren't needed any more (1-2 GB); pictures re-record what they use\n", '')
c3 = sub(c3, '# Query specs are (images, 197), column 0 is the CLS query:', '# Query specs are (images, 65), column 0 is the CLS query:')
c3 = cut(c3, "# (database files built before the specs were cut down", '# how the model itself does on every set', '')
c4 = sub(R[4], 'Every image has 197 tokens', 'Every image has 65 tokens')
c6 = R[6]
c6 = sub(c6, 'net = FastMHN(beta, X)', 'net = MHN(beta, X)')
c6 = sub(c6, "    # metrics on the side, in 2 columns. 197 tokens don't fit, so 40 of them spread over the image",
             "    # metrics on the side, in 2 columns, for 40 tokens spread over the image")
c6 = sub(c6, "    # 197 labels on top of each other can't be read, so the token name is on hover only",
             "    # the token name is on hover only, labels on top of each other can't be read")
c6 = sub(c6, '(197 traces per panel makes the file huge)', '(one trace per path makes the file huge)')
c6 = sub(c6, 'its 14x14 patches coloured', 'its 8x8 patches coloured')
c6 = sub(c6, 'resize((size, size), Image.BILINEAR)', 'resize((size, size), Image.NEAREST)')
CELLS = [c0, c1, c2, c3, c4, R[5], c6] + R[7:]
assert len(CELLS) == 12
for c in CELLS:
    ast.parse(c)
left = [(i, l.strip()[:110]) for i, c in enumerate(CELLS) for l in c.split('\n')
        if re.search(r'197|196|14x14|224|FastMHN|timm|cifar|CIFAR-10|BASE\b|blocks=|HEAD\b|hook', l)]
print('to look at:', *left, sep='\n   ')

def make(path, tied, subs=()):
    nb = nbformat.v4.new_notebook(); nb.metadata = copy.deepcopy(META)
    for src in CELLS:
        src = src.replace('TIED = True                   # False', f'TIED = {tied}{" " * (23 - len(str(tied)))}# False')
        for old, new in subs:
            src = src.replace(old, new)
        nb.cells.append(nbformat.v4.new_code_cell(src.rstrip('\n')))
    nbformat.validate(nb); nbformat.write(nb, path); print('wrote', path)

if sys.argv[1] == 'real':
    make('MHN-Tied-large-ViT.ipynb', True); make('MHN-Untied-large-ViT.ipynb', False)
else:
    subs = [('OUT = f"{WORK}/{TAG}_large-landscapes', 'OUT = f"{WORK}/old_with_detection/test_{TAG}_large-landscapes'), ('QUERIES = 150', 'QUERIES = 12')]
    make('old_with_detection/test_tied_large.ipynb', True, subs); make('old_with_detection/test_untied_large.ipynb', False, subs)
