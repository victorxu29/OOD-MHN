# run cell 0 of a notebook from a given working folder and check it finds its landscape folder, data and helpers
import json, os, sys, glob
nbpath, cwd = os.path.abspath(sys.argv[1]), sys.argv[2]
os.chdir(cwd)
ns = {'__name__': '__main__'}
exec(''.join(json.load(open(nbpath))['cells'][0]['source']), ns)
out = ns['OUT']; ok = len(glob.glob(f"{out}/db_*.pkl"))
print(f"{os.path.basename(nbpath):28s} cwd={os.path.basename(os.getcwd()):14s} WORK={ns['WORK']:3s} OUT={out} | db files {ok} | data dir {os.path.isdir(ns['DATA_ROOT'])} | MHN class {'MHN' in ns}")
