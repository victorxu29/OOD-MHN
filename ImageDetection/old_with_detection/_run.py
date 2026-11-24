import sys, time, nbformat
from nbclient import NotebookClient
p = sys.argv[1]
nb = nbformat.read(p, 4)
c = NotebookClient(nb, timeout=None, kernel_name='python3', resources={'metadata': {'path': '.'}})
t = time.time()
try:
    c.execute(); print(p, 'OK', round((time.time() - t) / 60, 1), 'min', flush=True)
except Exception as e:
    print(p, 'FAILED after', round((time.time() - t) / 60, 1), 'min\n', str(e)[-2500:], flush=True)
finally:
    nbformat.write(nb, p)
