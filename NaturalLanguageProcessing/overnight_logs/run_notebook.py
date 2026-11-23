# Runs a notebook top to bottom in its own kernel and saves it after every cell, so outputs survive a failure.
import os, sys, time, nbformat
from nbclient import NotebookClient
path = sys.argv[1]
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": os.path.dirname(path) or "."}})
with client.setup_kernel():
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        start = time.time()
        try:
            client.execute_cell(cell, i)
        except Exception as e:
            nbformat.write(nb, path)
            print(f"{path}: cell {i} FAILED after {(time.time() - start) / 60:.1f} min\n{e}", flush=True)
            sys.exit(1)
        nbformat.write(nb, path)
        print(f"{path}: cell {i} done in {(time.time() - start) / 60:.1f} min", flush=True)
print(f"{path}: ALL DONE", flush=True)
