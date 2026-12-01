"""In-process notebook runner (the sandbox does not allow Jupyter kernels to bind sockets).
Executes the cells of a notebook in one IPython InteractiveShell, records stream, display and
execute_result outputs in nbformat, and saves after every cell.
Usage: python run_notebook.py <src.ipynb> <dst.ipynb> [workdir]"""
import base64, os, sys, time, traceback
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

src, dst = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
if len(sys.argv) > 3:
    os.makedirs(sys.argv[3], exist_ok=True); os.chdir(sys.argv[3])
nb = nbformat.read(src, as_version=4)
shell = InteractiveShell.instance()
shell.enable_gui = lambda *a, **k: None          # inline backend only
shell.displayhook.write_output_prompt = lambda: None
shell.displayhook.write_format_data = lambda *a, **k: None

def clean(data):
    out = {}
    for k, v in data.items():
        if isinstance(v, bytes):
            v = base64.b64encode(v).decode()
        out[k] = v
    return out

count = 0; t_start = time.time()
for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code":
        continue
    count += 1
    t0 = time.time()
    with capture_output(stdout=True, stderr=True, display=True) as cap:
        res = shell.run_cell(cell.source, store_history=True)
    outs = []
    if cap.stdout:
        outs.append(nbformat.v4.new_output("stream", name="stdout", text=cap.stdout))
    if cap.stderr:
        outs.append(nbformat.v4.new_output("stream", name="stderr", text=cap.stderr))
    for o in cap.outputs:
        outs.append(nbformat.v4.new_output("display_data", data=clean(o.data), metadata=o.metadata or {}))
    if res.result is not None and not cell.source.rstrip().endswith(";"):
        data, md = shell.display_formatter.format(res.result)
        outs.append(nbformat.v4.new_output("execute_result", data=clean(data), metadata=md, execution_count=count))
    err = res.error_in_exec or res.error_before_exec
    if err is not None:
        tb = traceback.format_exception(type(err), err, err.__traceback__)
        outs.append(nbformat.v4.new_output("error", ename=type(err).__name__, evalue=str(err), traceback=tb))
    cell.outputs = outs; cell.execution_count = count
    cell.metadata["execution_seconds"] = round(time.time() - t0, 1)
    nbformat.write(nb, dst)
    print(f"cell {count} ({i}) {time.time() - t0:.1f}s{' ERROR ' + type(err).__name__ + ': ' + str(err)[:300] if err else ''}", flush=True)
    if err is not None:
        sys.exit(1)
nb.metadata["execution_total_minutes"] = round((time.time() - t_start) / 60, 1)
nbformat.write(nb, dst)
print(f"done: {count} code cells in {(time.time() - t_start) / 60:.1f} min")
