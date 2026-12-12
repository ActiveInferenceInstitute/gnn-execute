# Native runtimes on Linux

Install the executor with `uv tool install . --python 3.14`. Its installed interpreter can differ from the scientific Python. The shipped worker is a fixed local program. Use an operator-controlled scientific environment for each backend.

## PyMDP

```sh
uv venv --python 3.14 .venv-pymdp
cpu_lock=src/gnn_execute/backends/pymdp-linux-cp314-x86_64.requirements.txt
uv pip install --python .venv-pymdp/bin/python \
  --require-hashes --only-binary :all: -r "$cpu_lock"
gnn-execute run record.json --source model.md --catalog catalog.json --backend pymdp --observation 0 --runtime .venv-pymdp/bin/python --receipt pymdp.json
```

The [CPU lock](../src/gnn_execute/backends/pymdp-linux-cp314-x86_64.requirements.txt)
targets CPython 3.14 on glibc Linux x86-64. It records 29 exact package versions
from the installed scientific environment used for the measurements on
CPython 3.14.10. The [runtime evidence](../evidence/pymdp-cpu-lock.json) pairs
each official PyPI wheel digest with a check of its wheel RECORD hashes against
the installed files. It also binds the lock and the two measured PyMDP receipts.
The same lock file is included in the executor wheel. This scientific
interpreter can serve either supported executor interpreter.

The worker enables double precision and selects the CPU backend. It calls
PyMDP's exact categorical update with the full matrix, a one-hot observation
and the initial prior. Controlled filtering adds PyMDP's native transition
prediction before the final categorical update.

## RxInfer

Use Julia 1.13.2. The Julia environment distributed in `src/gnn_execute/backends` pins RxInfer 6.1.0. A writable depot is needed at environment setup. In a source checkout run the following commands.

```sh
project="$PWD/src/gnn_execute/backends"
JULIA_NUM_PRECOMPILE_TASKS=1 julia --startup-file=no --pkgimages=no --project="$project" -e 'using Pkg; Pkg.instantiate()'
gnn-execute run record.json --source model.md --catalog catalog.json --backend rxinfer --observation 0 --runtime julia --julia-project "$project" --receipt rxinfer.json
```

The native graph has a categorical state and a discrete observation transition using A. The observation is a one-hot vector. `infer` returns a posterior over the latent state. The CLI honors `JULIA_DEPOT_PATH` and records the actual Julia and RxInfer versions. For a separate prepared environment pass its directory with `--julia-project`. The worker uses reusable Julia module caches and a single precompile task. Provisioning these caches ahead of the first numerical call avoids repeated cold compilation. In a shared cold environment use `--timeout 2400` for the first run. Later calls use the same depot.

## Qualification

`./run.sh` runs the local tests. Set `PYMDP_PYTHON`, `RXINFER_JULIA` and optionally `RXINFER_PROJECT` to exercise the scientific engines on a rectangular three-outcome test case. Checked-in receipts in `evidence/` describe specific catalog measurements. The manuscript gives commands that reproduce them.
