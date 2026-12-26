# Native runtimes on Linux

The executor supports Python 3.14 and 3.15, and `./run.sh` enforces that range. Install it with `uv tool install . --python 3.14` or `--python 3.15`. Its installed interpreter can differ from the scientific Python. The shipped worker is a fixed local program. Use an operator-controlled scientific environment for each backend.

## PyMDP

```sh
uv venv --python 3.14 .venv-pymdp
cpu_lock=src/gnn_execute/backends/pymdp-linux-cp314-x86_64.requirements.txt
uv pip install --python .venv-pymdp/bin/python \
  --require-hashes --only-binary :all: -r "$cpu_lock"
gnn-execute run record.json --source model.md --catalog catalog.json --backend pymdp --observation 0 --runtime .venv-pymdp/bin/python --receipt pymdp.json
```

The [CPU lock](../src/gnn_execute/backends/pymdp-linux-cp314-x86_64.requirements.txt)
is the pinned scientific-worker environment for the retained measurements. It
targets CPython 3.14 on glibc Linux x86-64 and records 29 exact package versions
from the installed environment used on CPython 3.14.10. It is not a lock for
every supported executor interpreter or platform. For Python 3.15 or another
platform, use an operator-controlled scientific environment and qualify the
affected engine before relying on new measurements.
The [runtime evidence](../evidence/pymdp-cpu-lock.json) pairs each official PyPI
wheel digest with a check of its wheel RECORD hashes against the installed
files. It also binds the lock and the two measured PyMDP receipts. The same lock
file is included in the executor wheel. This scientific interpreter can serve
either supported executor interpreter.

The worker enables double precision and selects the CPU backend. It calls
PyMDP's exact categorical update with the full matrix, a one-hot observation
and the initial prior. Controlled filtering adds PyMDP's native transition
prediction before the final categorical update.

Native workers receive a minimal allowlisted environment. Host XLA/JAX
overrides, dynamic-loader variables and credential-like variables are not
inherited. The executor supplies the PyMDP precision and CPU settings itself.

## RxInfer

Use Julia 1.13.2. The Julia environment distributed in `src/gnn_execute/backends`
pins RxInfer 6.1.0 and is independent of the executor Python version, so it
serves either supported executor interpreter. A writable depot is needed at
environment setup. In a source checkout run the following commands.

```sh
project="$PWD/src/gnn_execute/backends"
JULIA_NUM_PRECOMPILE_TASKS=1 julia --startup-file=no --pkgimages=no --project="$project" -e 'using Pkg; Pkg.instantiate()'
gnn-execute run record.json --source model.md --catalog catalog.json --backend rxinfer --observation 0 --runtime julia --julia-project "$project" --receipt rxinfer.json
```

The native graph has a categorical state and a discrete observation transition using A. The observation is a one-hot vector. `infer` returns a posterior over the latent state. The CLI honors `JULIA_DEPOT_PATH` and records the actual Julia and RxInfer versions. That variable is the only depot setting preserved from the host environment; Julia load-path overrides, dynamic-loader variables and credential-like variables are removed. For a separate prepared environment pass its directory with `--julia-project`. The project must contain both `Project.toml` and `Manifest.toml`; receipts bind both files and any mutable `path` dependencies in the manifest. The worker uses reusable Julia module caches and a single precompile task. Provisioning these caches ahead of the first numerical call avoids repeated cold compilation. In a shared cold environment use `--timeout 2400` for the first run. Later calls use the same depot.

## Qualification

`./run.sh` runs the local tests on Python 3.14 or 3.15 and enforces that range
without relying on Python assertions. The hosted workflow runs that same
command on Linux for both interpreters after checking `uv.lock` against
`pyproject.toml`, exercising the documented `uv run --locked` checkout
quickstart, building the wheel and sdist, installing the wheel into a fresh
environment and smoke-testing package data, imports and the `gnn-execute`
entry point. Hosted CI does not provision the native scientific runtimes, so
it records the worker probes as expected skips. Set `PYMDP_PYTHON`,
`RXINFER_JULIA` and optionally `RXINFER_PROJECT` locally to exercise the
scientific engines on a rectangular three-outcome test case. Without those
variables, the worker probes report expected skips; record them with the test
results. Checked-in receipts in `evidence/` describe specific catalog
measurements. The manuscript gives commands that reproduce them.
