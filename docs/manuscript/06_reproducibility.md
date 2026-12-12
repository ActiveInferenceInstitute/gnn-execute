# Reproducing the comparisons

The repository's native runtime guide describes Linux provisioning. Install the runner and check out the sibling gnn-models catalog. Pass the data directory containing the unchanged catalog, source models and extracted records to the replication script. Each invocation runs two supported cases, verifies their receipts offline and requires an explicit refusal for the two-factor case.

```sh
data=../gnn-models/src/gnn_models/data
python examples/qualify.py "$data" --backend pymdp \
  --runtime /path/to/pymdp/python --out results
python examples/qualify.py "$data" --backend rxinfer \
  --runtime /path/to/julia --out results
```

The asymmetric probe is available without a catalog checkout. Run it against the upstream-generated record and the original source.

```sh
gnn-execute run examples/asymmetric_observation.record.json \
  --source examples/asymmetric_observation.gnn.md \
  --backend pymdp --observation 0 \
  --runtime /path/to/pymdp/python \
  --receipt results/pymdp-asymmetric-observation.json
```

For the Julia measurement of the same probe, use `--backend rxinfer`, supply the Julia executable and select a separate receipt path. The scientific Python and Julia installations may live outside the host environment. The Julia manifest records all resolved package versions. The Python receipt identifies the Python, PyMDP and JAX versions observed by the worker. The test suite includes an asymmetric native probe enabled by environment variables and a fast host-only suite. Changing the scientific packages, source bytes or extraction version produces a distinct qualification experiment.

The controlled study uses the checked source and record in the examples
directory. To reproduce either backend, use the controlled observation command
from the project guide and select action zero or action one. The evidence
directory documents the four native receipts and the wheel hashes needed to
verify the archived initial-observation receipts.

The new PyMDP study retains the exact Linux CPU dependency closure and compares
the installed files with the corresponding official wheel records. The native
interpreter used Python 3.14.10. The Julia project and manifest identify the
RxInfer study environment.
