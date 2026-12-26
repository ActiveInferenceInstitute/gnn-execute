# Reproducing the comparisons

The repository's native runtime guide describes Linux provisioning. Install the runner and check out the sibling gnn-models catalog. Pass the data directory containing the unchanged catalog, source models and extracted records to the replication script. Each invocation runs two supported cases, verifies their receipts offline and requires an explicit refusal for the two-factor case.

Run these commands from the checkout root with `gnn-execute` importable by the chosen interpreter: set `PYTHONPATH=src` in a clean checkout (the block exports the absolute `$PWD/src`), or run the script with the Python from a `uv tool install` environment. The script launches `sys.executable -m gnn_execute` for each case, so the child uses the same interpreter.

```sh
export PYTHONPATH="$PWD/src"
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

The receipts name the core revisions that were current when they were recorded. The public history of the core repository was rewritten on 24 December 2026. Revision `ea5132424026` is now `f3645690ecc6`, and revision `574a43ed2567` is now `fe5f9cc0d717`. Each pair has the same Git tree, so the source files are identical.

# Conclusion

One observation, a rectangular likelihood and a nonuniform prior are enough to expose a transposed matrix or a dropped prior. Both native engines reproduced the exact posterior for every admitted case, within the declared tolerance. The two-factor model was refused, and the receipt gives the reason. The controlled case adds a test of the transition axes, because the two actions lead to different posteriors after identical readings. The derivation shows where such a test loses its power. At a prior of 1/15 the two actions agree. The same method can extend to several factors, longer histories and policy selection, provided each new case starts from an expectation derived independently of the engine.

# Availability

The runner, the receipts and the figure sources are in the [public repository](https://github.com/ActiveInferenceInstitute/gnn-execute). Version 2026.12.16 of the software is archived on Zenodo [@gnnexecute], as is the catalog that supplies the reference models [@gnnmodels]. The repository, including this text and its figures, is available under the Apache License 2.0.

## Authorship and AI assistance

Daniel Ari Friedman is the named author. AI tools assisted with numerical checks, literature search, figures and writing. This is a preprint. The computational checks do not constitute independent peer review.
