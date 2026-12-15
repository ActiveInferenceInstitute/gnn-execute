# Development

Use the [checkout plan](README.md#inspect-a-plan-without-installing-a-scientific-worker)
to separate input admission from native dispatch. Inspect the
[contract](docs/contract.md) before changing any receipt or status.

## Qualify a change locally

Run the local gate on the exact proposed commit before merging. From the
checkout root on Linux, use both supported interpreters. Record the commit
SHA, the Python versions and the result of each run with the review.

```sh
PYTHON="$(uv python find 3.14)" ./run.sh
PYTHON="$(uv python find 3.15)" ./run.sh
```

The [one-step tests](tests/test_execution.py) and
[controlled filters](tests/test_controlled.py) select real worker probes via
`PYMDP_PYTHON` and `RXINFER_JULIA`. Set `RXINFER_PROJECT` when supplying a
Julia project. Report skipped probes with the test results. For a worker
change, follow the [runtime guide](docs/runtimes.md), requalify the affected
engine and retain new receipts separately before updating empirical claims.

## Review evidence

- Check source, record and catalog digests before interpreting a numerical
  discrepancy. The [importer guide](.github/GNN.md) specifies the tagged
  reader for conformance.
- Keep `planned` and `passed` distinct. Both return exit code zero. Check
  the [CLI status mapping](src/gnn_execute/cli.py) for refusal, unavailability
  and failures, and exercise the mismatched-input cases.
- Preserve [archived receipts](evidence/README.md) and use their original
  worker and catalog versions for historical replay. Keep manuscript
  regeneration separate from backend qualification.

## Read the Institute readiness results

The executor invokes selected workers from a local command. A receipt reader can pass its own checks without having exercised either native worker.

The [readiness manifest](.aii/readiness.json) declares the Python library
tier because the package does not operate a persistent HTTP service.
Its baseline identifies the default commit examined before adoption.
Keep the local commands above as the project checks. Record the candidate
commit, interpreter, command, exit status, executed tests and skips together.
A missing hosted check stays missing in the Institute report. The manifest
grants no waivers and publishes no status.
