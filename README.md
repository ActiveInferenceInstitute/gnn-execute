# gnn-execute

**Cite v2027.1.1** · [Preprint DOI 10.5281/zenodo.25662378](https://doi.org/10.5281/zenodo.25662378) · [All versions](https://doi.org/10.5281/zenodo.25308239) · [Archived v2026.12.16 DOI 10.5281/zenodo.25308240](https://doi.org/10.5281/zenodo.25308240) · [Releases](https://github.com/ActiveInferenceInstitute/gnn-execute/releases)

Run a categorical observation update or a controlled filter on a source-bound Generalized Notation Notation model using native PyMDP or RxInfer. The runner checks the resulting posterior against a finite Bayes calculation and writes an evidence receipt. Scientific packages run in separate processes.

## Version 2027.1.1

Calendar version bump aligning `pyproject.toml`, `__version__`, `CITATION.cff`, `uv.lock`, and `.github/calendar-release.json` (`v2027.01.01`). Historical receipts and archived Zenodo version DOI `10.5281/zenodo.25308240` remain bound to `v2026.12.16`.

## Version 2026.12.16

The [study runner](src/gnn_execute/study.py) binds a model record, settings and local operators before evaluating matched observations. It protects bound files from receipt aliases, hashes the verified input bytes and keeps operator output separate from the JSON result. Keep earlier [worker receipts](evidence/README.md) with the runtime that produced them. For the 2026.12.12 controlled measurements, the [historical contract test](tests/test_controlled.py) fixes that executor version independently of the evidence and rechecks the source, worker, selectors and posteriors. The live verifier rejects the archived receipt against a current plan. Generate new receipts for new executions.

## Inspect a plan without installing a scientific worker

From the checkout on Linux with uv and Python 3.14, run the asymmetric
fixture. Its three observation rows and two state columns make an axis
swap visible.

```sh
uv run --locked --python 3.14 gnn-execute plan examples/asymmetric_observation.record.json \
  --source examples/asymmetric_observation.gnn.md --backend pymdp --observation 0
```

Look for a `planned` status and an `expected_posterior` near
`[0.666667, 0.333333]`. The executor derives these probabilities locally.
Only `run` invokes the selected engine. The [receipt contract](docs/contract.md)
explains which inputs and worker identity a later verifier checks.

The [paired simulation guide](docs/study.md) runs a sensor example with two decision rules and three scenarios through the study subcommand.

## Install a release

Use Python 3.14 or 3.15 on Linux and an authenticated GitHub CLI with access
to [the repository releases](https://github.com/ActiveInferenceInstitute/gnn-execute/releases).
The commands below select the latest wheel. To reproduce a study, set
`tag` to its published tag before downloading. Keep the tag and the wheel
digest with the result. Checkout examples use files from this repository.

```sh
repo=ActiveInferenceInstitute/gnn-execute
tag="$(gh release view --repo "$repo" --json tagName --jq .tagName)"
downloads="$(mktemp -d)"
gh release download "$tag" --repo "$repo" --pattern 'gnn_execute-*-py3-none-any.whl' --dir "$downloads"
uv tool install --python 3.14 --no-index "$downloads"/gnn_execute-*-py3-none-any.whl
```

## Quick start

Install [gnn-models](https://github.com/ActiveInferenceInstitute/gnn-models#install-a-release) alongside the executor. Use a fresh working directory to export the exact catalog inputs and plan a different update.

```sh
gnn-models source two_state_bistable > model.md
gnn-models record two_state_bistable > record.json
gnn-models list > catalog.json
gnn-execute plan record.json --source model.md --catalog catalog.json --backend pymdp --observation 0
```

For native execution, follow the [runtime guide](docs/runtimes.md) and set
`PYMDP_PYTHON` to that environment’s Python executable. Run these commands
in the directory containing the three exports.

```sh
gnn-execute run record.json --source model.md --catalog catalog.json \
  --backend pymdp --observation 0 --runtime "${PYMDP_PYTHON:?Set the worker interpreter}" --receipt result.json
gnn-execute verify record.json --source model.md --catalog catalog.json \
  --backend pymdp --observation 0 --receipt result.json
```

Check the `passed` receipt before interpreting the measured posterior.
Verification checks the saved result against the same input bytes and
worker identity without rerunning inference.

The v1 operation uses the initial state prior and one likelihood row. The two-state example has a uniform prior and an observation-zero likelihood of 0.8 and 0.2 across its two states. The posterior is therefore 0.8 and 0.2.

- [Documentation and architecture](docs/README.md)
- [Methods manuscript and replication evidence](docs/manuscript/README.md)
- [Local qualification gate](AGENTS.md#qualify-a-change-locally)

## Controlled filtering

The controlled fixture adds a two-observation study with one declared action
between observations. The selected action changes the next filtered posterior
while the first posterior retains its value.

    gnn-execute plan examples/controlled_observation.record.json \
      --source examples/controlled_observation.gnn.md \
      --catalog examples/controlled_observation.reference.json \
      --backend pymdp --observations 0 2 --actions 0

For observations 0 and 2, action 0 gives a final posterior of
`[11/39, 28/39]`. Repeat the plan with `--actions 1` to obtain
`[11/144, 133/144]`. [Inspect both native receipts](evidence/README.md)
and [compare the plotted results](https://github.com/ActiveInferenceInstitute/gnn-viz/blob/main/docs/verification.md#compare-the-retained-controlled-trials).

[Controlled operation and receipt fields](docs/contract.md#controlled-filter) ·
[Native qualification and archived replay](evidence/README.md) ·
[Citation](CITATION.cff) · [Attribution](NOTICE)

[Contributing](https://github.com/ActiveInferenceInstitute/.github/blob/main/CONTRIBUTING.md) · [Security policy](https://github.com/ActiveInferenceInstitute/.github/blob/main/SECURITY.md)

## Active Inference Skills

See the [repository skill bundle](skills/README.md) for portable procedures, their source revisions, and installation instructions.
