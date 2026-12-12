# gnn-execute

Run a single categorical observation update on a source-bound Generalized Notation Notation model using native PyMDP or RxInfer. The runner checks the resulting posterior against a finite Bayes calculation and writes an evidence receipt. Scientific packages run in separate processes.

The repository includes an [asymmetric three-outcome example](examples/asymmetric_observation.gnn.md) and its [upstream-generated record](examples/asymmetric_observation.record.json). Its observation-zero posterior is two thirds and one third.

## Quick start

Install this repository with `uv tool install .` on Linux and Python 3.14 or newer. From an installed sibling `gnn-models` catalog, export the example as follows.

```sh
gnn-models source two_state_bistable > model.md
gnn-models record two_state_bistable > record.json
gnn-models list > catalog.json
gnn-execute plan record.json --source model.md --catalog catalog.json --backend pymdp --observation 0
```

Provision the scientific interpreter in the [native runtime guide](docs/runtimes.md). Add `--runtime /path/to/python --receipt result.json` to the example and use `run` for native execution. Replace `run` by `verify` to recompute local identity and agreement for the receipt. Verification of catalog-bound receipts requires the identical catalog bytes.

The v1 operation uses the initial state prior and one likelihood row. The two-state example has a uniform prior and an observation-zero likelihood of 0.8 and 0.2 across its two states. The posterior is therefore 0.8 and 0.2.

- [Documentation and architecture](docs/README.md)
- [Methods manuscript and replication evidence](docs/manuscript/README.md)
- [Local test command](run.sh)

## Controlled filtering

The controlled fixture adds a two-observation study with one declared action
between observations. The selected action changes the next filtered posterior
while the first posterior retains its value.

    gnn-execute plan examples/controlled_observation.record.json \
      --source examples/controlled_observation.gnn.md \
      --catalog examples/controlled_observation.reference.json \
      --backend pymdp --observations 0 2 --actions 0

[Controlled operation and receipt fields](docs/contract.md#controlled-filter) ·
[Native qualification and archived replay](evidence/README.md) ·
[Attribution](NOTICE)
