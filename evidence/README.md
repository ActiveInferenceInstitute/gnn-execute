# Native qualification receipts

The JSON files preserve the exact native output values used in the paper. The catalog cases bind their source and record digests to entries in gnn-models. The separately labeled asymmetric probe uses this repository’s original GNN model. The supported cases are `two_state_bistable` (observation 0) and `simple_mdp` (observation 2). The `factorized_posterior` case exercises the unsupported-factor refusal.

Run the commands in the [replication chapter](../docs/manuscript/06_reproducibility.md) to create a fresh evidence directory. To regenerate the figure, install Matplotlib and run the following from the repository root.

```sh
python scripts/plot_qualification.py evidence docs/manuscript/figures/posterior-agreement.png
```

The source-bound run receipts contain runtime identity. The local host tests also accept an engine path for a rectangular three-outcome probe using the upstream-checked fixture under `examples/`.
