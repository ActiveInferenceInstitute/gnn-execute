# Native qualification receipts

The JSON files preserve the exact native output values used in the paper. The catalog cases bind their source and record digests to entries in gnn-models. The separately labeled asymmetric probe uses this repository’s original GNN model. The supported cases are `two_state_bistable` (observation 0) and `simple_mdp` (observation 2). The `factorized_posterior` case exercises the unsupported-factor refusal.

Run the commands in the [replication chapter](../docs/manuscript/06_reproducibility.md) to create a fresh evidence directory. To regenerate the figure, install Matplotlib and run the following from the repository root.

```sh
python scripts/plot_qualification.py evidence docs/manuscript/figures/posterior-agreement.png
```

The source-bound run receipts contain runtime identity. The local host tests also accept an engine path for a rectangular three-outcome probe using the upstream-checked fixture under `examples/`.

## Controlled filtering, 2026.12.12

The two new action choices were executed with PyMDP 1.0.5 and JAX 0.12.1 on
CPU and RxInfer 6.1.0 on Julia 1.13.2. The first observation was zero and the
second was two. Each receipt binds the same source, record and
[rational reference](../examples/controlled_observation.reference.json). The
two native workers met the reference to at most 1.12 × 10⁻¹⁶ across all four runs.
The [PyMDP CPU lock verification](pymdp-cpu-lock.json) binds the exact
scientific environment to both PyMDP receipts.

| Action | Exact first posterior | Exact second posterior | Receipts |
| --- | --- | --- | --- |
| 0 | 2/3, 1/3 | 11/39, 28/39 | [PyMDP](pymdp-controlled-action-0.json), [RxInfer](rxinfer-controlled-action-0.json) |
| 1 | 2/3, 1/3 | 11/144, 133/144 | [PyMDP](pymdp-controlled-action-1.json), [RxInfer](rxinfer-controlled-action-1.json) |

## Replay the archived v1 evidence

Use the original installed wheels to confirm the original executor version,
worker bytes and catalog. The archived release wheels have the following
SHA-256 digests.

| Wheel | SHA-256 |
| --- | --- |
| gnn_models-0.1.0-py3-none-any.whl | 4a08ee91fa0d2f517b8b5e7cac722d4694f775ad9376ba7b88808373830d20c2 |
| gnn_execute-0.1.0-py3-none-any.whl | 8f0353b48e681451bec5701487cce48949cb85caaf16860b23d37a3a3b824c18 |

Compute the wheel digests before installing both from the archived delivery
into a fresh Python 3.14 or 3.15 environment. Run the archived verifier with
that environment's Python from this repository root.

    /path/to/archived-venv/bin/python scripts/verify_legacy.py

It verifies six historical passing receipts offline and re-derives the two
historical factorized-model refusals.
