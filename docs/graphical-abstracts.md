# From a likelihood to two action histories

[Cover image](manuscript/figures/cover.svg) · [Manuscript](manuscript/README.md) · [Documentation](README.md)

The first reading is shared. Only the supplied control changes. The dark segment on the left represents state zero throughout the paired bars. The lighter segment gives state one.

| PDF page | Illustration | How to read it |
| --- | --- | --- |
| 2 | [Read the matrix](manuscript/figures/likelihood.svg) | The first likelihood row is (0.6, 0.1). Multiply by (1/4, 3/4) and normalize the two masses 3/20 and 3/40. |
| 3 | [Predict](manuscript/figures/filter.svg) | The posterior (2/3, 1/3) passes through two transition slices. State zero receives 11/15 under control zero and 11/30 under control one. |
| 4 | [Condition again](manuscript/figures/contrast.svg) | Reading two weighs state zero by 0.1 and state one by 0.7. The resulting difference in state-zero probability is 385/1872. |
| 5 | [Audit both workers](manuscript/figures/receipts.svg) | The table compares absolute errors for five admitted cases per engine. The two-factor fixture has no numeric error because admission stops first. |

## Check the interpretation

The [exact reference](../examples/controlled_observation.reference.json) fixes the order of the transition axes. The [GNN instrument](../examples/controlled_observation.gnn.md) defines the model. The [receipts](../evidence/) bind each reported result to its worker and inputs. The generator recomputes both controlled histories using fractions and checks the reported maximum errors.

For the complementary state-one plot in gnn-models, exchange the state labels and reverse the sign of the difference. The magnitude is unchanged. No reward or preference enters this contrast. See the [admission contract](contract.md) and [native runtime guide](runtimes.md) before qualifying another engine.

## Rebuild the opening sequence

Use the [publication instructions](manuscript/README.md#publication) to select the renderer. From the repository root, remove the `--check` flag below to regenerate all five SVGs after reviewing a deliberate measurement change.

```sh
PYTHONPATH="$CORE/scripts" python3 scripts/illustrate.py --check
```

The [generator](../scripts/illustrate.py) reads retained inputs. The byte check detects stale art. Reproducing the underlying experiments is a separate step.
