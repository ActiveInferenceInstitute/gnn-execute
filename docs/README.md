# Documentation

| Guide | Reader's question |
| --- | --- |
| [Architecture and ownership](architecture.md) | Where does the worker fit in the GNN family? |
| [Execution contract](contract.md) | Which inputs are admitted and which status will a caller receive? |
| [Native runtime guide](runtimes.md) | How do I install and run the engines locally? |
| [Methods manuscript](manuscript/README.md) | What did the qualification experiments establish? |

[Graphical abstracts and source data](graphical-abstracts.md) · [Rebuild the paper](manuscript/README.md#publication)

## Would a transposed likelihood pass this example?

Fix an observation in the [categorical model](manuscript/02_methods.md). Multiply each
state’s prior by its likelihood of that observation and normalize over states. Compare
the result with the [native executions](manuscript/03_native.md), keeping the axis
convention explicit. Repeat with an asymmetric likelihood to expose a transpose.
