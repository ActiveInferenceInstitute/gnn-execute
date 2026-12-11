# Methods manuscript

The numbered Markdown chapters give the scientific question, formal update, backend implementation, empirical results and limitations. The experimental inputs come from a pinned core revision through the gnn-models catalog. Receipts for each measurement are stored in the repository's [evidence directory](../../evidence/). The [native runtime guide](../runtimes.md) describes per-engine provisioning.

Use the core GNN paper builder from this repository's root. Substitute your core checkout path for `$CORE`.

```sh
python "$CORE/scripts/research_paper.py" check --repo .
python "$CORE/scripts/research_paper.py" build --repo . --out build/manuscript
```
