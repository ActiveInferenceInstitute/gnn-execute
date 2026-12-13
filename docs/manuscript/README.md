# Methods manuscript

The numbered Markdown chapters give the scientific question, formal update, backend implementation, empirical results and limitations. The experimental inputs come from a pinned core revision through the gnn-models catalog. Receipts for each measurement are stored in the repository's [evidence directory](../../evidence/). The [native runtime guide](../runtimes.md) describes per-engine provisioning.

[Read the five visual pages](../graphical-abstracts.md) · [Configuration](config.yaml) · [References](references.bib)

## Chapters

[Abstract](00_abstract.md) · [A one-observation experiment for model execution](01_introduction.md) · [Source binding, admitted model class and rational reference](02_methods.md) · [Independent engine calls and receipt qualification](03_native.md) · [Agreement on noisy, fully observable and asymmetric observation models](04_results.md) · [Interpretation, threats to validity and wider model classes](05_discussion.md) · [Reproducing the comparisons](06_reproducibility.md)

## Publication

From this repository use a checkout of [GNN core at b9a379eb](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/tree/b9a379eb526d9c664fd0b572856c56b9de8c96e8) as `CORE`. The [build guide](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/b9a379eb526d9c664fd0b572856c56b9de8c96e8/docs/development/research_papers.md#native-pdf-and-offline-html) covers the required fonts, Pandoc, librsvg, XeLaTeX and the locked [docxology/template checkout](https://github.com/docxology/template/tree/c8f4a979978f103d7ab4631b6fc8a38dee36a34f). Export both `CORE` and `TEMPLATE_ROOT` as absolute paths.

```sh
PY="$TEMPLATE_ROOT/.venv/bin/python"
PYTHONPATH="$CORE/scripts" "$PY" scripts/illustrate.py --check
"$PY" "$CORE/scripts/research_paper.py" check --repo .
"$PY" "$CORE/scripts/research_paper.py" build --repo . --out build/paper
```

Open `build/paper/paper.pdf` and `build/paper/index.html` offline. Verify the cover, the four captioned illustrations, contents and body in sequence in the PDF. The HTML includes the same five images. Compare the recorded inputs, template revision and output digests in `build/paper/manifest.json` when sharing the files.
