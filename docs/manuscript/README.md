# Methods manuscript

**Preprint** · [DOI 10.5281/zenodo.25644636](https://doi.org/10.5281/zenodo.25644636)

The numbered Markdown chapters give the scientific question, formal update, backend implementation, empirical results and limitations. The experimental inputs come from a pinned core revision through the gnn-models catalog. Receipts for each measurement are stored in the repository's [evidence directory](../../evidence/). The [native runtime guide](../runtimes.md) describes per-engine provisioning.

[Read the five visual pages](../graphical-abstracts.md) · [Configuration](config.yaml) · [References](references.bib)

## Chapters

[Abstract](00_abstract.md) · [A one-observation experiment for model execution](01_introduction.md) · [Source binding, admitted model class and rational reference](02_methods.md) · [Independent engine calls and receipt qualification](03_native.md) · [Agreement on noisy, fully observable and asymmetric observation models](04_results.md) · [Interpretation, threats to validity and wider model classes](05_discussion.md) · [Reproducing the comparisons](06_reproducibility.md)

## Publication

The recorded fixtures were produced with the v6.0.0 reader pinned in [`.github/gnn-pin.json`](../../.github/gnn-pin.json) (`fe5f9cc0`, recorded in the receipts by its earlier identifier `574a43ed`); the `2a464a6c` checkout below is only the publication toolchain (`research_paper.py` and its template), not the reader that produced the evidence.

From this repository use a checkout of [GNN core at 2a464a6c](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/tree/2a464a6c794cbd923497dcdfbdb3263a9961ea11) as `CORE`. The [build guide](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/2a464a6c794cbd923497dcdfbdb3263a9961ea11/docs/development/research_papers.md#native-pdf-and-offline-html) covers the required fonts, Pandoc, librsvg, XeLaTeX and the locked [docxology/template checkout](https://github.com/docxology/template/tree/c8f4a979978f103d7ab4631b6fc8a38dee36a34f). Export both `CORE` and `TEMPLATE_ROOT` as absolute paths.

Install the [equation tools](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/2a464a6c794cbd923497dcdfbdb3263a9961ea11/docs/development/research_papers.md#number-the-same-equations-in-both-editions) once using the tested aii-publish revision in the guide. Set `AII_PUBLISH` to its absolute executable path. The builder checks that every labeled display has the same number in both editions. In `manifest.json`, `template.equation_pages` gives physical PDF pages including the cover.

```sh
export AII_PUBLISH="$HOME/gnn-equation-tools/.venv/bin/aii-publish"
PY="$TEMPLATE_ROOT/.venv/bin/python"
PYTHONPATH="$CORE/scripts" "$PY" scripts/illustrate.py --check
"$PY" "$CORE/scripts/research_paper.py" check --repo .
"$PY" "$CORE/scripts/research_paper.py" build --repo . --out build/paper
```

Open `build/paper/paper.pdf` and `build/paper/index.html` offline. Verify the cover, the four captioned illustrations, contents and body in sequence in the PDF. The HTML includes the same five images. Compare the recorded inputs, template revision and output digests in `build/paper/manifest.json` when sharing the files.
