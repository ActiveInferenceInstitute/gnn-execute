# Generalized Notation Notation compatibility

The [pinned reader](gnn-pin.json) is GNN v6.0.0 at commit
`fe5f9cc0d717e71e3855e0029843da4cc98ef3d4`. The upstream public history was
rewritten on 24 December 2026, moving every release tag to a new commit with
the same Git tree. The former v6.0.0 commit
`574a43ed25670d52e1e6c0a8418ab25cb2f47041` therefore has the same Git tree as
the current pinned commit; the earlier catalog revision
`ea5132424026d2d3659acff06abbc2eba990fb67` likewise has the same Git tree as
`f3645690ecc6defaabfa243ea64ecc8d9e16ac05`. The rewrite is also recorded in the
[reproducibility chapter](../docs/manuscript/06_reproducibility.md).

Bundled records, the controlled reference and controlled v2 receipts retain the
historical reader identifier `574a43ed25670d52e1e6c0a8418ab25cb2f47041`, and
archived v1 receipts retain the earlier catalog revision
`ea5132424026d2d3659acff06abbc2eba990fb67`; these evidence files are preserved
as recorded and are not rewritten or re-signed.

The paired sensor example under `examples/paired/studies/sensor/` is deliberately
bound to the calendar-versioned reader commit
`65363ceda82a1ee5e048e307bef96078de625829`, version `2026.12.12`, as recorded
in both `binding.json` and `model.record.json`. That binding is distinct from the
pinned v6.0.0 reader; the evidence files are preserved as recorded.

The pinned reader parses the original asymmetric model and checks its declared
dimensions. Two additional measured records come from the gnn-models catalog,
whose revision is recorded in each execution receipt. From this repository run
the importer with a checkout or installation of the pinned core.

```sh
python -m gnn.importers check --repo . --require-pointer --typecheck --expected-tag v6.0.0 --expected-commit fe5f9cc0d717e71e3855e0029843da4cc98ef3d4
```

The importer check reads `.github/gnn-pin.json` and this pointer, validates the
two declared GNN specifications and typechecks them with the installed v6.0.0
reader. It does not read the bundled records or receipts and does not compare
their recorded reader or catalog revisions with the pin; those historical
identifiers name the same tree-identical commits described above.

The scientific notation and the tagged reader are maintained in [Generalized Notation Notation](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/tree/v6.0.0).
