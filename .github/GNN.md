# Generalized Notation Notation compatibility

The [pinned reader](gnn-pin.json) parses the original asymmetric model and checks its declared dimensions. Two additional measured records come from the gnn-models catalog. Their catalog revision is recorded in each execution receipt. From this repository run the importer with a checkout or installation of the pinned core.

```sh
python -m gnn.importers check --repo . --require-pointer --typecheck --expected-tag v6.0.0 --expected-commit 574a43ed25670d52e1e6c0a8418ab25cb2f47041
```

The scientific notation and the tagged reader are maintained in [Generalized Notation Notation](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/tree/v6.0.0).
