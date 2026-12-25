# Generalized Notation Notation compatibility

The [pinned reader](gnn-pin.json) parses the original asymmetric model and checks its declared dimensions. Two additional measured records come from the gnn-models catalog. Their catalog revision is recorded in each execution receipt. From this repository run the importer with a checkout or installation of the pinned core.

```sh
python -m gnn.importers check --repo . --require-pointer --typecheck --expected-tag v6.0.0 --expected-commit fe5f9cc0d717e71e3855e0029843da4cc98ef3d4
```

The scientific notation and the tagged reader are maintained in [Generalized Notation Notation](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/tree/v6.0.0).
