---
name: aii-qualify-gnn-native-execution
description: "Bind an original two-state GNN model record to a native worker admission plan, then verify optional local execution against an independent posterior."
---


# Qualify GNN native execution

Use this when a reviewed GNN model is about to enter a native categorical worker. Preserve source validation, worker admission, execution, and numeric verification as distinct observations.

## Procedure

1. Pin the installed catalog and executor separately. Export the exact source, record and catalog bytes and independently compute their hashes.
2. Record the requested backend and zero-based observation. Inspect the planned admission for the source/catalog binding and expected update scope, then test one changed-source control.
3. If an approved compatible local worker is available, invoke the pinned executor's run and verify subcommands with those same inputs. Preserve the receipt before extracting beliefs.
4. Compute the normalized likelihood-times-prior posterior independently from the pinned model. Use the state order of the pinned model’s prior and likelihood columns when comparing the position-only vector with the executor’s documented tolerance.

## Boundary

Keep the recorded scope at planned admission if a native worker is unavailable. An admitted plan with the wrong observation can answer a different scientific question.

## First check

Open the [worked case](references/two-state-admission.md) for the positive, nearby, and rejected inputs.

## Inputs

- Pinned Linux gnn-models and gnn-execute installations
- Original model, record, catalog bytes and observation
- Approved compatible local worker for execution

## Expected outputs

- Plan bound to input identities and backend
- Native receipt and analytic comparison when the worker actually runs

## Skill prerequisites

- aii-validate-gnn-model-record

## Sources

- <https://github.com/ActiveInferenceInstitute/gnn-execute/blob/3b26a3f93fe602fbca75062df69f22ed5569d2cc/README.md>
- <https://github.com/ActiveInferenceInstitute/gnn-models/blob/07787fd681e856cdb6abaf07339103f81b7ae53c/README.md>
