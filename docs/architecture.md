# From a model record to native evidence

Core GNN parses source text, typechecks the model and emits a model record. The private model catalog preserves selected source/record pairs and associates them with a revision and reference observation. An installed executor needs only the caller's exported files. The optional catalog check links those bytes to an entry and revision.

The admission module validates probability values, tensor orientation and observation support. The execution module gives each fixed worker only the admitted numeric arrays. Each worker performs its own inference. The host compares the resulting posterior with a rational calculation and serializes the evidence. The host process has no import dependency on Julia, RxInfer, PyMDP, JAX or the core GNN pipeline.

Routing consumes messages between models. Orchestration owns scheduling, approvals, retries and persistence. A caller can run this executable as one numerical step and keep its receipt alongside its session record. Visualization can plot the posterior from the receipt after checking its status. The core simulation and rendering pipeline continues to serve full trajectories and other frameworks.

## Family interfaces

| Producer or consumer | Handoff |
| --- | --- |
| [Core GNN](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation) | Exports the versioned model record after parsing and extraction. |
| [gnn-models](https://github.com/ActiveInferenceInstitute/gnn-models) | Exports source, record and catalog bytes consumed by the executor. |
| [gnn-router](https://github.com/ActiveInferenceInstitute/gnn-router) and [gnn-orchestrate](https://github.com/ActiveInferenceInstitute/gnn-orchestrate) | Own message delivery and run history. Callers retain the native execution receipt with the corresponding observation step. |
| [gnn-viz](https://github.com/ActiveInferenceInstitute/gnn-viz) | Displays a disclosed belief series. A caller constructing a series from verified receipts supplies the state labels, temporal ordering and run provenance. |
