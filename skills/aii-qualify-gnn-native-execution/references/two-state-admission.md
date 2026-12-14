# Qualify GNN native execution with a pinned fixture

Use compatible Linux installations from the two pinned repositories.

```sh
gnn-models source two_state_bistable > model.md
gnn-models record two_state_bistable > record.json
gnn-models list > catalog.json
gnn-execute plan record.json --source model.md --catalog catalog.json --backend pymdp --observation 0
```

Record each file's digest and check the plan's model identity and observation.
For the equal prior and observation-zero likelihoods 0.8 and 0.2, unnormalized
weights are 0.4 and 0.1 and the normalized result is 0.8 and 0.2 in model state
order. Observation one is a valid plan for a different question. Check that
the binding changes and recompute its posterior separately. Alter a copy of
the source bytes or request an out-of-range observation to exercise rejection.
Use `gnn-execute run --help` and `gnn-execute verify --help` from the pinned
installation for the native runtime and receipt arguments. Keep the admission
result separate if that runtime is unavailable.
