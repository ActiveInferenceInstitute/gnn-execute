# Run a paired study with a GNN episode graph

The [sensor example](../examples/paired/studies/sensor/model.gnn.md) compares a constant prediction with using the reading of a shifted sensor. Both decisions see the same observation of the same hidden bit. The sensor error is the score to minimize. Recovery records an exact prediction.

From the checkout root, use Python 3.14 or 3.15 and a fresh output location.

```sh
export PYTHONPATH=src
python -m gnn_execute study plan sensor --root examples/paired
python -m gnn_execute study run sensor --root examples/paired --receipt result.json
python -m gnn_execute study quick sensor --root examples/paired --receipt result.json
python -m gnn_execute study verify sensor --root examples/paired --receipt result.json
```

Planning checks the static inputs without importing Python operators. Execution, quick checks and full verification run the selected Python module with your account's privileges. Use only a trusted checkout. Review the module and its dependencies first. Input digests establish consistency with the local binding. Authenticate the binding separately. The host must provide the dependencies of the application.

## Interpret the result

For alternating zeros and ones the constant rule has average absolute error one half. A readout shifted by a nonnegative integer has absolute error equal to that shift. The proposed score minus the baseline score is therefore −0.5, +0.5 and +1.5 for offsets 0, 1 and 2. A negative contrast favors the proposed rule here. The repeated deterministic example has no sampling interpretation.

The receipt includes per-seed observation and action digests, paired scores and recovery, counts of favorable, adverse and tied pairs, and a paired standard error.

Observation and action digests use sorted JSON with string keys at every depth. Tuples and lists both encode as arrays. The runner preserves finite Python floats at round-trip precision in digests and rows. Each score difference is computed exactly from the recorded integers and binary floats before counting wins, losses and ties or estimating the paired mean and standard error. An integral paired mean is emitted as an integer. Other paired means and the standard error use floating point. Use the reported paired contrast directly, since subtracting rounded arm means can lose a small effect.

The quick check compares the first and last rows of each phase using the same JSON encoding. A change from `0` to `0.0` in a sampled score is detectable even when the numbers compare equal. Run full verification to replay every row.

Keep earlier receipts with the runner that produced them. The plan binds the runner digest, so generate new receipts separately after this change.

For a stochastic study the standard error assumes independent sampled pairs within a scenario. The two evaluation scenarios share seed labels. Their estimates may be correlated. Shared labels alone do not guarantee that generators consume random draws identically.

## Digest conventions

Paired-study SHA-256 values are bare 64-character lowercase hexadecimal strings: the `files` map in `binding.json`, the plan's `engine` digest, `plan_sha256`, each phase `sha256`, each row's `inputs` and arm `action`, and the `sha256` printed by the CLI. The record's `source.sha256` keeps the categorical `sha256:` prefix; study admission compares it with `sha256:` plus the bound `files.model` digest. Reader commits are bare 40-character lowercase hexadecimal Git commit IDs. Categorical receipts, catalogs and controlled references use prefixed `sha256:` digests; see the [execution contract](contract.md).

## Supply a new study

The study key starts with a lower-case letter and may also contain digits, hyphens and underscores. For a key named `sensor`, provide these regular files under the selected root.

| File | Purpose |
| --- | --- |
| `studies/sensor/model.gnn.md` | Original GNN source |
| `studies/sensor/model.record.json` | A compliant Core v1 reader record including the exact reader commit |
| `settings/sensor.json` | Three distinct numeric overrides of the declared parameters |
| `studies/sensor/operators.py` | Trusted Python implementation |
| `studies/sensor/binding.json` | Study identifier, key, reader version and revision, and SHA-256 digests of the first four files |

The four nodes have ontology roles HiddenState, Observation, Action and Outcome. The allowed edges are state to observation, observation to action, state to outcome and action to outcome. Values can represent structured episodes. The graph specifies information flow at operator boundaries. An application must enforce its own observation timing and avoid hidden side channels. Inspect the [reference operators](../examples/paired/studies/sensor/operators.py) for the required `SPEC` metadata and function signatures. The outcome defaults to the variable name `outcome` when omitted from `SPEC`.

The default allocation starts development at seed 10000 with 64 worlds and each evaluation at 60000 with 128 worlds. Override it in the binding using the following optional member. Each pair gives the first seed and count. Use at least two worlds per phase, a disjoint development range and matching evaluation ranges.

```json
{"allocation": {"development": [0, 16], "mechanism": [100, 50], "stress": [100, 50]}}
```

Each command writes one JSON object to stdout on success. A refused input prints a diagnostic to stderr and returns 2. Without `--receipt` the result goes to `evidence/sensor.json` under the selected root. Running again replaces that receipt. The quick check validates row structure and summaries and replays only the first and last world in each scenario. Use full verification to regenerate every decision and compare the complete receipt bytes. The paired runner uses its own receipt schema independently of the categorical backend commands.

Keep the receipt separate from all five study inputs. The CLI rejects symlink
receipts and existing files that alias any input. It redirects Python prints
from trusted operators to stderr. The reported SHA-256 identifies the bytes
produced by the run or read for verification. A later replacement at that
path needs its own verification.
