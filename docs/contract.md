# Model admission and execution receipts

The public CLI exposes `plan`, `run` and `verify`. Each takes one record filename, `--source`, `--backend pymdp|rxinfer`, and a zero-based integer `--observation`. Optional `--catalog` supplies a `gnn-model-catalog/v1` file that must bind exactly one pair of source and record digests. Callers may also provide an independent `--record-sha256 sha256:...` obtained from their own trusted manifest. The source bytes must match the digest already carried by the record. Treat the catalog or record as originating from an exporter you trust.

The decoder rejects repeated keys at any depth, nonfinite numeric literals and floating-point overflow in records, catalogs, receipts and native output.

The admitted `gnn-model-record/v1` must report compliance, clean extraction, discrete state, one state factor and one observation modality. A has shape outcomes × states and each column sums to one. D has one entry per state and sums to one. Both parameters must be explicit. Values are finite probabilities. The absolute normalization tolerance is 10⁻⁹. An observation with zero prior predictive mass is refused.

| Receipt status | Exit code | Interpretation |
| --- | --- | --- |
| planned | 0 | The model passed admission. The native worker has yet to run. |
| passed | 0 | The native posterior agrees with the independent baseline to absolute tolerance 10⁻⁸. |
| refused | 2 | A source, schema, parameter, catalog or support check failed. |
| unavailable | 3 | The requested executable, project or scientific import was absent. |
| failed | 4 | The runtime failed, timed out, returned invalid output or disagreed with the baseline. |

The CLI exit codes above describe the overall request. When a worker exits
with a nonzero code, the receipt preserves that worker code in `exit_code`
and records its diagnostic in `detail`. A worker uses 69 to signal an
unavailable dependency. Other nonzero worker codes indicate failure. If the
executable itself is missing, the receipt has no worker exit code.

Receipts use `gnn-execution-receipt/v1`. Successful runs identify the worker byte digest, source, record, selector, operation, reference, observed posterior, maximum absolute error, tolerance and observed runtime versions. The output digest binds the runtime object and returned posterior using sorted compact JSON encoded as UTF-8. Julia receipts also record available project and manifest hashes. Catalog-bound receipts carry the catalog file digest, model ID and core revision. The receipt path is replaced atomically. The same JSON is emitted to standard output.

`verify` recomputes admission, input and worker identity, output digest and numerical agreement. It checks a saved receipt offline. A party who controls a receipt can recompute its digests. Execution authenticity requires retaining the trusted run log or independently rerunning the worker.

The saved selector must have the same integer indices as the CLI request.
For a single reading, `observation` is an integer. Controlled receipts carry
integer arrays in `observations` and `actions`. For example, `[true]` and
`[1.0]` both fail verification against action `[1]` with exit code 4.
Controlled reference cases follow the same integer rule at admission.
This check leaves posterior tolerances unchanged.

Verify the receipt against the source, record and requested indices before
passing it to [gnn-viz](https://github.com/ActiveInferenceInstitute/gnn-viz/blob/main/docs/formats.md).
The viewer checks the supplied controlled data, output digest and numerical
agreement. The viewer alone cannot identify which action was requested.

## Controlled filter

Use the observations selector with two zero-based reading indices and the
actions selector with one zero-based action index. The operation computes one
transition between observations for one latent-state factor, one observation
modality and one control factor. It admits an explicit B tensor with ordered
axes (next state, previous state, action). Each slice for a fixed previous
state and action sums to one over next states. Adding a second reading only
affects the second filtered posterior.

The controlled operation records gnn-execution-receipt/v2 with operation
categorical-controlled-filter. It records observations, actions, positional
state labels, step-major expected and observed posteriors, and the largest
absolute error across both steps. The output digest covers runtime identity
and observed posteriors. The verifier separately recomputes selector, model,
worker, label and analytical agreement against the supplied files and flags.

For controlled filtering, give the catalog option a
gnn-controlled-reference/v1 asset exported by gnn-models. It binds the source,
reader and record, the selected readings and action, and their expected
rational posteriors. The receipt includes the exact reference-file hash. For
the single-observation operation the same option selects a
gnn-model-catalog/v1 manifest.

## Paired studies

[`study plan`](study.md) checks the bound graph and scenario settings
without importing operators. Effective settings must be distinct in sorted,
compact JSON. `study run`, `study quick` and `study verify` refuse
disagreement between the bound parameters or settings and the operator's
declarations before generating any worlds. These comparisons ignore object
key order but distinguish values such as `0`, `0.0` and `-0.0`.

The contrast is the mean of proposal-minus-baseline differences across
paired seeds. Differences and the sample variance divided by the number of
pairs are computed as exact ratios. The standard error is the square root
rounded directly to the nearest binary64 value, including subnormals,
with ties going to the even significand. It can fit even if the sample
standard deviation itself would overflow. An integral contrast or an
integral mean of integer scores stays a JSON integer. Integral contrasts
may have at most 4,300 decimal digits, excluding the sign, or fewer if
Python is configured with a lower limit. A contrast above this limit or
a summary that would require a nonfinite float is refused with exit code 2
on run or replay, without replacing an existing receipt.

`study run` refuses receipt paths that alias any bound input file. After
checking the bound graph and settings, it pins the receipt directory
and checks the destination before loading the operator module. Moving
or redirecting the receipt parent's pathname during operator initialization
or execution does not redirect the write. Immediately before atomically replacing
the destination, the run checks for aliases to both the admitted input
files and the files at their current paths. All bound inputs must still
exist at their current paths, even when there is no receipt yet. A vacant
bound input pathname is not a valid receipt destination, and an admitted
file moved to the receipt pathname as a backup is not overwritten. These
checks do not protect against hostile concurrent filesystem changes.
On platforms with search-only directory descriptors, write and search
permission suffice.
