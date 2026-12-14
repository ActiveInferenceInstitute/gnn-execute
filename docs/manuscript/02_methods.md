# Source binding, admitted model class and rational reference

The catalog supplies two independently named byte sequences for each case. One is the Markdown model. The other is the JSON record produced by the core extractor. The runner hashes each sequence, verifies the record's source digest and optionally checks that the pair occurs exactly once in the supplied catalog. A successful lookup associates the operation with a model identifier and a core Git revision. These checks protect a caller using a trusted catalog against accidental substitution and stale cached records.

For a hidden state $s$, an observed outcome $o$, initial prior $D_s$ and matrix $A_{o,s}=P(o\mid s)$, the reference posterior is

$$
q(s\mid o)=\frac{A_{o,s}D_s}{\sum_{j} A_{o,j}D_j}.
$$ {#eq:categorical-bayes-update}

To evaluate [@eq:categorical-bayes-update], the implementation converts each admitted binary float's shortest decimal representation to a rational number before multiplication and summation. Division uses rational arithmetic and converts the final result to binary64 for comparison. This calculation gives the rational reference for those interpreted decimal values. Values that were already rounded by the upstream JSON-to-float conversion inherit that rounding. Refusal checks cover out-of-range indices, zero predictive mass, nonfinite probabilities, dimension mismatches and probability axes that fail absolute normalization tolerance $10^{-9}$.

The test system uses a three-outcome, two-state asymmetric model alongside the catalog models. With a prior of $(0.25,0.75)$ and an observation-zero likelihood row $(0.6,0.1)$, the posterior is $(2/3,1/3)$. This probe detects orientation and prior-handling mistakes that could go unnoticed for a square symmetric matrix. The local fixture is written in GNN. The tagged v6.0.0 reader typechecks its declarations and exports the record consumed by the test.

In the controlled extension we first filter reading zero, select one action
$u$, and predict the next state with its conditional transition probabilities.
We then condition on reading two. For states $x$ (previous) and $y$ (next)
the second update is proportional to
$A_{2y}\sum_x B_{yxu} q_0(x)$. The first posterior only conditions on the first
reading. The independent rational reference enumerates the latent paths, with
the transition axes declared as next state, previous state and action.
