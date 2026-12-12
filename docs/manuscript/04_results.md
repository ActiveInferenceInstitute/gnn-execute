# Agreement on noisy, fully observable and asymmetric observation models

Both native engines passed all three comparisons on Linux at the declared absolute tolerance of $10^{-8}$. The PyMDP worker reported PyMDP 1.0.5, JAX 0.12.1 and Python 3.14.10 on CPU. The Julia graph reported RxInfer 6.1.0 and Julia 1.13.2. The first two cases use the pinned core catalog. The asymmetric model is the local orientation and prior-handling probe.

| Model | Observation | Reference posterior in state order | PyMDP maximum error | RxInfer maximum error |
| --- | ---: | --- | ---: | ---: |
| Noisy binary state | 0 | (4/5, 1/5) | 2.78e-17 | 0 |
| Fully observable state | 2 | (0, 0, 1, 0) | 6.66e-16 | 1.2e-11 |
| Rectangular likelihood | 0 | (2/3, 1/3) | 1.11e-16 | 1.11e-16 |

For the noisy binary readout, PyMDP returned $(0.8, 0.20000000000000004)$ and RxInfer returned $(0.8, 0.2)$. For the perfectly observed outcome, PyMDP assigned the identified state probability $0.9999999999999993$. RxInfer assigned it $0.999999999988$ and assigned each of the other states approximately $4\times 10^{-12}$. The table reports the largest absolute component difference from the rational reference. The figure uses the original probability scale, on which these numerical differences are too small to resolve visually.

![Initial posterior probabilities for every state in the two catalog measurements. Marker shape identifies the rational reference, PyMDP or RxInfer. Vertical offsets separate overlapping probabilities. Horizontal position encodes the inferred probability. State and observation numbering begins at zero.](figures/posterior-agreement.png)

The factorized catalog model contains two state factors and two observation modalities. Both backend requests were refused by the same admission rule. Each refusal records the input digests and the reason for the decision. The native worker starts only for an admitted case.

The controlled extension tested two actions with the same readings (zero
followed by two). Both native engines returned the first posterior $(2/3,1/3)$
within the stated tolerance. The second posterior was $(11/39,28/39)$ for
action zero and $(11/144,133/144)$ for action one. Across the four engine-action
runs the maximum absolute error was at most $1.12 \times 10^{-16}$.
PyMDP used native transition prediction and exact categorical updates. RxInfer
passed the first filtered posterior to a second graph with a transition and
the second observation.
