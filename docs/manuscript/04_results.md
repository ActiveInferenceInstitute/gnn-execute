# Agreement on noisy and fully observable catalog models

For the noisy binary model, PyMDP returned $(0.8, 0.20000000000000004)$ for observation zero; the largest component-wise error was $2.78\times10^{-17}$. For the four-state fully observable model, observation two identifies state two uniquely. PyMDP assigned that state probability $0.9999999999999993$ and the other three each approximately $2.22\times10^{-16}$. The largest absolute error was $6.66\times10^{-16}$. Both results fall inside the declared numerical tolerance for this implementation. The runtime reported PyMDP 1.0.5, JAX 0.12.1 and Python 3.14.10 on CPU.

![Initial posterior probabilities for every state in each measured catalog example. Marker shape identifies the exact reference or native engine. A small vertical offset makes overlapping probabilities visible; horizontal position encodes probability. State and observation numbering begins at zero.](figures/posterior-agreement.png)

The factorized model contains two state factors and two observation modalities and was refused at admission. Its receipt contains a reason and input digests. No posterior was generated for that input. This negative control helps distinguish an unsupported operation from invocation of a scientific runtime.
