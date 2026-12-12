"""Native PyMDP prediction and exact filtering for one controlled transition."""

import json
import sys
from importlib.metadata import version

try:
    import jax
    import jax.numpy as jnp
    from pymdp.control import compute_expected_state
    from pymdp.inference import update_posterior_states
except ModuleNotFoundError as exc:
    print(f"Missing Python runtime dependency: {exc.name}", file=sys.stderr)
    sys.exit(69)

problem = json.load(sys.stdin)
likelihood = jnp.asarray(problem["A"], dtype=jnp.float64)
transition = jnp.asarray(problem["B"], dtype=jnp.float64)
prior = [jnp.asarray(problem["D"], dtype=jnp.float64)]
observed_now, observed_next = problem["observations"]


def filter_observation(prior, observation):
    result = update_posterior_states(
        [likelihood],
        None,
        [jax.nn.one_hot(observation, likelihood.shape[0], dtype=jnp.float64)],
        None,
        prior=prior,
        A_dependencies=[[0]],
        method="exact",
    )
    return [result[0][-1]]


initial = filter_observation(prior, observed_now)
predicted = compute_expected_state(initial, [transition], problem["actions"])
final = filter_observation(predicted, observed_next)
print(
    json.dumps(
        {
            "posteriors": [initial[0].tolist(), final[0].tolist()],
            "runtime": {
                "python": sys.version.split()[0],
                "inferactively-pymdp": version("inferactively-pymdp"),
                "jax": jax.__version__,
                "platform": jax.default_backend(),
            },
        },
        allow_nan=False,
    )
)
