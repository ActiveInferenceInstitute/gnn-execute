"""Private worker. Read a numeric problem on stdin and emit one JSON result."""

import json
import sys
from importlib.metadata import version

try:
    import jax
    import jax.numpy as jnp
    from pymdp.inference import update_posterior_states
except ModuleNotFoundError as exc:
    print(f"Missing Python runtime dependency: {exc.name}", file=sys.stderr)
    sys.exit(69)

problem = json.load(sys.stdin)
posterior = update_posterior_states(
    [jnp.asarray(problem["A"], dtype=jnp.float64)],
    None,
    [jax.nn.one_hot(problem["observation"], len(problem["A"]), dtype=jnp.float64)],
    None,
    prior=[jnp.asarray(problem["D"], dtype=jnp.float64)],
    A_dependencies=[[0]],
    method="exact",
)
print(
    json.dumps(
        {
            "posterior": posterior[0][-1].tolist(),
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
