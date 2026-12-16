"""Compare a constant prediction with using a sensor readout directly."""

SPEC = {
    "latent": "bit",
    "observation": "reading",
    "action": "prediction",
    "outcome": "error",
    "parameters": {"offset": 0},
    "settings": {
        "development": {},
        "mechanism": {"offset": 1},
        "stress": {"offset": 2},
    },
    "baseline": "constant",
    "proposal": "use_reading",
    "direction": "min",
}


def generate(seed, parameters):
    return seed % 2


def observe(bit, parameters):
    return bit + parameters["offset"]


def decide(reading, parameters, arm):
    return 0 if arm == "constant" else reading


def score(bit, prediction, parameters):
    distance = abs(bit - prediction)
    return {"score": distance, "recovery": int(distance == 0)}
