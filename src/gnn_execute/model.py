"""Admit the one-step discrete observation model understood by both native workers."""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from math import isclose, isfinite
from typing import Any

NORMALIZATION_TOLERANCE = 1e-9
POSTERIOR_TOLERANCE = 1e-8


def digest(data: bytes) -> str:
    return "sha256:" + sha256(data).hexdigest()


class Refused(ValueError):
    """Input does not establish the declared execution contract."""


def probabilities(values: Any, size: int, name: str) -> list[float]:
    if not isinstance(values, list) or len(values) != size:
        raise Refused(f"{name} requires a vector of length {size}")
    for value in values:
        if (
            type(value) not in (float, int)
            or not (0 <= value <= 1)
            or not isfinite(value)
        ):
            raise Refused(f"{name} contains an invalid probability")
    return [float(value) for value in values]


def check_normalized(values: list[float], name: str) -> None:
    if not isclose(sum(values), 1.0, rel_tol=0, abs_tol=NORMALIZATION_TOLERANCE):
        raise Refused(f"{name} must sum to one")


@dataclass(frozen=True)
class Problem:
    likelihood: list[list[float]]
    prior: list[float]
    observation: int

    def expected(self) -> list[float]:
        row = self.likelihood[self.observation]
        mass = [
            Fraction(str(a)) * Fraction(str(d))
            for a, d in zip(row, self.prior, strict=True)
        ]
        total = sum(mass)
        if not total:
            raise Refused("the claimed observation has zero mass under the prior")
        return [float(value / total) for value in mass]


def admit(record: Any, source_digest: str, observation: int) -> Problem:
    if not isinstance(record, dict) or record.get("schema") != "gnn-model-record/v1":
        raise Refused("expected a gnn-model-record/v1 object")
    source = record.get("source")
    if not isinstance(source, dict) or source.get("sha256") != source_digest:
        raise Refused("source bytes differ from the model record digest")
    if record.get("compliant") is not True or record.get("extraction_errors") != []:
        raise Refused("model requires clean compliance and extraction")
    data = record.get("extraction")
    if not isinstance(data, dict) or data.get("model_kind") != "discrete":
        raise Refused("operation requires a discrete model extraction")
    for field in ("num_state_factors", "num_observation_modalities"):
        if type(data.get(field)) is not int or data[field] != 1:
            raise Refused(
                "operation requires one state factor and one observation modality"
            )
    m, n = data.get("num_observations"), data.get("num_states")
    if any(type(size) is not int or size < 1 for size in (m, n)):
        raise Refused("model dimensions must be positive integers")
    if type(observation) is not int or not 0 <= observation < m:
        raise Refused("observation index is outside the model")
    provenance = data.get("matrix_provenance")
    if not isinstance(provenance, dict) or any(
        not isinstance(provenance.get(key), dict)
        or provenance[key].get("derived") is not False
        for key in ("A", "D")
    ):
        raise Refused("A and D must be explicit model parameters")
    prior = probabilities(data.get("D_vector"), n, "D")
    check_normalized(prior, "D")
    matrix = data.get("A_matrix")
    if not isinstance(matrix, list) or len(matrix) != m:
        raise Refused("A requires one row per observation")
    likelihood = [probabilities(row, n, "A row") for row in matrix]
    for idx, column in enumerate(zip(*likelihood, strict=True)):
        check_normalized(list(column), f"A column {idx}")
    problem = Problem(likelihood, prior, observation)
    problem.expected()
    return problem
