"""Compute exact Bayesian trajectories and compare both engines' retained receipts."""

import argparse
import json
import re
from fractions import Fraction as F
from math import isclose
from pathlib import Path

from research_graphics import (
    BLUE,
    GOLD,
    INK,
    MINT,
    MUTED,
    RUST,
    WHITE,
    publish,
)
from research_graphics import (
    Plate as SourcePlate,
)

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    "two-state-bistable",
    "simple-mdp",
    "asymmetric-observation",
    "controlled-action-0",
    "controlled-action-1",
    "factorized-posterior",
)
ENGINES = ("pymdp", "rxinfer")


# Match the publisher's named inks without changing the shared graphics module.
# Keep enough contrast for both white bar labels and dark cover backgrounds.
_PRINT = {
    "#294358": "#383838",
    "#10283D": "#141414",
    "#41576B": "#505050",
    "#F1F5F5": "#f8f8f8",
    "#FFFFFF": "#ffffff",
    "#BACCD3": "#bcbcbc",
    "#087564": "#292929",
    "#FFBC62": "#a8a8a8",
    "#61E1CA": "#f3f3f3",
    "#3962BA": "#333333",
    "#A3411D": "#676767",
}


class Plate(SourcePlate):
    """Use neutral inks and fail on an unreviewed publisher palette."""

    def svg(self):
        return re.sub(
            r"#[a-fA-F0-9]{6}\b",
            lambda mark: _PRINT[mark[0].upper()],
            super().svg(),
        )


def plate(title, n):
    return Plate(
        "GNN Execute    /    Native inference", title, n, accent=BLUE, light=MINT
    )


def update(belief, row):
    joint = [a * b for a, b in zip(belief, row, strict=True)]
    return [v / sum(joint) for v in joint]


def compute(ref):
    if ref["transition_axes"] != ["next_state", "previous_state", "action"]:
        raise ValueError("Unexpected transition convention")
    prior = list(map(F, ref["D"]))
    A = [list(map(F, row)) for row in ref["A"]]
    first = update(prior, A[0])
    predictions, results = [], []
    for action, case in enumerate(ref["cases"]):
        if case["actions"] != [action] or case["observations"] != [0, 2]:
            raise ValueError("Control or observation changed")
        pred = [
            sum(F(row[i][action]) * v for i, v in enumerate(first)) for row in ref["B"]
        ]
        post = update(pred, A[2])
        if sum(pred) != 1 or [first, post] != [
            list(map(F, q)) for q in case["posteriors"]
        ]:
            raise ValueError("Exact controlled calculation disagrees with reference")
        predictions.append(pred)
        results.append(post)
    return prior, A, first, predictions, results


def inspect(records, first, results):
    errors = {}
    for name in CASES:
        for engine in ENGINES:
            row = records[name, engine]
            if row["backend"] != engine:
                raise ValueError("Unexpected engine")
            if name == "factorized-posterior":
                if row["status"] != "refused" or "posterior" in row:
                    raise ValueError("A multi-factor record was evaluated")
                continue
            if name.startswith("controlled"):
                expected = [first, results[int(name[-1])]]
                actual = row["posteriors"]
            else:
                expected, actual = [row["expected_posterior"]], [row["posterior"]]
            err = max(
                abs(float(q) - p)
                for obs, ref in zip(actual, expected, strict=True)
                for p, q in zip(obs, ref, strict=True)
            )
            if (
                row["status"] != "passed"
                or not isclose(err, row["max_abs_error"])
                or err > row["tolerance"]
            ):
                raise ValueError(f"Invalid numerical receipt for {name} / {engine}")
            errors[name, engine] = err
    return errors


def draw(ref, records):
    prior, A, first, preds, posts = compute(ref)
    errors = inspect(records, first, posts)
    pages = {}
    p = pages["cover"] = plate("Two readings, two controls", 0)
    xs = [70, 330, 594, 917]
    for y in range(270, 831, 56):
        p.line(70, y, 920, y, "#294358", 1.5)
    for x, label in zip(xs, ["Prior", "Read 0", "Predict", "Read 2"], strict=True):
        p.text(x, 950, label, 29, WHITE, center=True)
    for a, color in enumerate((MINT, GOLD)):
        path = [prior[0], first[0], preds[a][0], posts[a][0]]
        ys = [830 - 560 * float(x) for x in path]
        for j in range(3):
            if j == 0 and a == 1:
                continue
            p.line(xs[j], ys[j], xs[j + 1], ys[j + 1], WHITE if j == 0 else color, 9)
        for j, (x, y) in enumerate(zip(xs, ys, strict=True)):
            if a and j < 2:
                continue
            c = WHITE if j < 2 else color
            p.dot(x, y, 17, c)
            p.text(
                x + (24 if j == 0 else -18 if j == 3 else 0),
                y + 54 if j in (0, 3) else y - 40,
                str(path[j]),
                32,
                c,
                bold=True,
                center=True,
            )
        p.text(70 + 340 * a, 220, f"CONTROL {a}", 25, color, bold=True)
    p.text(70, 1016, "Probability of state zero at each filtering step", 27, MINT)

    p = pages["likelihood"] = plate("Read down a state column", 1)
    for j in range(2):
        p.text(450 + 330 * j, 251, f"STATE {j}", 26, BLUE, bold=True, center=True)
    for i, row in enumerate(A):
        p.text(50, 381 + 181 * i, f"Read {i}", 32, INK, bold=i == 0)
        for j, v in enumerate(row):
            x, y = 291 + 330 * j, 291 + i * 181
            p.rect(x, y, 318, 163, WHITE, 10)
            p.rect(x, y + 148, 318 * float(v), 15, BLUE)
            p.text(x + 159, y + 95, f"{float(v):.1f}", 50, BLUE, bold=True, center=True)
    p.note(
        "Columns sum to one. Row zero supplies the likelihood.",
        f"With prior ({prior[0]}, {prior[1]}), the two joint masses are {A[0][0] * prior[0]} and {A[0][1] * prior[1]}.",
    )

    p = pages["filter"] = plate("Condition, then predict", 2)
    p.text(50, 226, "STATE 0    /    LEFT", 24, BLUE, bold=True)
    p.text(950, 226, "STATE 1    /    RIGHT", 24, RUST, bold=True, end=True)
    for i, (label, q) in enumerate(
        zip(
            (
                "Prior",
                "After reading 0",
                "Predict with control 0",
                "Predict with control 1",
            ),
            (prior, first, *preds),
            strict=True,
        )
    ):
        p.pair(313 + 155 * i, label, q[0], left=str(q[0]), right=str(q[1]))
    p.note(
        "Both predictions start from the same posterior.",
        "The action selects a slice of the transition tensor.",
    )

    p = pages["contrast"] = plate("How far apart are the posteriors?", 3)
    for a in range(2):
        p.pair(
            274 + 164 * a,
            f"Reading 2 after control {a}",
            posts[a][0],
            left=str(posts[a][0]),
            right=str(posts[a][1]),
        )
    p.line(50, 562, 950, 562)
    p.text(50, 642, "DIFFERENCE IN STATE 0 PROBABILITY", 24, MUTED, bold=True)
    change = posts[0][0] - posts[1][0]
    p.text(50, 750, f"{float(change) * 100:.2f} percentage points", 52, BLUE, bold=True)
    p.text(50, 832, f"Control 0 minus control 1     =     {change}", 30)
    p.note(
        "Dark segments give state 0. Light segments give state 1.",
        "This is a filtering contrast under fixed observations.",
    )

    p = pages["receipts"] = plate("Where agreement stops", 4)
    p.text(50, 245, "MAXIMUM ABSOLUTE ERROR", 24, MUTED, bold=True)
    p.text(630, 245, "PyMDP", 26, BLUE, bold=True, end=True)
    p.text(950, 245, "RxInfer", 26, BLUE, bold=True, end=True)
    for i, (label, name) in enumerate(
        zip(
            (
                "Binary",
                "Observable",
                "Asymmetric",
                "Control 0",
                "Control 1",
                "Two factors",
            ),
            CASES,
            strict=True,
        )
    ):
        y = 331 + i * 100
        p.text(50, y, label, 30, bold=True)
        for j, engine in enumerate(ENGINES):
            error = errors.get((name, engine))
            p.text(
                630 + 320 * j,
                y,
                "Refused" if error is None else f"{error:.3g}",
                29,
                RUST if error is None else BLUE,
                end=True,
            )
        if i < 5:
            p.line(50, y + 35, 950, y + 35)
    p.note(
        f"All {len(errors)} admitted measurements pass at tolerance 1e-8.",
        "Two requests fail admission before either engine runs.",
    )
    return pages


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    ref = json.loads(
        (ROOT / "examples/controlled_observation.reference.json").read_text()
    )
    records = {
        (case, engine): json.loads(
            (ROOT / "evidence" / f"{engine}-{case}.json").read_text()
        )
        for case in CASES
        for engine in ENGINES
    }
    publish(ROOT / "docs/manuscript/figures", draw(ref, records), args.check)
