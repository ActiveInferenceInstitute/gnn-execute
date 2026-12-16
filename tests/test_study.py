"""Small audited graph, independent of the numerical worker installations."""

import copy
import unittest
from types import SimpleNamespace

from gnn_execute.study import encode, execute, read_graph, world


def record():
    roles = dict(
        demand="HiddenState", cue="Observation", choice="Action", cost="Outcome"
    )
    edges = [
        ("demand", "cue"),
        ("cue", "choice"),
        ("choice", "cost"),
        ("demand", "cost"),
    ]
    return dict(
        schema="gnn-model-record/v1",
        compliant=True,
        parse=dict(success=True),
        model=dict(
            ontology=roles,
            variables=[dict(name=k) for k in roles],
            parameters=[dict(name="offset", value=0)],
            connections=[
                dict(type="directed", sources=[a], targets=[b]) for a, b in edges
            ],
        ),
    )


class StudyTests(unittest.TestCase):
    def setUp(self):
        nodes, parameters = read_graph(record())
        self.plan = dict(
            nodes=nodes,
            parameters=parameters,
            binding=dict(id="example.primary"),
            allocation={"development": [0, 2], "mechanism": [2, 4], "stress": [2, 4]},
            settings=dict(
                development={}, mechanism=dict(offset=1), stress=dict(offset=2)
            ),
        )
        self.ops = SimpleNamespace(
            SPEC=dict(baseline="zero", proposal="read", direction="min"),
            generate=lambda n, p: dict(secret=n % 2),
            observe=lambda s, p: dict(cue=s["secret"] + p["offset"]),
            decide=lambda y, p, a: dict(choice=0 if a == "zero" else y["cue"]),
            score=lambda s, d, p: dict(
                score=abs(s["secret"] - d["choice"]), recovery=0
            ),
        )

    def test_reject_graph_leak(self):
        r = record()
        r["model"]["connections"][1]["sources"] = ["demand"]
        with self.assertRaises(ValueError):
            read_graph(r)

    def test_nonfinite(self):
        r = record()
        r["model"]["parameters"][0]["value"] = float("nan")
        with self.assertRaises(ValueError):
            read_graph(r)

    def test_independent_contrasts(self):
        r = execute(self.plan, self.ops)
        self.assertEqual(
            [phase["summary"]["delta"] for phase in r["phases"].values()],
            [-0.5, 0.5, 1.5],
        )
        self.assertEqual(encode(r), encode(execute(self.plan, self.ops, r)))
        changed = copy.deepcopy(r)
        changed["phases"]["stress"]["rows"][0]["seed"] = 0
        with self.assertRaises(ValueError):
            execute(self.plan, self.ops, changed)

    def test_effect_of_intervention(self):
        self.assertEqual(
            world(self.plan, self.ops, "mechanism", 42, {"offset": 3})["arms"]["read"][
                "score"
            ],
            3,
        )
        with self.assertRaises(ValueError):
            world(self.plan, self.ops, "mechanism", 42, {"other": 1})
