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

    def test_reject_non_string_keys_at_any_depth(self):
        self.ops.score = lambda s, d, p: dict(score=0, recovery=0)
        self.ops.observe = lambda s, p: {"cue": [{1: s["secret"], "1": "sensor"}]}
        with self.assertRaisesRegex(ValueError, "string keys"):
            world(self.plan, self.ops, "development", 0)
        self.ops.observe = lambda s, p: 1
        self.ops.decide = lambda y, p, a: ({"choice": {2: y}},)
        with self.assertRaisesRegex(ValueError, "string keys"):
            world(self.plan, self.ops, "development", 0)

    def test_full_precision_digests_and_scores(self):
        self.ops.observe = lambda s, p: [1e12 + s["secret"]]
        self.ops.decide = lambda y, p, a: 1e12 if a == "zero" else 1e12 + 1
        self.ops.score = lambda s, d, p: dict(score=d, recovery=0.123456789012345)
        receipt = execute(self.plan, self.ops)
        phase = receipt["phases"]["development"]
        first, second = phase["rows"]
        self.assertNotEqual(first["inputs"], second["inputs"])
        left, right = first["arms"]["zero"], first["arms"]["read"]
        self.assertNotEqual(left["action"], right["action"])
        self.assertEqual(right["score"], 1e12 + 1)
        self.assertEqual(right["recovery"], 0.123456789012345)
        self.assertEqual(phase["summary"]["delta"], 1)
        self.assertEqual(phase["summary"]["adverse"], 2)
        self.assertEqual(encode(receipt), encode(execute(self.plan, self.ops, receipt)))

    def test_mixed_scores_above_float_integer_precision(self):
        # Ordinary subtraction erases the unit difference in the first pair.
        self.ops.decide = lambda y, p, a: a
        self.ops.score = lambda s, a, p: dict(
            score=float(2**53) if a == "zero" else 2**53 + 1 - s["secret"],
            recovery=0,
        )
        for direction, counts in (("min", (0, 1, 1)), ("max", (1, 0, 1))):
            self.ops.SPEC["direction"] = direction
            result = execute(self.plan, self.ops)
            stats = result["phases"]["development"]["summary"]
            observed = (stats["favorable"], stats["adverse"], stats["ties"])
            self.assertEqual(observed, counts)
            self.assertEqual(stats["delta"], 0.5)
            self.assertAlmostEqual(stats["se"], 0.5)

    def test_sample_replay_checks_recorded_numeric_type(self):
        receipt = execute(self.plan, self.ops)
        row = receipt["phases"]["development"]["rows"][0]
        self.assertIs(type(row["arms"]["zero"]["score"]), int)
        row["arms"]["zero"]["score"] = 0.0
        with self.assertRaisesRegex(ValueError, "sample replay drift"):
            execute(self.plan, self.ops, receipt)
