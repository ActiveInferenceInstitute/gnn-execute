"""Small audited graph, independent of the numerical worker installations."""

import copy
import math
import sys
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

    def test_paired_standard_error_at_extreme_scales(self):
        self.ops.decide = lambda y, p, a: a
        self.ops.score = lambda s, a, p: dict(
            score=(2 * s["secret"] - 1) * p["offset"] if a == "read" else 0.0,
            recovery=0,
        )
        for scale in (1.5, 1.5e308, 5e-324):
            with self.subTest(scale=scale):
                self.plan["parameters"]["offset"] = scale
                receipt = execute(self.plan, self.ops)
                stats = receipt["phases"]["development"]["summary"]
                self.assertEqual((stats["delta"], stats["se"]), (0, scale))
                self.assertEqual(
                    (stats["favorable"], stats["adverse"], stats["ties"]), (1, 1, 0)
                )

    def test_standard_error_rounds_at_normal_midpoints(self):
        self.ops.generate = lambda n, p: dict(secret=n % 4)
        self.ops.decide = lambda y, p, a: a
        tiny = math.ulp(0.0)
        # Three equal differences and one outlier give SE = their separation / 4.
        for common, adjustment, expected in (
            (tiny, 2**-51, 1.0),
            (0, 2**-51, 1.0),
            (-tiny, 2**-51, math.nextafter(1.0, math.inf)),
            (0, 3 * 2**-51, 1.0 + 2**-51),
        ):
            with self.subTest(common=common, adjustment=adjustment):
                pairs = ((0, common),) * 3 + ((-adjustment, 4),)
                self.ops.score = lambda s, a, p, _pairs=pairs: dict(
                    score=_pairs[s["secret"]][a == "read"], recovery=0
                )
                stats = execute(self.plan, self.ops)["phases"]["mechanism"]["summary"]
                self.assertEqual(stats["se"], expected)

    def test_standard_error_rounds_at_subnormal_midpoints(self):
        self.ops.decide = lambda y, p, a: a
        tiny = math.ulp(0.0)
        minimum = sys.float_info.min
        # One zero difference and one nonzero difference give SE = half its magnitude.
        for baseline, proposal, expected in (
            (0, -tiny, 0.0),
            (-tiny, 2 * tiny, 2 * tiny),
            (tiny - minimum, minimum, minimum),
        ):
            with self.subTest(baseline=baseline, proposal=proposal):
                self.ops.score = lambda s, a, p, _lo=baseline, _hi=proposal: dict(
                    score=(_hi if a == "read" else _lo) if s["secret"] else 0,
                    recovery=0,
                )
                stats = execute(self.plan, self.ops)["phases"]["development"]["summary"]
                self.assertEqual(stats["se"].hex(), expected.hex())
                delta = math.copysign(expected, proposal - baseline)
                self.assertEqual(stats["delta"].hex(), delta.hex())

    def test_standard_error_rounds_subnormal_quotient(self):
        self.plan["allocation"].update(
            development=[0, 3], mechanism=[3, 5], stress=[3, 5]
        )
        self.ops.generate = lambda n, p: dict(secret=n % 3)
        self.ops.decide = lambda y, p, a: a
        tiny = math.ldexp(1.0, -1071)
        pairs = ((0, 0), (0, 0), (0, tiny))
        self.ops.score = lambda s, a, p: dict(
            score=pairs[s["secret"]][a == "read"], recovery=0
        )
        stats = execute(self.plan, self.ops)["phases"]["development"]["summary"]
        # Exact SE is (8/3)*2**-1074; nearest binary64 is 3*2**-1074.
        self.assertEqual(stats["se"].hex(), math.ldexp(3.0, -1074).hex())

    def test_wide_integer_scores_keep_exact_arm_means_and_paired_gap(self):
        anchor = 10**309
        self.ops.decide = lambda y, p, a: a
        self.ops.score = lambda s, a, p: dict(
            score=anchor + 2 * s["secret"] + (a == "read"), recovery=0
        )
        for baseline, proposal, gap in (("zero", "read", 1), ("read", "zero", -1)):
            for direction in ("min", "max"):
                with self.subTest(baseline=baseline, direction=direction):
                    self.ops.SPEC.update(
                        baseline=baseline, proposal=proposal, direction=direction
                    )
                    receipt = execute(self.plan, self.ops)
                    stats = receipt["phases"]["development"]["summary"]
                    self.assertEqual((stats["delta"], stats["se"]), (gap, 0.0))
                    self.assertEqual(stats["means"]["zero"]["score"], anchor + 1)
                    self.assertEqual(stats["means"]["read"]["score"], anchor + 2)
                    favors_proposal = (gap > 0) == (direction == "max")
                    self.assertEqual(
                        (stats["favorable"], stats["adverse"], stats["ties"]),
                        (2, 0, 0) if favors_proposal else (0, 2, 0),
                    )
                    self.assertEqual(
                        encode(execute(self.plan, self.ops, receipt)), encode(receipt)
                    )

    def test_integral_contrast_digit_limit_on_run_and_replay(self):
        digits = min(4300, sys.get_int_max_str_digits() or 4300)
        half = 5 * 10 ** (digits - 1)
        proposal = half - 1
        self.ops.decide = lambda y, p, a: a
        self.ops.score = lambda s, a, p: dict(
            score=proposal if a == "read" else -half, recovery=0
        )
        receipt = execute(self.plan, self.ops)
        stats = receipt["phases"]["development"]["summary"]
        self.assertEqual((stats["delta"], stats["se"]), (2 * half - 1, 0.0))
        self.assertEqual(encode(execute(self.plan, self.ops, receipt)), encode(receipt))

        proposal += 1
        for phase in receipt["phases"].values():
            for row in phase["rows"]:
                row["arms"]["read"]["score"] = proposal
        for previous in (None, receipt):
            with self.subTest(replay=previous is not None), self.assertRaisesRegex(
                ValueError,
                f"paired contrast exceeds the {digits}-digit JSON integer limit",
            ):
                execute(self.plan, self.ops, previous)

    def test_refuses_nonintegral_means_outside_float_range(self):
        anchor = 10**309
        self.ops.decide = lambda y, p, a: a
        for case, score in (
            ("contrast", lambda s, a: -anchor if a == "zero" else 0.5),
            ("arm mean", lambda s, a: anchor + (s["secret"] if a == "read" else 0)),
        ):
            with self.subTest(case=case):
                self.ops.score = lambda s, a, p, _score=score: dict(score=_score(s, a), recovery=0)
                with self.assertRaises(OverflowError):
                    execute(self.plan, self.ops)

    def test_sample_replay_checks_recorded_numeric_type(self):
        receipt = execute(self.plan, self.ops)
        row = receipt["phases"]["development"]["rows"][0]
        self.assertIs(type(row["arms"]["zero"]["score"]), int)
        row["arms"]["zero"]["score"] = 0.0
        with self.assertRaisesRegex(ValueError, "sample replay drift"):
            execute(self.plan, self.ops, receipt)
