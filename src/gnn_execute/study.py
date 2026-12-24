"""A strict study graph over four trusted local operators. No dynamic code in GNN."""

import argparse
import copy
import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
import re
import statistics
import sys
from fractions import Fraction
from pathlib import Path

from .jsonio import loads

PHASES = ("development", "mechanism", "stress")
_MAX_CONTRAST_DIGITS = 4300
_CONTRAST_BOUND = 10**_MAX_CONTRAST_DIGITS


def require(v, msg):
    if not v:
        raise ValueError(msg)


def check_keys(value):
    # JSON silently stringifies some keys, so distinct observations could collide.
    if isinstance(value, dict):
        for key, item in value.items():
            require(isinstance(key, str), "study objects require string keys")
            check_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            check_keys(item)


def encode(v):
    check_keys(v)
    return (
        json.dumps(
            v,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return sha(path.read_bytes())


def numeric(x):
    return type(x) is int or (type(x) is float and math.isfinite(x))


def load_operator(path, expected):
    """Run reviewed Python source only when execution was requested."""
    data = path.read_bytes()
    require(sha(data) == expected, "operator changed after planning")

    class ReviewedSource(importlib.machinery.SourceFileLoader):
        def get_code(self, fullname):
            # Always use the verified source, even if a bytecode cache exists.
            return self.source_to_code(data, str(path))

    loader = ReviewedSource("study_components", str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def read_graph(record):
    require(
        record["schema"] == "gnn-model-record/v1"
        and record["compliant"] is True
        and record["parse"]["success"] is True,
        "unqualified GNN record",
    )
    model = record["model"]
    names = [v["name"] for v in model["variables"]]
    roles = model["ontology"]
    require(
        len(set(names)) == len(names) == 4 and set(roles) == set(names),
        "four distinct variables required",
    )
    nodes = {v: k for k, v in roles.items()}
    require(
        set(nodes) == {"HiddenState", "Observation", "Action", "Outcome"},
        "unexpected variable roles",
    )
    hidden, obs, act, score = [
        nodes[n] for n in ("HiddenState", "Observation", "Action", "Outcome")
    ]
    edges = []
    for e in model["connections"]:
        require(
            e["type"] == "directed" and len(e["sources"]) == len(e["targets"]) == 1,
            "directed binary edges required",
        )
        edges.append((e["sources"][0], e["targets"][0]))
    require(
        sorted(edges)
        == sorted([(hidden, obs), (obs, act), (act, score), (hidden, score)]),
        "missing edge, cycle or information leak",
    )
    parameters = {p["name"]: p["value"] for p in model["parameters"]}
    require(
        len(parameters) == len(model["parameters"])
        and all(numeric(v) for v in parameters.values()),
        "invalid parameters",
    )
    return (hidden, obs, act, score), parameters


def _study_inputs(root, key):
    require(re.fullmatch("[a-z][a-z0-9_-]*", key), "invalid study key")
    folder = root / "studies" / key
    return {
        "model": folder / "model.gnn.md",
        "record": folder / "model.record.json",
        "operator": folder / "operators.py",
        "settings": root / "settings" / (key + ".json"),
        "binding": folder / "binding.json",
    }


def _require_receipt_destination(dest, admitted_inputs, *, dir_fd):
    collision = "choose a receipt path distinct from the bound study inputs"
    try:
        target = os.stat(dest, dir_fd=dir_fd)
    except FileNotFoundError:
        target = None
    else:
        # An admitted input may have moved to the destination as a backup.
        require(
            not any(os.path.samestat(target, stat) for stat in admitted_inputs.values()),
            collision,
        )

    parent = os.fstat(dir_fd) if target is None else None
    for path in admitted_inputs:
        # The pinned directory may now contain a vacant bound input pathname.
        if parent is not None and dest.name == path.name:
            require(not os.path.samestat(parent, path.parent.stat()), collision)
        current = path.stat()
        require(target is None or not os.path.samestat(target, current), collision)


def inspect_plan(root, key, *, admitted_inputs=None):
    """Inspect bound source and records without ever importing local operators."""
    files = _study_inputs(root.resolve(), key)
    for f in files.values():
        require(
            f.is_file() and f.resolve() == f,
            "unsafe input",
        )

    def read_input(path):
        with path.open("rb") as stream:
            if admitted_inputs is not None:
                admitted_inputs[path] = os.fstat(stream.fileno())
            return stream.read()

    binding = loads(read_input(files.pop("binding")))
    require(
        binding["schema"] == "gnn-study/v1"
        and binding["key"] == key
        and re.fullmatch(r"[a-zA-Z0-9_.-]+", binding["id"])
        and isinstance(binding["files"], dict)
        and binding["files"].keys() == files.keys(),
        "stale study binding",
    )

    def read_bound(name):
        data = read_input(files[name])
        require(sha(data) == binding["files"][name], "stale study binding")
        return data

    read_bound("model")
    record_data = read_bound("record")
    read_bound("operator")
    settings_data = read_bound("settings")
    record = loads(record_data)
    require(
        record["source"]["sha256"] == "sha256:" + binding["files"]["model"]
        and record["gnn"] == binding["reader"]
        and isinstance(record["gnn"]["version"], str)
        and record["gnn"]["version"]
        and re.fullmatch("[0-9a-f]{40}", record["gnn"]["commit"] or ""),
        "source or reader mismatch",
    )
    nodes, base = read_graph(record)
    design = loads(settings_data)
    require(isinstance(design, dict) and set(design) == set(PHASES), "unknown scenario")
    for patch in design.values():
        require(
            isinstance(patch, dict)
            and patch.keys() <= base.keys()
            and all(numeric(v) for v in patch.values()),
            "invalid setting",
        )
    require(
        len({encode(base | patch) for patch in design.values()}) == len(PHASES),
        "duplicate scenario",
    )
    allocation = binding.get(
        "allocation",
        {
            "development": [10000, 64],
            "mechanism": [60000, 128],
            "stress": [60000, 128],
        },
    )
    require(
        isinstance(allocation, dict) and set(allocation) == set(PHASES), "bad phases"
    )
    for pair in allocation.values():
        require(
            isinstance(pair, list)
            and len(pair) == 2
            and all(type(x) is int for x in pair)
            and pair[0] >= 0
            and pair[1] >= 2,
            "expected a nonnegative first seed and at least two worlds",
        )
    first, size = allocation["development"]
    test, count = allocation["mechanism"]
    require(first + size <= test or test + count <= first, "development overlap")
    require(allocation["mechanism"] == allocation["stress"], "unmatched splits")
    return dict(
        binding=binding,
        nodes=nodes,
        parameters=base,
        settings=design,
        allocation=allocation,
        engine=digest(Path(__file__)),
    )


def admit(root, key):
    plan = inspect_plan(root, key)
    return plan, _admit_operator(root, key, plan)


def _admit_operator(root, key, plan):
    module = load_operator(
        root / "studies" / key / "operators.py", plan["binding"]["files"]["operator"]
    )
    s = module.SPEC
    require(
        plan["nodes"]
        == (s["latent"], s["observation"], s["action"], s.get("outcome", "outcome"))
        and encode(plan["parameters"]) == encode(s["parameters"])
        and encode(plan["settings"]) == encode(s["settings"]),
        "operator/graph disagreement",
    )
    require(
        all(isinstance(s[k], str) and s[k] for k in ("baseline", "proposal"))
        and s["baseline"] != s["proposal"]
        and s["direction"] in ("min", "max"),
        "ambiguous arms",
    )
    require(
        all(
            callable(getattr(module, k, None))
            for k in ("generate", "observe", "decide", "score")
        ),
        "missing operator",
    )
    return module


def world(plan, module, phase, seed, override=None):
    hidden, obs, action, outcome = plan["nodes"]
    p = plan["parameters"] | plan["settings"][phase]
    if override:
        require(
            override.keys() <= p.keys() and all(numeric(v) for v in override.values()),
            "unbound intervention",
        )
        p.update(override)
    values = {hidden: module.generate(seed, p.copy())}
    values[obs] = module.observe(copy.deepcopy(values[hidden]), p.copy())
    row = {"seed": seed, "inputs": sha(encode(values[obs])), "arms": {}}
    for arm in (module.SPEC["baseline"], module.SPEC["proposal"]):
        # Decisions receive only the observation branch, never the world's latent state.
        values[action] = module.decide(copy.deepcopy(values[obs]), p.copy(), arm)
        values[outcome] = module.score(
            copy.deepcopy(values[hidden]), copy.deepcopy(values[action]), p.copy()
        )
        result = values[outcome]
        require(
            set(result) == {"score", "recovery"}
            and all(numeric(v) for v in result.values()),
            "invalid endpoint",
        )
        row["arms"][arm] = dict(result, action=sha(encode(values[action])))
    return row


def _sqrt_binary64(value: Fraction) -> float:
    if not value:
        return 0.0
    numerator, denominator = value.numerator, value.denominator
    exponent = numerator.bit_length() - denominator.bit_length()
    # Correct the bit-length estimate to floor(log2(value)).
    if exponent >= 0:
        if numerator < denominator << exponent:
            exponent -= 1
    elif numerator << -exponent < denominator:
        exponent -= 1

    precision = sys.float_info.mant_dig
    # Use the root's float spacing, with fixed spacing for subnormals.
    step = max(exponent // 2 + 1, sys.float_info.min_exp) - precision
    max_step = sys.float_info.max_exp - precision
    overflow = "paired standard error exceeds finite float range"
    require(step <= max_step, overflow)
    if step >= 0:
        denominator <<= 2 * step
    else:
        numerator <<= -2 * step

    significand = math.isqrt(numerator // denominator)
    # Compare the exact scaled ratio to (significand + 1/2)**2.
    scaled = numerator << 2
    midpoint = denominator * (2 * significand + 1) ** 2
    if scaled > midpoint or (scaled == midpoint and significand % 2):
        significand += 1
    # A carry out of the largest binade would round to infinity.
    require(step < max_step or significand < 1 << precision, overflow)
    return math.ldexp(significand, step)


def _receipt_contrast(value: Fraction) -> int | float:
    if value.denominator != 1:
        return float(value)
    integer = value.numerator
    digits = min(
        _MAX_CONTRAST_DIGITS, sys.get_int_max_str_digits() or _MAX_CONTRAST_DIGITS
    )
    bound = _CONTRAST_BOUND if digits == _MAX_CONTRAST_DIGITS else 10**digits
    if abs(integer) >= bound:
        raise ValueError(f"paired contrast exceeds the {digits}-digit JSON integer limit")
    return integer


def summary(rows, s):
    a, b = s["baseline"], s["proposal"]
    # Mixed int/float subtraction can erase a real gap above 2**53.
    x = [
        Fraction(r["arms"][b]["score"]) - Fraction(r["arms"][a]["score"])
        for r in rows
    ]
    n = len(x)
    delta = statistics.mean(x)
    se = _sqrt_binary64(statistics.variance(x, delta) / n)
    sign = 1 if s["direction"] == "max" else -1
    return dict(
        n=n,
        delta=_receipt_contrast(delta),
        se=se,
        favorable=sum(v * sign > 0 for v in x),
        adverse=sum(v * sign < 0 for v in x),
        ties=x.count(0),
        means={
            k: {
                m: statistics.mean(r["arms"][k][m] for r in rows)
                for m in ("score", "recovery")
            }
            for k in (a, b)
        },
    )


def execute(plan, module, previous=None):
    phases = {}
    for phase in PHASES:
        first, count = plan["allocation"][phase]
        seeds = list(range(first, first + count))
        if previous is None:
            rows = [world(plan, module, phase, i) for i in seeds]
        else:
            rows = previous["phases"][phase]["rows"]
            require(
                [r["seed"] for r in rows] == seeds
                and all(type(r["seed"]) is int for r in rows),
                "wrong roster",
            )
            for row in rows:
                require(
                    set(row) == {"seed", "inputs", "arms"}
                    and re.fullmatch("[0-9a-f]{64}", row["inputs"])
                    and set(row["arms"])
                    == {module.SPEC["baseline"], module.SPEC["proposal"]},
                    "invalid row",
                )
                for arm in row["arms"].values():
                    require(
                        set(arm) == {"score", "recovery", "action"}
                        and numeric(arm["score"])
                        and numeric(arm["recovery"])
                        and re.fullmatch("[0-9a-f]{64}", arm["action"]),
                        "invalid arm",
                    )
            for i in [0, -1]:
                require(
                    encode(rows[i]) == encode(world(plan, module, phase, seeds[i])),
                    "sample replay drift",
                )
        phases[phase] = dict(
            rows=rows, summary=summary(rows, module.SPEC), sha256=sha(encode(rows))
        )
    return dict(
        schema="gnn-study-result/v1",
        plan_sha256=sha(encode(plan)),
        study=plan["binding"]["id"],
        phases=phases,
    )


def main(argv):
    p = argparse.ArgumentParser(
        prog="gnn-execute study",
        description="Only use trusted local study applications.",
    )
    p.add_argument("command", choices=["plan", "run", "verify", "quick"])
    p.add_argument("key")
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--receipt", type=Path)
    args = p.parse_args(argv)
    try:
        if args.command == "plan":
            print(encode(inspect_plan(args.root, args.key)).decode().strip())
            return 0
        root = args.root.resolve()
        dest = args.receipt or args.root / "evidence" / (args.key + ".json")
        if args.command == "run":
            from .cli import write_receipt

            admitted_inputs = {}
            plan = inspect_plan(root, args.key, admitted_inputs=admitted_inputs)
            if args.receipt is None:
                dest.parent.mkdir(exist_ok=True)
            # Pin the directory without requiring read permission where supported.
            access = getattr(os, "O_SEARCH", getattr(os, "O_PATH", os.O_RDONLY))
            dir_fd = os.open(dest.parent, access | os.O_DIRECTORY)
            try:
                name = Path(dest.name)

                def check_destination():
                    _require_receipt_destination(name, admitted_inputs, dir_fd=dir_fd)

                check_destination()
                module = _admit_operator(root, args.key, plan)
                data = encode(execute(plan, module))
                write_receipt(
                    name, data, dir_fd=dir_fd, before_replace=check_destination
                )
            finally:
                os.close(dir_fd)
        else:
            plan, module = admit(root, args.key)
            data = dest.read_bytes()
            expected = execute(
                plan, module, loads(data) if args.command == "quick" else None
            )
            require(encode(expected) == data, "receipt differs from replay")
        print(
            encode(
                dict(
                    study=plan["binding"]["id"],
                    command=args.command,
                    sha256=sha(data),
                )
            )
            .decode()
            .strip()
        )
    except (
        AttributeError,
        OSError,
        KeyError,
        TypeError,
        ValueError,
        ArithmeticError,
        IndexError,
    ) as exc:
        print("study refused:", exc, file=sys.stderr)
        return 2
    return 0
