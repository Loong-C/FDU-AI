"""Compare Q1 and Q2 on a fixed dungeon; run --help for options.

Uses the existing BayesNet/Factor, layout parser, sonar noise and Q1/Q2.
No inference answers are implemented here. Based on the UC Berkeley CS188
project; retain the original project licensing notices in the reused files.
"""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

MAP = ["%%%%%", "%   %", "%   %", "%P  %", "%%%%%", "%%%%%"]
POSITION_COUNT = 8


def build_problem(n):
    import bayesNet as bn
    import busters
    from layout import Layout
    from util import manhattanDistance

    dungeon = Layout(MAP)
    hero = next(pos for is_hero, pos in dungeon.agentPositions if is_hero)
    positions = sorted(p for p in dungeon.walls.asList(False) if p != hero)
    assert len(positions) == POSITION_COUNT
    dragons = [f"Dragon {i}" for i in range(n)]
    observations = [f"Observation{i}" for i in range(n)]
    # Use the actual getNoisyDistance generative rule, including clipping at 0.
    max_distance = max(manhattanDistance(hero, p) for p in positions)
    readings = list(range(max_distance + int(busters.SONAR_MAX) + 1))
    domains = {"Hero": [hero]}
    domains.update({d: positions for d in dragons})
    domains.update({o: readings for o in observations})
    edges = [(parent, o) for d, o in zip(dragons, observations)
             for parent in ("Hero", d)]
    net = bn.constructEmptyBayesNet(["Hero"] + dragons + observations, edges, domains)
    prior = bn.Factor(["Hero"], [], domains)
    prior.setProbability({"Hero": hero}, 1.0)
    net.setCPT("Hero", prior)
    evidence = {"Hero": hero}
    likelihoods = None
    for d, o in zip(dragons, observations):
        prior = bn.Factor([d], [], domains)
        sensor = bn.Factor([o], ["Hero", d], domains)
        observed = 2  # Possible with positive probability at every candidate position.
        weights = []
        for position in positions:
            prior.setProbability({d: position}, 1.0 / len(positions))
            true_distance = manhattanDistance(hero, position)
            row = dict.fromkeys(readings, 0.0)
            for noise, probability in zip(busters.SONAR_NOISE_VALUES,
                                          busters.SONAR_NOISE_PROBS):
                row[max(0, int(true_distance + noise))] += probability
            assert math.isclose(sum(row.values()), 1.0, abs_tol=1e-12)
            assert row[observed] > 0
            weights.append(row[observed])
            for reading, probability in row.items():
                sensor.setProbability({"Hero": hero, d: position, o: reading}, probability)
        net.setCPT(d, prior)
        net.setCPT(o, sensor)
        evidence[o] = observed
        likelihoods = weights
    # Independent local oracle; also validates rows for n where Q1 is skipped.
    total = sum(likelihoods)
    expected = [w / total for w in likelihoods]
    return net, evidence, dragons[1:], positions, expected


def worker(n, algorithm, repeats, tolerance):
    import inference
    net, evidence, order, positions, expected = build_problem(n)
    samples = []
    vectors = []
    for _ in range(repeats):
        start = time.perf_counter()
        if algorithm == "enumeration":
            result = inference.inferenceByEnumeration(net, ["Dragon 0"], evidence)
        else:
            result = inference.inferenceByVariableElimination(
                net, ["Dragon 0"], evidence, order)
        samples.append(time.perf_counter() - start)
        if result is None:
            raise ValueError("Inference returned None for positive-probability evidence")
        if result.unconditionedVariables() != {"Dragon 0"}:
            raise ValueError("Unexpected query variables")
        vector = [result.getProbability(dict(evidence, **{"Dragon 0": p}))
                  for p in positions]
        if any(not math.isfinite(v) or v < 0 for v in vector):
            raise ValueError("Invalid posterior probabilities")
        error = max(abs(a - b) for a, b in zip(vector, expected))
        if not math.isclose(sum(vector), 1.0, abs_tol=tolerance) or error > tolerance:
            raise ValueError(f"Posterior differs from local oracle: {error}")
        vectors.append(vector)
    return {"status": "ok", "median_seconds": statistics.median(samples),
            "samples_seconds": samples, "posteriors": vectors}


def run_case(args, n, algorithm):
    if algorithm == "enumeration" and POSITION_COUNT ** n > args.max_joint_entries:
        return {"status": "skipped", "reason": "joint-entry limit"}
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", algorithm,
               "--ns", str(n), "--repeats", str(args.repeats),
               "--tolerance", str(args.tolerance)]
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=args.timeout,
                                env=dict(os.environ, PYTHONHASHSEED="0"))
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "reason": f"worker exceeded {args.timeout}s"}
    if result.returncode:
        return {"status": "error", "reason": (result.stderr or result.stdout)[-2500:]}
    try:
        return json.loads(result.stdout)
    except ValueError:
        return {"status": "error", "reason": result.stdout[-2500:]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ns", nargs="+", type=int, default=[1, 2, 3, 4, 5],
                        help="dragon counts, e.g. --ns 1 2 3 4 5")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=30,
                        help="wall timeout per algorithm/n worker, including all repeats")
    parser.add_argument("--max-joint-entries", type=int, default=100000,
                        help="skip Q1 before allocation if 8**n exceeds this limit")
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--json", type=Path, help="save raw timings and posteriors")
    parser.add_argument("--worker", choices=["enumeration", "elimination"],
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (any(n < 1 or n > 100 for n in args.ns) or args.repeats < 1
            or not math.isfinite(args.timeout) or args.timeout <= 0
            or args.max_joint_entries < 1 or not math.isfinite(args.tolerance)
            or args.tolerance <= 0):
        parser.error("Use n in 1..100 and positive finite limits/repeats/tolerance")
    if args.worker:
        print(json.dumps(worker(args.ns[0], args.worker, args.repeats, args.tolerance)))
        return 0
    print("Fixed dungeon: Hero=(1,2), M=8, each radar=2; query Dragon 0")
    print(f"Repeats={args.repeats}; timeout={args.timeout}s per worker; "
          f"Q1 entry cap={args.max_joint_entries}")
    print(" n    enumeration(ms)    elimination(ms)   check")
    rows = []
    failed = False
    for n in args.ns:
        row = {"n": n, "positions": POSITION_COUNT,
               "joint_entries": POSITION_COUNT ** n}
        for algorithm in ("enumeration", "elimination"):
            row[algorithm] = run_case(args, n, algorithm)
            failed |= row[algorithm]["status"] == "error"
        enum, elim = row["enumeration"], row["elimination"]
        check = "local oracle only" if elim["status"] == "ok" else "not checked"
        if enum["status"] == elim["status"] == "ok":
            difference = max(abs(a-b) for av, bv in zip(enum["posteriors"], elim["posteriors"])
                             for a, b in zip(av, bv))
            row["max_difference"] = difference
            check = "PASS" if difference <= args.tolerance else "FAIL"
            failed |= check == "FAIL"
        def cell(result):
            return (f'{result["median_seconds"] * 1000:.3f}'
                    if result["status"] == "ok" else result["status"])
        print(f'{n:2} {cell(enum):>18} '
              f'{cell(elim):>18}   {check}', flush=True)
        for algorithm in ("enumeration", "elimination"):
            if row[algorithm]["status"] == "error":
                print(row[algorithm]["reason"], file=sys.stderr)
        rows.append(row)
    report = {"python": sys.version, "platform": sys.platform,
              "map": MAP, "hero": [1, 2], "radar": 2,
              "repeats": args.repeats, "timeout": args.timeout,
              "max_joint_entries": args.max_joint_entries, "results": rows}
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if failed:
        print("Errors found. Complete Q1/Q2 in this directory before benchmarking.",
              file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
