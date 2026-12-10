"""Sample virtual service users with a discrete Bayesian network."""

import argparse
import random
from pathlib import Path
import csv

from bayesNet import Factor, constructEmptyBayesNet
from inference import inferenceByVariableElimination
from util import raiseNotDefined

FIELDS = ('Adult', 'FullTime', 'Online')


def build_demo_network():
    domains = {variable: [0, 1] for variable in FIELDS}
    net = constructEmptyBayesNet(FIELDS, [('Adult', 'FullTime'), ('FullTime', 'Online')], domains)
    tables = (
        ('Adult', None, {None: 0.75}),
        ('FullTime', 'Adult', {0: 0.0, 1: 0.60}),
        ('Online', 'FullTime', {0: 0.20, 1: 0.80}),
    )
    for child, parent, probabilities in tables:
        cpt = Factor([child], [parent] if parent else [], domains)
        for assignment in cpt.getAllPossibleAssignmentDicts():
            probability = probabilities[assignment.get(parent)]
            cpt.setProbability(assignment, probability if assignment[child] else 1 - probability)
        net.setCPT(child, cpt)
    return net


def sample_population(bayes_net, n, seed):
    """Return n complete assignments from a discrete Bayes net.

    Reuse linearizeVariables() for parent-first traversal. For each variable,
    read the CPT row matching its sampled parents, then draw one value.
    Use a local random.Random(seed). Values with zero weight cannot be drawn.
    """
    "*** YOUR CODE HERE ***"
    rng = random.Random(seed)
    variables = bayes_net.linearizeVariables()
    domains = bayes_net.variableDomainsDict()
    rows = []
    for _ in range(n):
        row = {}
        for variable in variables:
            cpt = bayes_net.getCPT(variable)
            values = domains[variable]
            for value in values:
                assignment = dict(row)
                assignment[variable] = values[0]
                p0 = cpt.getProbability(assignment)

                assignment = dict(row)
                assignment[variable] = values[1]
                p1 = cpt.getProbability(assignment)

                p0 = p0 / (p0 + p1)
                if rng.random() < p0:
                    row[variable] = values[0]
                else:
                    row[variable] = values[1]
            rows.append(row)
    return rows
    "*** END YOUR CODE HERE ***"


def sample_independently(n, seed):
    """Match the demo network's marginals but sample each attribute separately."""
    rng = random.Random(seed)
    probabilities = dict(zip(FIELDS, (0.75, 0.45, 0.47)))
    return [
        {field: int(rng.random() < probabilities[field]) for field in FIELDS}
        for _ in range(n)
    ]


def summarize(label, rows):
    invalid = sum(not row['Adult'] and row['FullTime'] for row in rows)
    online = sum(row['Online'] for row in rows)
    online_full_time = sum(row['Online'] and row['FullTime'] for row in rows)
    rate = f'{online_full_time / online:.2%}' if online else 'undefined (no online users)'
    print(f'{label}: N={len(rows)}, non-adult and full-time={invalid / len(rows):.2%}, '
          f'P(FullTime=1 | Online=1) estimate={rate}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, help='Optional CSV for the network samples')
    parser.add_argument('--exact', action='store_true', help='Compare with exact inference (requires Q2)')
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('--samples must be positive')
    net = build_demo_network()
    rows = sample_population(net, args.samples, args.seed)
    summarize('Bayesian network', rows)
    summarize('Independent marginals', sample_independently(args.samples, args.seed))
    if args.exact:
        posterior = inferenceByVariableElimination(net, ['FullTime'], {'Online': 1}, ['Adult'])
        print(f"Variable elimination: {posterior.getProbability({'FullTime': 1, 'Online': 1}):.2%}")
    if args.output:
        with args.output.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
