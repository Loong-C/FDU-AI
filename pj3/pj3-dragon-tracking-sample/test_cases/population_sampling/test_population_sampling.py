"""Run with python -m unittest discover -s test_cases/population_sampling."""

import unittest

from bayesNet import Factor, constructEmptyBayesNet
from populationSampling import build_demo_network, sample_population


class PopulationSamplingTest(unittest.TestCase):
    def test_seed_and_complete_records(self):
        net = build_demo_network()
        rows = sample_population(net, 100, 17)
        self.assertEqual(rows, sample_population(net, 100, 17))
        self.assertEqual(len(rows), 100)
        self.assertTrue(all(set(row) == set(net.variablesSet()) for row in rows))
        self.assertTrue(all(value in (0, 1) for row in rows for value in row.values()))

    def test_joint_and_posterior(self):
        rows = sample_population(build_demo_network(), 8000, 23)
        self.assertFalse(any(not row['Adult'] and row['FullTime'] for row in rows))
        online = [row for row in rows if row['Online']]
        self.assertAlmostEqual(len(online) / len(rows), 0.47, delta=0.025)
        self.assertAlmostEqual(sum(row['FullTime'] for row in online) / len(online),
                               36 / 47, delta=0.035)

    def test_two_parents(self):
        domains = dict.fromkeys(('L', 'R', 'Z'), [0, 1])
        net = constructEmptyBayesNet(['Z', 'L', 'R'], [('L', 'Z'), ('R', 'Z')], domains)
        for root in ('L', 'R'):
            cpt = Factor([root], [], domains)
            for row in cpt.getAllPossibleAssignmentDicts():
                cpt.setProbability(row, 0.5)
            net.setCPT(root, cpt)
        cpt = Factor(['Z'], ['L', 'R'], domains)
        for row in cpt.getAllPossibleAssignmentDicts():
            cpt.setProbability(row, int(row['Z'] == (row['L'] ^ row['R'])))
        net.setCPT('Z', cpt)
        rows = sample_population(net, 100, 17)
        self.assertEqual(len({(row['L'], row['R']) for row in rows}), 4)
        self.assertTrue(all(row['Z'] == (row['L'] ^ row['R']) for row in rows))
