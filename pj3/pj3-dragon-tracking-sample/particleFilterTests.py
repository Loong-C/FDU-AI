"""Public Q7 grading cases: invariants, statistical checks and real-model tracking.

No particle-filter implementation is supplied in this test module.
"""
from collections import Counter
import math
import random
from types import SimpleNamespace

import testClasses


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def make_filter(module, count=12):
    pf = module.ParticleFilter(SimpleNamespace(index=1), numParticles=count)
    pf.legalPositions = [(2, 3), (3, 3), (4, 3)]
    pf.allPositions = pf.legalPositions + [pf.getJailPosition()]
    return pf


def check_particles(pf):
    require(isinstance(pf.particles, list), 'self.particles must be a list')
    require(len(pf.particles) == pf.numParticles, 'Incorrect particle count')
    require(all(p in pf.allPositions for p in pf.particles), 'Illegal particle position')


def tv(actual, expected):
    require(all(math.isfinite(v) and v >= 0 for v in actual.values()),
            'Beliefs must be finite and nonnegative')
    require(abs(sum(actual.values()) - 1) < 1e-9, 'Beliefs must sum to one')
    return 0.5 * sum(abs(actual.get(p, 0) - expected.get(p, 0))
                     for p in set(actual) | set(expected))


def initialization(module):
    for count in (2, 7, 12):
        pf = make_filter(module, count)
        pf.initializeUniformly(None)
        check_particles(pf)
        expected = [pf.legalPositions[i % 3] for i in range(count)]
        require(pf.particles == expected, 'Initialize by cycling through legalPositions in order')
        # Calling again must replace, not append to, the old particles.
        pf.initializeUniformly(None)
        require(pf.particles == expected, 'Initialization must reset the particle list')


def beliefs(module):
    pf = make_filter(module, 4)
    a, b, c = pf.legalPositions
    pf.particles = [a, a, b, c]
    before = list(pf.particles)
    result = pf.getBeliefDistribution()
    require(isinstance(result, module.DiscreteDistribution), 'Return a DiscreteDistribution')
    require(tv(result, {a: 0.5, b: 0.25, c: 0.25}) < 1e-12, 'Incorrect normalized counts')
    require(pf.particles == before, 'Reading beliefs must not change particles')
    result[a] = 0
    require(pf.getBeliefDistribution()[a] == 0.5, 'Return a fresh distribution')


def observation(module):
    for seed in (17, 42, 188):
        random.seed(seed)
        pf = make_filter(module, 6000)
        a, b, c = pf.legalPositions
        pf.particles = [a] * 4800 + [b] * 1200
        calls = []
        def likelihood(obs, hero, position, jail):
            calls.append((obs, hero, jail))
            return {a: 0.1, b: 0.6, c: 0}[position]
        pf.getObservationProb = likelihood
        pf.observeUpdate(3, SimpleNamespace(getPacmanPosition=lambda: (5, 5)))
        check_particles(pf)
        require(calls and all(call == (3, (5, 5), pf.getJailPosition()) for call in calls),
                'Use the current observation, hero position and jail position')
        # Prior A:B = 4:1, likelihood A:B = 1:6, posterior A:B = 2:3.
        require(tv(pf.getBeliefDistribution(), {a: 0.4, b: 0.6}) < 0.035,
                f'Weighted resampling incorrect (seed={seed}); accumulate duplicate weights')


def capture(module):
    pf = make_filter(module, 17)
    pf.initializeUniformly(None)
    pf.observeUpdate(None, SimpleNamespace(getPacmanPosition=lambda: (5, 5)))
    require(pf.particles == [pf.getJailPosition()] * 17,
            'None observation must put every particle in jail')
    def forbidden(*args):
        raise AssertionError('Do not request a transition from jail')
    pf.getPositionDistribution = forbidden
    pf.elapseTime(None)
    require(pf.particles == [pf.getJailPosition()] * 17, 'Jail must be absorbing')


def zero_weights(module):
    pf = make_filter(module, 7)
    pf.particles = [pf.legalPositions[0]] * 7
    pf.getObservationProb = lambda *args: 0
    pf.observeUpdate(999, SimpleNamespace(getPacmanPosition=lambda: (5, 5)))
    expected = [pf.legalPositions[i % 3] for i in range(7)]
    require(pf.particles == expected, 'All-zero weights must reset to uniform initialization')


def prediction(module):
    for seed in (17, 42, 188):
        random.seed(seed)
        pf = make_filter(module, 6000)
        a, b, c = pf.legalPositions
        pf.particles = [a] * 4500 + [b] * 1500
        def transition(state, position):
            require(state == 'state', 'Pass gameState to the transition helper')
            require(position in (a, b), 'Predict from the OLD particles')
            return module.DiscreteDistribution(
                {a: 0.25, b: 0.75} if position == a else {a: 0.6, b: 0.4})
        pf.getPositionDistribution = transition
        pf.elapseTime('state')
        check_particles(pf)
        require(tv(pf.getBeliefDistribution(), {a: 0.3375, b: 0.6625}) < 0.035,
                f'Incorrect transition sampling (seed={seed})')


def tracking(module):
    from busters import GameState
    from ghostAgents import RandomGhost
    from layout import Layout
    dungeon = Layout(['%%%%%%%%%', '% G     %', '%       %', '%%%%%%%%%',
                      '%P%%%%%%%', '%%%%%%%%%', '% %%%%%%%', '%%%%%%%%%'])
    state = GameState()
    state.initialize(dungeon, 1)
    # The reference is independent forward recursion using existing model helpers,
    # not the student's Q4/Q5 methods, so Q7 grading requires Q3 only.
    for seed in (17, 42, 188):
        random.seed(seed)
        pf = module.ParticleFilter(RandomGhost(1), numParticles=2000)
        pf.initialize(state.deepCopy())
        model = module.InferenceModule(RandomGhost(1))
        model.legalPositions = list(pf.legalPositions)
        model.allPositions = list(pf.allPositions)
        exact = module.DiscreteDistribution({p: 1 / len(pf.legalPositions)
                                             for p in pf.legalPositions})
        for step, reading in enumerate((3, 4, 2, 3, 4)):
            if step:
                predicted = module.DiscreteDistribution()
                for old, probability in exact.items():
                    if probability == 0:
                        continue
                    transition = ({old: 1.0} if old == pf.getJailPosition()
                                  else model.getPositionDistribution(state.deepCopy(), old))
                    for new, chance in transition.items():
                        predicted[new] += probability * chance
                exact = predicted
                pf.elapseTime(state.deepCopy())
            for position in list(exact):
                exact[position] *= model.getObservationProb(
                    reading, state.getPacmanPosition(), position, pf.getJailPosition())
            exact.normalize()
            pf.observeUpdate(reading, state.deepCopy())
            check_particles(pf)
            error = tv(pf.getBeliefDistribution(), exact)
            require(error < 0.10, f'Multi-step tracking error={error:.3f}, seed={seed}, step={step}')


CASES = {f.__name__: f for f in
         (initialization, beliefs, observation, capture, zero_weights, prediction, tracking)}


class ParticleFilterTest(testClasses.TestCase):
    def execute(self, grades, moduleDict, solutionDict):
        previous = random.getstate()
        try:
            CASES[self.testDict['case']](moduleDict['inference'])
        except AssertionError as error:
            self.addMessage(str(error))
            return self.testFail(grades)
        finally:
            random.setstate(previous)
        return self.testPass(grades)

    def writeSolution(self, moduleDict, filePath):
        with open(filePath, 'w', encoding='utf-8') as output:
            output.write('# Q7 checks invariants and statistical tolerances at runtime.\n')

    def createPublicVersion(self):
        pass
