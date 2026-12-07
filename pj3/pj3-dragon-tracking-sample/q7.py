"""Root-directory-safe entry point for Q7 grading and game demonstrations."""
import argparse
import os
from pathlib import Path
import random
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grade', action='store_true', help='run Q7 autograder without graphics')
    parser.add_argument('--inference', choices=['ParticleFilter', 'ExactInference'],
                        default='ParticleFilter')
    parser.add_argument('--particles', type=int, default=300)
    parser.add_argument('--seed', type=int, default=188)
    parser.add_argument('--layout', default='smallHunt')
    parser.add_argument('--no-graphics', action='store_true')
    parser.add_argument('--keyboard', action='store_true', help='control the hero manually')
    parser.add_argument('--max-moves', type=int, default=200)
    args = parser.parse_args()
    if args.particles < 1 or args.max_moves < 1:
        parser.error('--particles and --max-moves must be positive')
    if args.keyboard and args.no_graphics:
        parser.error('--keyboard requires graphics')
    root = Path(__file__).resolve().parent
    if args.grade:
        return subprocess.call([sys.executable, str(root / 'autograder.py'),
                                '-q', 'q7', '--no-graphics'], cwd=root)
    # Existing game code resolves maps, images and agent modules relative to cwd.
    # Only this child Python process changes cwd; the terminal stays at its root.
    os.chdir(root)
    from busters import readCommand, runGames
    hero = 'BustersKeyboardAgent' if args.keyboard else 'GreedyBustersAgent'
    command = ['--layout', args.layout, '--hero', hero, '-k', '1',
               '--agentArgs', 'inference=' + args.inference]
    if args.no_graphics:
        command.append('--quietTextGraphics')
    options = readCommand(command, program='q7.py')
    for module in options['pacman'].inferenceModules:
        if args.inference == 'ParticleFilter':
            module.setNumParticles(args.particles)
    random.seed(args.seed)
    options['maxMoves'] = args.max_moves
    print(f'Q7: {args.inference}, particles={args.particles}, seed={args.seed}, '
          f'layout={args.layout}, dragons=1')
    games = runGames(**options)
    for game in games:
        print(f'Score={game.state.getScore()}, captured={game.state.isWin()}, '
              f'actions={len(game.moveHistory)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
