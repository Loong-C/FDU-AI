"""Launch the PJ3 Dragon Hunt game."""

import sys

from busters import readCommand, runGames


if __name__ == '__main__':
    runGames(**readCommand(sys.argv[1:], program='hero.py'))
