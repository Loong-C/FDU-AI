"""PJ3 tracking display using the graphics supplied with the PJ1 course project."""

from pathlib import Path
from time import monotonic

from PIL import Image, ImageSequence, ImageTk

import graphicsUtils as gui
from graphicsDisplay import PacmanGraphics, PACMAN_COLOR

ASSETS = Path(__file__).with_name('images')
BLACK = '#000000'
DRAGON_COLORS = ('#ef5555', '#5ecb6e', '#58a5ed', '#f2b953')
DRAGON_DIRECTIONS = {'North': 'back', 'South': 'head', 'West': 'left'}


class DragonTrackingGraphics(PacmanGraphics):
    def __init__(self, zoom=1.0, showGhosts=False, frameTime=0.0, showBeliefs=True):
        super().__init__(zoom=zoom, frameTime=frameTime)
        self.showGhosts = showGhosts
        self.showBeliefs = showBeliefs

    def startGraphics(self, state):
        self.layout = state.layout
        self.width, self.height = self.layout.width, self.layout.height
        self.frames = {}
        self.decorations = []
        self.started_at = monotonic()

        # The two reserved tracking rows are outside the visible maze.
        self.board_bottom = (self.height - 1) * self.gridSize
        width = max(300, (self.width + 1) * self.gridSize)
        gui.begin_graphics(width, self.board_bottom + 42, BLACK, 'Hero vs Dragons')
        self.score = gui.text((self.gridSize, self.board_bottom + 6), PACMAN_COLOR,
                              '', 'Times', 24, 'bold')
        self.readings = []
        first_reading = min(max(178, width / 2), width - 108)
        spacing = (width - first_reading) / max(len(state.ghostDistances), 1)
        for i, _ in enumerate(state.ghostDistances):
            item = gui.text((first_reading + i * spacing, self.board_bottom + 6),
                            DRAGON_COLORS[i % len(DRAGON_COLORS)], '', 'Times',
                            12 if spacing < 80 else 16, 'bold')
            self.readings.append(item)
        self.update_hud(state)

    def update_hud(self, state):
        gui.changeText(self.score, f'SCORE: {state.score: 4d}')
        for i, (item, distance) in enumerate(zip(self.readings, state.ghostDistances), 1):
            value = '—' if distance is None else f'{distance:g}'
            gui.changeText(item, f'D{i}: {value}')

    def asset_frames(self, name, width, height=None):
        key = name, max(1, round(width)), height
        if key not in self.frames:
            with Image.open(ASSETS / name) as source:
                size = (key[1], max(1, round(height if height is not None
                                             else width * source.height / source.width)))
                self.frames[key] = [
                    ImageTk.PhotoImage(frame.convert('RGBA').resize(size, Image.Resampling.NEAREST))
                    for frame in ImageSequence.Iterator(source)
                ]
        return self.frames[key]

    def place_image(self, position, name, width, height=None, tag=''):
        frame = self.asset_frames(name, width, height)[0]
        return gui._canvas.create_image(*self.to_screen(position), image=frame, tags=tag)

    def drawStaticObjects(self, state):
        for position in self.layout.walls.asList():
            if position[1] > 1:
                self.place_image(position, 'wall.png', self.gridSize, self.gridSize, 'wall')
        for position in state.food.asList():
            item = self.place_image(position, 'coin.gif', self.gridSize * .5, tag='decoration')
            self.decorations.append(item)
        for position in state.capsules:
            self.place_image(position, 'sword.png', self.gridSize * .7,
                             self.gridSize * .7, 'decoration')

    def drawPacman(self, hero, index):
        width = self.gridSize * .8 * 6 / 11
        return [self.place_image(self.getPosition(hero), 'walk.gif', width, tag='character')]

    def drawGhost(self, dragon, index):
        item = gui._canvas.create_image(0, 0, tags='character')
        self.moveGhost(dragon, index, dragon, [item])
        return [item]

    def show_frame(self, item, position, name, width, delay):
        frames = self.asset_frames(name, width)
        frame = frames[int((monotonic() - self.started_at) / delay) % len(frames)]
        gui._canvas.coords(item, *self.to_screen(position))
        gui._canvas.itemconfigure(item, image=frame, state='normal')

    def movePacman(self, position, direction, image):
        name = 'walk_back.gif' if direction == 'North' else 'walk.gif'
        self.show_frame(image[0], position, name, self.gridSize * .8 * 6 / 11, .15)

    def moveGhost(self, dragon, index, previous, image):
        position = dragon.getPosition()
        if not self.showGhosts or position is None or position[1] <= 1:
            gui._canvas.itemconfigure(image[0], state='hidden')
            return
        direction = DRAGON_DIRECTIONS.get(self.getDirection(dragon), 'right')
        suffix = '_2' if index == 2 else ''
        self.show_frame(image[0], position, f'dragon_{direction}{suffix}.gif',
                        self.gridSize * .8, .15)

    def update(self, state):
        for index, agent in enumerate(state.agentStates):
            previous, image = self.agentImages[index]
            if agent.isPacman and state._agentMoved == index:
                self.animatePacman(agent, previous, image)
            elif not agent.isPacman:
                self.moveGhost(agent, index, previous, image)
            self.agentImages[index] = (agent, image)
        if self.decorations:
            frames = self.asset_frames('coin.gif', self.gridSize * .5)
            frame = frames[int((monotonic() - self.started_at) / .10) % len(frames)]
            for item in self.decorations:
                gui._canvas.itemconfigure(item, image=frame)
        self.update_hud(state)
        gui.refresh()

    def updateDistributions(self, distributions):
        if not self.showBeliefs:
            return
        canvas = gui._canvas
        if self.distributionImages is None:
            self.distributionImages = {}
            for position in self.layout.walls.asList(False):
                x, y = position
                if y <= 1:
                    continue
                cx, cy = self.to_screen(position)
                r = self.gridSize / 2 - 1
                self.distributionImages[x, y] = canvas.create_rectangle(
                    cx - r, cy - r, cx + r, cy + r, fill=BLACK, width=0)
            canvas.tag_raise('decoration')
            canvas.tag_raise('character')
        colors = [gui.colorToVector(DRAGON_COLORS[i % len(DRAGON_COLORS)])
                  for i in range(len(distributions))]
        for position, item in self.distributionImages.items():
            strength = [distribution.get(position, 0) ** .3 for distribution in distributions]
            color = [min(1, sum(weight * rgb[c] for weight, rgb in zip(strength, colors)))
                     for c in range(3)]
            gui.changeColor(item, gui.formatColor(*color))
        gui.refresh()
