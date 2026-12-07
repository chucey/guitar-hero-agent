
'''
from the default player 1 keyboard settings in the game:

strum = down arrow / uparrow
green = a
red = s
yellow = j
blue = k
orange =l 
'''

import time
from pynput.keyboard import Key, Controller

class CloneHeroKeys:
    FRET_KEYS = ("a", "s", "j", "k", "l")
    STRUM_KEY = Key.down

    def __init__(self):
        self.previous_frets = [False] * 5
        self.keyboard = Controller()

    def process_action(self, frets, strum):
        if len(frets) != 5 or any(value not in (0, 1, False, True) for value in frets):
            raise ValueError("frets must contain exactly five 0/1 values")
        if strum not in (0, 1, False, True):
            raise ValueError("strum must be 0 or 1")

        current_frets = [bool(value) for value in frets]

        for key, was_pressed, is_pressed in zip(
            self.FRET_KEYS, self.previous_frets, current_frets
        ):
            if is_pressed and not was_pressed:
                self.keyboard.press(key)
            elif was_pressed and not is_pressed:
                self.keyboard.release(key)

        self.previous_frets = current_frets

        if strum:
            self.keyboard.press(self.STRUM_KEY)
            self.keyboard.release(self.STRUM_KEY)

    def release_all(self):
        for key, was_pressed in zip(self.FRET_KEYS, self.previous_frets):
            if was_pressed:
                self.keyboard.release(key)
        self.previous_frets = [False] * 5
        
        