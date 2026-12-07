from collections import deque
from pathlib import Path
import sys
from time import sleep

import cv2
import numpy as np
import torch

from config import Config
from PPOAgent import PPOAgent
from interfacing.converting import capture_window, detect_notes, render_notes
from prep_input import prep_vision_input
from interfacing.keypress import CloneHeroKeys

ROOT = Path(__file__).resolve().parent

# VIDEO_PATH = ROOT / "images" / "vid2.mp4"
MODEL = ROOT / "weights" / "vision_global_best_medium.pt" # <- change this to the path you want to use
FRETS = ("green", "red", "yellow", "blue", "orange")

if not MODEL.is_file():
    raise FileNotFoundError(f"No weights found called {MODEL}")

config = Config()
frame_height, frame_width = 192, 128
example_observation = {
    "screen": np.zeros((4, 3, frame_height, frame_width), dtype=np.uint8)
}
state_dim = tuple(prep_vision_input(example_observation).shape[1:])

agent = PPOAgent(
    state_dim=state_dim,
    action_dim=2,
    action_dims=(32, 2), # (fret_mask, strum)
    vision=True,
    device=config.device
) 

# PPOAgent class initailzes the actor_critic model, which is the VisionActorCritic class defined in vision_actor_critic.py. 
# The state_dim is the shape of the input to the model, which is (3, 192, 128) for a single frame. The action_dim is 2 because there are two actions: 
# fret_mask and strum. The action_dims is (32, 2) because there are 32 possible fret masks and 2 possible strum actions. The vision parameter is set to True 
# \because we are using the VisionActorCritic model. The device parameter is set to the device specified in the config file (either "cpu" or "cuda").

checkpoint = torch.load(MODEL, map_location=config.device)
try:
    agent.actor_critic.load_state_dict(checkpoint["model_state_dict"])jlasjlskk
except RuntimeError as exc:
    raise RuntimeError(
        "Checkpoint architecture does not match portrait observations and "
        "the structured action space (32 fret masks + 2 strum choices). "
        "Use weights trained with the current portrait input and action "
        "representation."
    ) from exc
agent.actor_critic.eval()

keys = CloneHeroKeys()
frame_stack = deque(maxlen=4)

# debug window settings
window = "Converted notes"
cv2.namedWindow(window, cv2.WINDOW_NORMAL)
cv2.moveWindow(window, 1920, 0)

try:
    frame_number = 0

    while True:
        game_frame_bgr = capture_window("Clone Hero")

        height, width = game_frame_bgr.shape[:2]
        if width <= 1762 or height <= 1384:
            raise ValueError(
                "source corners not correct!"
            )

        detected_notes = detect_notes(game_frame_bgr)
        note_image_rgb = render_notes(detected_notes)
        note_image_rgb = cv2.resize(
            note_image_rgb,
            (frame_width, frame_height),
            interpolation=cv2.INTER_AREA,
        )

        # model expects 4 frames stacked
        frame_chw = np.transpose(note_image_rgb, (2, 0, 1)).copy()
        if not frame_stack:
            for _ in range(4):
                frame_stack.append(frame_chw.copy())
        else:
            frame_stack.append(frame_chw)

        observation = {"screen": np.stack(frame_stack)}

        with torch.inference_mode():
            # action selection comes from the PPOAgent class
            action, _, _ = agent.select_action(observation)

        # convert the action to a human-readable format
        fret_mask, strum = map(int, action)
        fret_states = [(fret_mask >> fret) & 1 for fret in range(5)]
        keys.process_action(fret_states, strum)

        print(f'frets={fret_states}, strum={strum}') # for debugging

        # comment the next three lines out for turning off debugging
        debug_view = cv2.cvtColor(note_image_rgb, cv2.COLOR_RGB2BGR)
        cv2.imshow(window, debug_view)
        cv2.waitKey(1)

        frame_number += 1
        sleep(1 / 50) # FPS limiter
finally:
    keys.release_all()