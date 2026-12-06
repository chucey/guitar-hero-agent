from collections import deque
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from config import Config
from PPOAgent import PPOAgent
from interfacing.converting import detect_notes, render_notes
from prep_input import prep_vision_input

ROOT = Path(__file__).resolve().parent

VIDEO_PATH = ROOT / "images" / "vid2.mp4"
MODEL = ROOT / "weights" / "vision_global_best_medium.pt"
FRETS = ("green", "red", "yellow", "blue", "orange")

if not MODEL.is_file():
    raise FileNotFoundError(f"No weights found called {MODEL}")

config = Config()
agent = PPOAgent(
    state_dim=(12, 192, 128),
    action_dim=6,
    vision=True,
    device=str(config.device)
)
checkpoint = torch.load(MODEL, map_location=config.device)
agent.actor_critic.load_state_dict(checkpoint["model_state_dict"])
agent.actor_critic.eval()

video = cv2.VideoCapture(str(VIDEO_PATH))
if not video.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

frame_stack = deque(maxlen=4)

try:
    frame_number = 0

    while True:
        ok, game_frame_bgr = video.read()
        if not ok:
            break

        height, width = game_frame_bgr.shape[:2]
        if width <= 1762 or height <= 1384:
            raise ValueError(
                "source corners not correct!"
            )

        detected_notes = detect_notes(game_frame_bgr)
        note_image_rgb = render_notes(detected_notes)

        # model expects 4 frames stacked
        frame_chw = np.transpose(note_image_rgb, (2, 0, 1)).copy()
        if not frame_stack:
            for _ in range(4):
                frame_stack.append(frame_chw.copy())
        else:
            frame_stack.append(frame_chw)

        observation = {"screen": np.stack(frame_stack)}
        model_input = prep_vision_input(observation).to(config.device)

        with torch.inference_mode():
            action_logits, _ = agent.actor_critic(model_input)
            action = (action_logits[0] >= 0).cpu().numpy()

        # fancy printing
        pressed_frets = [
            fret for index, fret in enumerate(FRETS) if action[index]
        ]

        print(
            f"frame {frame_number}: action={action.astype(int).tolist()} "
            f"frets={pressed_frets or ['none']} strum={bool(action[5])}",
            flush=True
        )

        frame_number += 1
finally:
    video.release()