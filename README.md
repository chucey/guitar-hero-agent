# Guitar Hero Agent

A reinforcement-learning project that trains a PPO agent to play Guitar Hero /
Clone Hero-style note charts. The project includes a `.chart` parser, a
Gymnasium environment, chart-based and image-based observations, and checkpointed
training with difficulty rehearsal.

## Features

- Parses guitar note charts with tempo changes, fret notes, chords, sustains,
  HOPOs, and taps. **Note, even though the parser can handle HOPOs and taps, those note techniques have not been considered for this project. We did our best to expclude songs with those techniques from the dataset**
- Simulates fret presses, strums, hit windows, misses, score, combo, and sustain
  rewards in `GuitarHeroEnv`.
- Offers two policy input modes:
  - `vision_actor_critic`: a landscape `(128, 192, 3)` rendered note highway
    with four stacked RGB frames.
  - `chart_actor_critic`: structured note and gameplay observations.
- Uses PPO with a structured action space:
  - `fret_mask`: integer from `0` to `31` representing a combination of five
    frets.
  - `strum`: `0` or `1`.
- Logs training, evaluation, technique, reward, and PPO metrics to Weights &
  Biases (optional).
- Supports Easy-to-Medium-to-Hard-to-Expert curriculum transfer and seeded
  70/30 rehearsal of the previous difficulty.
- Saves difficulty-specific checkpoints and preserves the source difficulty
  checkpoint when starting the next curriculum stage.

## Requirements

- Python with the packages listed in [`requirements.txt`](requirements.txt).
- Guitar Hero / Clone Hero `.chart` files organized as described below.
- A GPU is optional. The project selects CUDA, Apple MPS, or CPU through
  [`config.py`](config.py).
- Weights & Biases is optional and only used when `--use_wandb` is supplied.

Create and activate a virtual environment, then install the project
requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The pinned requirements include CUDA-related packages. On macOS or another
non-CUDA platform, dependency installation may require using a platform-
appropriate PyTorch installation instead of the CUDA-specific pins.

## Chart dataset layout

The default chart root is the repository's `songs/` directory. Training and
held-out evaluation charts are discovered recursively:

```text
songs/
├── train/
│   ├── Song A/
│   │   └── notes.chart
│   └── Song B/
│       └── notes.chart
└── eval/
    └── Held-out Song/
        └── notes.chart
```

Keep evaluation songs separate from training songs to preserve the holdout.
Each song directory should contain the chart file for that song. Training uses
at most the first sorted `.chart` file found in each song directory.

The parser supports the standard guitar difficulty tracks (`EasySingle`,
`MediumSingle`, `HardSingle`, and `ExpertSingle`), tempo changes, fret notes,
chords, sustains, HOPOs, and taps. It currently does not parse open notes,
drums, solos, star power, or other instrument tracks. A chart that lacks the
requested difficulty is skipped with a diagnostic.

## Train

From the repository root:

```bash
python -m main \
  --agent_name vision_actor_critic \
  --difficulty Easy
```

Choose `chart_actor_critic` to train from structured chart observations:

```bash
python -m main \
  --agent_name chart_actor_critic \
  --difficulty Easy
```

Enable Weights & Biases logging with `--use_wandb`. Set `WANDB_API_KEY` in the
environment or in a local `.env` file; do not commit credentials:

```bash
python -m main \
  --agent_name vision_actor_critic \
  --difficulty Medium \
  --use_wandb
```

Available CLI options:

| Option          | Description                                                                     |
| --------------- | ------------------------------------------------------------------------------- |
| `--agent_name`  | Required. `vision_actor_critic` or `chart_actor_critic`.                        |
| `--difficulty`  | Required. `Easy`, `Medium`, `Hard`, or `Expert`.                                |
| `--charts_path` | Dataset root containing `train/` and optionally `eval/`. Defaults to `./songs`. |
| `--seed`        | Random seed for song ordering and the rehearsal schedule. Defaults to `42`.     |
| `--use_wandb`   | Enable Weights & Biases logging.                                                |

The current script trains on segment durations of 15, 20, 30, 40, 50, and 60
seconds. It runs 120 iterations per duration, evaluates every 5 iterations,
and uses 15 evaluation episodes. These values are currently configured in
[`main.py`](main.py).

The landscape vision input shape differs from earlier portrait checkpoints.
Vision checkpoints created for the old `(192, 128)` frame size are not
compatible; start a fresh vision model when using this renderer.

## Curriculum and rehearsal

When training a difficulty above Easy, the agent initializes from that
difficulty's previous-stage `global_best.pt`, unless a `latest.pt` already
exists for the target difficulty. It then samples target and rehearsal episodes
according to a seeded schedule:

| Target difficulty | Training mix         |
| ----------------- | -------------------- |
| Easy              | 100% Easy            |
| Medium            | 70% Medium, 30% Easy |
| Hard              | 70% Hard, 30% Medium |
| Expert            | 70% Expert, 30% Hard |

The same `--seed` reproduces the schedule for a given run configuration. Each
duration receives a seed derived from the base seed and its position in the
duration list. The agent is evaluated on both the target difficulty and the
rehearsal difficulty so retention can be monitored.

## Checkpoints

Checkpoints are stored relative to the current working directory:

```text
checkpoints/structured_action/
├── vision/
│   ├── easy/
│   ├── medium/
│   ├── hard/
│   └── expert/
└── chart/
    └── ...
```

Each trained difficulty directory can contain:

- `latest.pt`: most recent saved state, used to resume that difficulty.
- `best.pt`: best target-difficulty evaluation reward checkpoint.
- `global_best.pt`: best target-difficulty checkpoint according to normalized
  held-out reward per environment step.
- Periodic iteration checkpoints.

When starting a new stage, the previous difficulty's `global_best.pt` is loaded
as the source model. Training writes checkpoints only in the target difficulty's
directory, leaving the source checkpoint untouched as a fallback.

## Metrics

Training and evaluation metrics are grouped by difficulty in W&B. Common
metrics include:

- `accuracy`: fraction of notes hit in the segment.
- `reward_per_step`: total episode reward divided by environment steps.
- `score_per_step`: game score divided by environment steps.
- `notes_hit_per_step`, `notes_missed_per_step`, and
  `notes_ignored_per_step`: note counts per environment step.
- Technique-specific accuracy for regular strums, HOPOs, taps, chords, open
  notes, and sustain notes.
- Sustain coverage and completion.
- PPO diagnostics including approximate KL, clip fraction, entropy, and
  explained variance.

“Per step” is a rate per environment action, not a 0-to-1 normalized score.
With the default `dt=0.02` seconds, 50 environment steps represent one
simulated second. Use `accuracy` when you want a proportion of chart notes hit.

## Tests and environment checks

Run the unit tests from the repository root:

```bash
python -m unittest tests.test_environment2 tests.test_oracle_controller
```

The chart-aware oracle controller is a validation tool, not part of PPO
training. It reads the chart directly and helps test environment mechanics
against known-correct actions.

## Main files

| File                                               | Purpose                                                                     |
| -------------------------------------------------- | --------------------------------------------------------------------------- |
| [`main.py`](main.py)                               | CLI entry point, dataset loading, curriculum scheduling, and trainer setup. |
| [`PPOAgent.py`](PPOAgent.py)                       | PPO policy, evaluation, training loop, W&B logging, and checkpointing.      |
| [`environment2.py`](environment2.py)               | Gymnasium game simulation, rewards, observations, and rendering.            |
| [`chart_parser2.py`](chart_parser2.py)             | `.chart` parsing and note/technique construction.                           |
| [`note2.py`](note2.py)                             | Note model and technique enumeration.                                       |
| [`prep_input.py`](prep_input.py)                   | Observation preprocessing and frame stacking.                               |
| [`vision_actor_critic.py`](vision_actor_critic.py) | CNN actor-critic for rendered observations.                                 |
| [`chart_actor_critic.py`](chart_actor_critic.py)   | Actor-critic for structured chart observations.                             |
| [`oracle_controller.py`](oracle_controller.py)     | Chart-aware controller used for environment validation.                     |
