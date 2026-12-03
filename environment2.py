import numpy as np
import gymnasium as gym
from gymnasium import spaces

from note2 import Note, NoteTechnique

class GuitarHeroEnv(gym.Env):
    """A small, chart-informed Guitar Hero simulator.

    Actions: MultiDiscrete([32, 2]): five-fret mask + one-frame strum pulse.
    Observations: structured upcoming chart + current state + rendered RGB frame.
    Time advances by dt each step; simulation does not sleep in real time.
    """
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        song,
        dt=0.02,
        hit_window=0.10,
        lookahead=10,
        segment_seconds=None,
        render_mode=None,
        sustain_reward_per_second=0.25,
        hit_reward=1.0,
        miss_penalty=1.0,
        ignored_note_penalty=0.25,
        wrong_strum_penalty=0.05,
        completion_reward=1.0,
    ):
        super().__init__()
        self.song = sorted(list(song), key=lambda n: n.time)
        if not self.song:
            raise ValueError("song must contain at least one note")
        if not all(isinstance(n, Note) for n in self.song):
            raise TypeError("song must be a sequence of Note objects")
        if dt <= 0 or hit_window <= 0 or lookahead < 1:
            raise ValueError("dt, hit_window, and lookahead must be positive")
        self.dt = float(dt)
        self.hit_window = float(hit_window)
        self.lookahead = int(lookahead)
        self.segment_seconds = segment_seconds
        self.render_mode = render_mode
        self.sustain_reward_per_second = sustain_reward_per_second
        self.hit_reward = hit_reward
        self.miss_penalty = miss_penalty
        self.ignored_note_penalty = ignored_note_penalty
        self.wrong_strum_penalty = wrong_strum_penalty
        self.completion_reward = completion_reward

        self.action_space = spaces.MultiDiscrete([32, 2])
        self.screen_shape = (128, 192, 3)
        self._highway_background = None
        self.observation_space = spaces.Dict({
            "upcoming_notes": spaces.Box(
                                low=-1.0,
                                high=1.0,
                                shape=(self.lookahead, 15),
                                dtype=np.float32
                            ),
            "note_mask": spaces.MultiBinary(self.lookahead),
            "current_frets": spaces.MultiBinary(5),
            "active_sustains": spaces.Box(
                low=0.0, high=1.0,
                shape=(5, 2), dtype=np.float32
            ),
            "game_stats": spaces.Box(
                low=0.0, high=1.0,
                shape=(4,), dtype=np.float32
            ),
            "screen": spaces.Box(
                low=0, high=255,
                shape=self.screen_shape, dtype=np.uint8
            ),
        })
        self.reset()

    def _make_note_state(self, note, segment_end=None):
        durations = np.asarray(note.durations, dtype=np.float32)
        if segment_end is not None:
            durations = np.minimum(
                durations,
                max(0.0, float(segment_end - note.time)),
            )

        return {
            "time": note.time,
            "frets": np.asarray(note.frets, dtype=np.int8),
            "durations": durations,
            "technique": note.technique,
            "is_open": note.is_open,
            "hit": False,
            "missed": False,
            "attempted": False,
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.notes_hit = 0
        self.notes_missed = 0
        self.notes_ignored = 0
        self.wrong_strums = 0
        self.strums = 0
        self.hit_reward_total = 0.0
        self.miss_penalty_total = 0.0
        self.ignored_note_penalty_total = 0.0
        self.wrong_strum_penalty_total = 0.0
        self.current_frets = np.zeros(5, dtype=np.int8)
        self.active_sustains = []
        self.sustain_seconds_required = 0.0
        self.sustain_seconds_hit_required = 0.0
        self.sustain_seconds_held = 0.0
        self.steps = 0

        if self.segment_seconds is None or self.segment_seconds <= 0:
            self.start_time = 0.0
            self.end_time = (
                max(n.time + max(n.durations) for n in self.song)
                + self.hit_window
                + self.dt
            )
            segment_end = None
        else:
            valid_starts = [
                n.time
                for n in self.song
                if not any(
                    previous.time < n.time
                    < previous.time + max(previous.durations)
                    for previous in self.song
                )
            ]
            self.start_time = float(
                self.np_random.choice(valid_starts)
            )
            self.end_time = self.start_time + self.segment_seconds
            segment_end = self.end_time
        self.time = self.start_time

        self.notes = [
            self._make_note_state(n, segment_end)
            for n in self.song
            if self.start_time <= n.time <= self.end_time
            ]

        if not self.notes:
            raise RuntimeError("Selected segment contains no notes")

        self.sustain_seconds_required = self._calculate_sustain_seconds(
            self.notes
        )
        return self._get_observation(), self._info()

    @staticmethod
    def _calculate_sustain_seconds(notes):
        intervals_by_fret = [[] for _ in range(5)]
        for note in notes:
            for fret, duration in enumerate(note["durations"]):
                if duration > 0:
                    intervals_by_fret[fret].append(
                        (note["time"], note["time"] + float(duration))
                    )

        total = 0.0
        for intervals in intervals_by_fret:
            current_start = None
            current_end = None
            for start, end in sorted(intervals):
                if current_start is None:
                    current_start, current_end = start, end
                elif start <= current_end:
                    current_end = max(current_end, end)
                else:
                    total += current_end - current_start
                    current_start, current_end = start, end
            if current_start is not None:
                total += current_end - current_start
        return total
    
    def _start_sustains(self, note):
        for fret, duration in enumerate(note["durations"]):
            if duration <= 0:
                continue

            end_time = note["time"] + float(duration)

            if end_time <= self.time:
                continue

            existing = next(
                (
                    sustain
                    for sustain in self.active_sustains
                    if sustain["fret"] == fret
                ),
                None,
            )
            if existing is not None:
                previous_end_time = existing["end_time"]
                existing["end_time"] = max(existing["end_time"], end_time)
                existing["paid_until"] = max(existing["paid_until"], self.time)
                self.sustain_seconds_hit_required += max(
                    0.0,
                    existing["end_time"] - previous_end_time,
                )
                continue

            self.active_sustains.append({
                "fret": fret,
                "end_time": end_time,
                "paid_until": self.time,
            })
            self.sustain_seconds_hit_required += end_time - self.time

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("action must be [fret_mask, strum] in MultiDiscrete space")
        action = np.asarray(action, dtype=np.int8)

        fret_mask, strum = int(action[0]), int(action[1])
        reward = 0.0

        previous_frets = self.current_frets.copy()
        self.current_frets = np.array(
            [(fret_mask >> fret) & 1 for fret in range(5)],
            dtype=np.int8,
        )

        new_presses = (
            (self.current_frets == 1)
            & (previous_frets == 0)
        )

        # Process strum first if the player strums this frame.
        if strum == 1:
            self.strums += 1
            reward += self._process_strum()
        else:
            reward += self._process_fret_changes(new_presses)

        reward += self._process_misses()
        reward += self._process_sustains()

        self.time += self.dt
        self.steps += 1

        terminated = self.time > self.end_time
        truncated = False

        if terminated:
            reward += self.completion_reward

        obs = self._get_observation()
        info = self._info()

        return obs, float(reward), terminated, truncated, info

    def _process_strum(self):
        note = self._get_candidate()

        if note is None:
            self.wrong_strums += 1
            self.wrong_strum_penalty_total += self.wrong_strum_penalty
            self.combo = 0
            return -self.wrong_strum_penalty

        note["attempted"] = True
        if np.array_equal(self.current_frets, note["frets"]):
            return self._register_hit(note)

        self.wrong_strums += 1
        self.wrong_strum_penalty_total += self.wrong_strum_penalty
        self.combo = 0
        return -self.wrong_strum_penalty

    def _process_fret_changes(self, new_presses):
        note = self._get_candidate()

        if note is None:
            return 0.0

        if np.any(self.current_frets) or np.any(new_presses):
            note["attempted"] = True

        technique = note["technique"]

        if technique == NoteTechnique.STRUM:
            return 0.0

        # Only single-fret HOPOs and taps are handled here.
        if np.sum(note["frets"]) != 1:
            return 0.0

        # Require the correct fret combination.
        if not np.array_equal(
            self.current_frets,
            note["frets"]
        ):
            return 0.0

        target_fret = int(np.argmax(note["frets"]))

        # The target fret must have been newly pressed.
        if not new_presses[target_fret]:
            return 0.0

        if technique == NoteTechnique.TAP:
            return self._register_hit(note)

        if technique == NoteTechnique.HOPO:
            return self._register_hit(note)

        return 0.0

    def _process_misses(self):
        reward = 0.0
        for note in self.notes:
            if (not note["hit"] and not note["missed"]
                    and self.time > note["time"] + self.hit_window):
                note["missed"] = True
                self.notes_missed += 1
                self.miss_penalty_total += self.miss_penalty
                self.combo = 0
                reward -= self.miss_penalty
                if not note["attempted"]:
                    self.notes_ignored += 1
                    self.ignored_note_penalty_total += self.ignored_note_penalty
                    reward -= self.ignored_note_penalty
        return reward

    def _process_sustains(self):
        reward = 0.0
        remaining = []

        for sustain in self.active_sustains:
            fret = sustain["fret"]

            # Check whether the required fret is still held.
            if self.current_frets[fret] == 0:
                reward -= 0.5
                continue

            until = min(
                self.time + self.dt,
                sustain["end_time"]
            )

            elapsed = max(
                0.0,
                until - sustain["paid_until"]
            )
            elapsed = min(
                elapsed,
                max(0.0, sustain["end_time"] - sustain["paid_until"]),
            )

            reward += (
                elapsed * self.sustain_reward_per_second
            )
            self.sustain_seconds_held += elapsed

            sustain["paid_until"] = until

            if until < sustain["end_time"]:
                remaining.append(sustain)

        self.active_sustains = remaining

        return reward

    def _register_hit(self, note):
        note["hit"] = True

        self.notes_hit += 1
        self.hit_reward_total += self.hit_reward
        self.combo += 1
        self.max_combo = max(self.max_combo, self.combo)

        multiplier = 1 + min(self.combo // 10, 3)
        self.score += 50 * multiplier

        self._start_sustains(note)

        return self.hit_reward

    def _get_candidate(self):
        candidates = [
            n for n in self.notes
            if not n["hit"]
            and not n["missed"]
            and abs(self.time - n["time"]) <= self.hit_window
        ]

        if not candidates:
            return None

        return min(
            candidates,
            key=lambda n: (n["time"], abs(self.time - n["time"]))
        )

    def _get_observation(self):
       
        upcoming = np.zeros((self.lookahead, 15), dtype=np.float32)
        mask = np.zeros(self.lookahead, dtype=np.int8)

        future = [
            n for n in self.notes
            if not n["hit"]
            and not n["missed"]
            and n["time"] + self.hit_window >= self.time
        ][:self.lookahead]

        for i, n in enumerate(future):
            delta = (n["time"] - self.time) / 2.0

            upcoming[i, 0] = np.clip(delta, -1.0, 1.0)
            upcoming[i, 1:6] = n["frets"]
            upcoming[i, 6:11] = np.clip(n["durations"] / 2.0, 0.0, 1.0)
            upcoming[i, 11] = float(n["technique"] == NoteTechnique.STRUM)
            upcoming[i, 12] = float(n["technique"] == NoteTechnique.HOPO)
            upcoming[i, 13] = float(n["technique"] == NoteTechnique.TAP)
            upcoming[i, 14] = float(n["is_open"])

            mask[i] = 1

        sustains = np.zeros((5, 2), dtype=np.float32)
        for s in self.active_sustains:
            fret = s["fret"]

            sustains[fret, 0] = 1.0
            sustains[fret, 1] = max(sustains[fret, 1],
                                    np.clip((s["end_time"] - self.time) / 5.0, 0.0, 1.0)
            )

        total = max(len(self.notes), 1)
        stats = np.array([
            np.clip(self.combo / 100.0, 0, 1),
            np.clip(self.score / max(1, 200 * total), 0, 1),
            np.clip((self.time - self.start_time) / max(self.end_time - self.start_time, self.dt), 0, 1),
            np.clip(self.notes_hit / total, 0, 1),
        ], dtype=np.float32)

        return {
            "upcoming_notes": upcoming,
            "note_mask": mask,
            "current_frets": self.current_frets.copy(),
            "active_sustains": sustains,
            "game_stats": stats,
            "screen": self._render_small(),
        }

    def _info(self):
        total = max(len(self.notes), 1)
        if self.sustain_seconds_required > 0:
            sustain_coverage = (
                self.sustain_seconds_held
                / self.sustain_seconds_required
            )
            sustain_completion = (
                self.sustain_seconds_held
                / self.sustain_seconds_hit_required
                if self.sustain_seconds_hit_required > 0
                else 0.0
            )
        else:
            sustain_coverage = 1.0
            sustain_completion = 1.0

        technique_categories = {
            "regular_strum": lambda note: (
                note["technique"] == NoteTechnique.STRUM
                and sum(note["frets"]) <= 1
                and not note["is_open"]
            ),
            "hopo": lambda note: note["technique"] == NoteTechnique.HOPO,
            "tap": lambda note: note["technique"] == NoteTechnique.TAP,
            "chord": lambda note: sum(note["frets"]) > 1,
            "open_note": lambda note: note["is_open"],
            "sustain_note": lambda note: any(
                duration > 0 for duration in note["durations"]
            ),
        }
        technique_metrics = {}
        for category, matches in technique_categories.items():
            category_notes = [note for note in self.notes if matches(note)]
            category_total = len(category_notes)
            category_hits = sum(note["hit"] for note in category_notes)
            category_misses = sum(note["missed"] for note in category_notes)
            technique_metrics.update({
                f"{category}_accuracy": float(
                    category_hits / max(category_total, 1)
                ),
                f"{category}_notes_hit": int(category_hits),
                f"{category}_notes_missed": int(category_misses),
                f"{category}_notes_total": int(category_total),
            })

        return {
            "score": int(self.score),
            "combo": int(self.combo),
            "max_combo": int(self.max_combo),
            "notes_hit": int(self.notes_hit),
            "notes_missed": int(self.notes_missed),
            "notes_ignored": int(self.notes_ignored),
            "strums": int(self.strums),
            "wrong_strums": int(self.wrong_strums),
            "hit_reward": float(self.hit_reward_total),
            "miss_penalty": float(self.miss_penalty_total),
            "ignored_note_penalty": float(self.ignored_note_penalty_total),
            "wrong_strum_penalty": float(self.wrong_strum_penalty_total),
            "accuracy": float(self.notes_hit / total),
            "sustain_accuracy": float(sustain_coverage),
            "sustain_coverage": float(sustain_coverage),
            "sustain_completion": float(sustain_completion),
            "sustain_required_seconds": float(self.sustain_seconds_required),
            "sustain_held_seconds": float(self.sustain_seconds_held),
            "time": float(self.time),
            **technique_metrics,
        }

    def _render_small(self):
        """Render a landscape, Clone Hero-style perspective note highway."""
        height, width, _ = self.screen_shape
        center_x = width // 2
        top_y = 0
        hit_y = int(height * 0.82)
        receptor_y = int(height * 0.91)
        top_spacing = width / 20.0
        bottom_spacing = width / 5.5
        top_lane_width = max(1.5, top_spacing * 0.42)
        bottom_lane_width = max(4.0, bottom_spacing * 0.42)
        pixels_per_second = 30.0 * height / 96.0
        colors = [
            (30, 220, 70),
            (220, 40, 40),
            (235, 210, 30),
            (40, 100, 230),
            (230, 120, 25),
        ]
        sustain_colors = [
            (15, 110, 35),
            (110, 20, 20),
            (120, 105, 15),
            (20, 50, 115),
            (115, 60, 12),
        ]

        def depth_at(y):
            return np.clip(
                (y - top_y) / max(1, hit_y - top_y),
                0.0,
                1.0,
            )

        def lane_center(fret, depth):
            spacing = top_spacing + depth * (bottom_spacing - top_spacing)
            return center_x + (fret - 2) * spacing

        def lane_width(depth):
            return top_lane_width + depth * (bottom_lane_width - top_lane_width)

        def draw_ellipse(img, x, y, radius_x, radius_y, color):
            radius_x = max(1.0, float(radius_x))
            radius_y = max(1.0, float(radius_y))
            x0 = max(0, int(x - radius_x))
            x1 = min(width, int(x + radius_x + 1))
            y0 = max(0, int(y - radius_y))
            y1 = min(height, int(y + radius_y + 1))
            if x0 >= x1 or y0 >= y1:
                return
            xs = np.arange(x0, x1, dtype=np.float32)[None, :]
            ys = np.arange(y0, y1, dtype=np.float32)[:, None]
            mask = (
                ((xs - x) / radius_x) ** 2
                + ((ys - y) / radius_y) ** 2
                <= 1.0
            )
            img[y0:y1, x0:x1][mask] = color

        def draw_gem(img, x, y, radius, color, technique=None):
            radius_x = radius
            radius_y = max(2.0, radius * 0.48)
            draw_ellipse(
                img,
                x,
                y + 1,
                radius_x + 1.5,
                radius_y + 1.5,
                (2, 3, 6),
            )
            draw_ellipse(img, x, y, radius_x, radius_y, color)
            draw_ellipse(
                img,
                x,
                y - radius_y * 0.22,
                radius_x * 0.68,
                max(1.0, radius_y * 0.32),
                (245, 245, 235),
            )

            if technique == "hopo":
                draw_ellipse(
                    img,
                    x,
                    y,
                    radius_x * 0.82,
                    radius_y * 0.74,
                    (248, 248, 240),
                )
                draw_ellipse(
                    img,
                    x,
                    y,
                    radius_x * 0.62,
                    radius_y * 0.52,
                    color,
                )
            elif technique == "tap":
                draw_ellipse(
                    img,
                    x,
                    y,
                    radius_x * 0.82,
                    radius_y * 0.74,
                    (248, 248, 240),
                )
                draw_ellipse(
                    img,
                    x,
                    y,
                    radius_x * 0.62,
                    radius_y * 0.52,
                    color,
                )
                draw_ellipse(
                    img,
                    x,
                    y,
                    radius_x * 0.2,
                    radius_y * 0.25,
                    (248, 248, 240),
                )

        if self._highway_background is None:
            background = np.empty(self.screen_shape, dtype=np.uint8)
            background[:] = (14, 16, 21)
            texture_rng = np.random.default_rng(17)
            texture_noise = texture_rng.integers(
                -2,
                3,
                size=(height, width),
                dtype=np.int16,
            )

            for row in range(height):
                depth = depth_at(row)
                spacing = top_spacing + depth * (
                    bottom_spacing - top_spacing
                )
                left = max(0, int(center_x - 2.5 * spacing))
                right = min(width, int(center_x + 2.5 * spacing + 1))
                if left < right:
                    shade = 15 + int(depth * 5)
                    noise = texture_noise[row, left:right]
                    background[row, left:right, 0] = np.clip(
                        shade + noise, 0, 255
                    )
                    background[row, left:right, 1] = np.clip(
                        shade + 2 + noise, 0, 255
                    )
                    background[row, left:right, 2] = np.clip(
                        shade + 7 + noise, 0, 255
                    )

            # Subtle longitudinal grain gives the dark highway surface depth.
            rows = np.arange(height)
            depths = np.array([depth_at(row) for row in rows])
            half_widths = 2.5 * (
                top_spacing
                + depths * (bottom_spacing - top_spacing)
            )
            grain_rng = np.random.default_rng(23)
            for _ in range(28):
                relative_x = grain_rng.uniform(-0.96, 0.96)
                amplitude = grain_rng.uniform(0.3, 1.8)
                frequency = grain_rng.uniform(0.025, 0.09)
                phase = grain_rng.uniform(0.0, 2.0 * np.pi)
                curve = (
                    center_x
                    + relative_x * half_widths
                    + np.sin(rows * frequency + phase) * amplitude
                ).astype(int)
                valid = (
                    (curve >= 0)
                    & (curve < width)
                    & (curve >= center_x - half_widths)
                    & (curve <= center_x + half_widths)
                )
                background[rows[valid], curve[valid]] = (26, 28, 33)

            # Lane separators and polished outer rails converge toward the horizon.
            for row in range(height):
                depth = depth_at(row)
                for fret in range(1, 5):
                    x = int(lane_center(fret - 0.5, depth))
                    if 0 <= x < width:
                        background[row, x] = (39, 42, 48)
                spacing = top_spacing + depth * (
                    bottom_spacing - top_spacing
                )
                edge_left = int(center_x - 2.5 * spacing)
                edge_right = int(center_x + 2.5 * spacing)
                for offset, shade in ((0, 80), (1, 48), (2, 28)):
                    for x in (edge_left + offset, edge_right - offset):
                        if 0 <= x < width:
                            background[row, x] = (shade, shade + 2, shade + 7)

            self._highway_background = background

        img = self._highway_background.copy()

        def draw_sustain(fret, start_y, end_y):
            start_y = max(top_y, int(start_y))
            end_y = min(hit_y, int(end_y))
            if end_y <= start_y:
                return
            for row in range(start_y, end_y + 1):
                depth = depth_at(row)
                x = int(lane_center(fret, depth))
                half_width = max(1, int(lane_width(depth) * 0.28))
                img[row, max(0, x - half_width):min(width, x + half_width + 1)] = (
                    sustain_colors[fret]
                )

        # Draw notes and their tails from farthest to nearest.
        for n in self.notes:
            if n["hit"] or n["missed"]:
                continue
            y = int(hit_y - (n["time"] - self.time) * pixels_per_second)
            if top_y - 20 <= y <= height:
                for fret, active in enumerate(n["frets"]):
                    if active:
                        draw_sustain(
                            fret,
                            y,
                            y + n["durations"][fret] * pixels_per_second,
                        )
                        depth = depth_at(y)
                        draw_gem(
                            img,
                            lane_center(fret, depth),
                            y,
                            max(2.0, lane_width(depth) * 0.46),
                            colors[fret],
                            n["technique"].value,
                        )

        # Continue active sustains below the hit line.
        for sustain in self.active_sustains:
            fret = sustain["fret"]
            tail_end = int(
                hit_y
                + max(0.0, sustain["end_time"] - self.time)
                * pixels_per_second
            )
            tail_end = min(height - 1, tail_end)
            for row in range(hit_y, tail_end + 1):
                x = int(lane_center(fret, 1.0))
                half_width = max(1, int(bottom_lane_width * 0.28))
                img[row, max(0, x - half_width):min(width, x + half_width + 1)] = (
                    sustain_colors[fret]
                )

        # Draw the hit line above glossy fret receptors.
        bar_left = max(
            0,
            int(center_x - 2.5 * bottom_spacing),
        )
        bar_right = min(
            width,
            int(center_x + 2.5 * bottom_spacing + 1),
        )
        img[hit_y - 1:hit_y + 2, bar_left:bar_right] = (135, 137, 143)
        img[hit_y - 1, bar_left:bar_right] = (205, 207, 211)

        for fret in range(5):
            x = lane_center(fret, 1.0)
            radius_x = max(8.0, bottom_lane_width * 0.48)
            radius_y = max(4.0, radius_x * 0.38)
            draw_ellipse(
                img,
                x,
                receptor_y + 1,
                radius_x + 2,
                radius_y + 2,
                (3, 4, 7),
            )
            draw_ellipse(
                img,
                x,
                receptor_y,
                radius_x,
                radius_y,
                colors[fret],
            )
            draw_ellipse(
                img,
                x,
                receptor_y,
                radius_x * 0.72,
                radius_y * 0.62,
                (12, 14, 19),
            )
            draw_ellipse(
                img,
                x,
                receptor_y - radius_y * 0.32,
                radius_x * 0.42,
                max(1.0, radius_y * 0.2),
                (175, 180, 184),
            )
            if self.current_frets[fret]:
                draw_ellipse(
                    img,
                    x,
                    receptor_y,
                    radius_x * 0.45,
                    radius_y * 0.35,
                    colors[fret],
                )
        return img

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        return self._render_small()
