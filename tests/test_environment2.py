import unittest

from environment2 import GuitarHeroEnv
from note2 import Note, NoteTechnique


class ActiveSustainTests(unittest.TestCase):
    def test_unattempted_note_is_tracked_and_penalized(self):
        song = [
            Note(
                time=0.2,
                frets=(True, False, False, False, False),
                durations=(0, 0, 0, 0, 0),
                technique=NoteTechnique.STRUM,
            ),
        ]
        env = GuitarHeroEnv(song, dt=0.1)
        env.reset()

        terminated = False
        while not terminated:
            _, _, terminated, _, info = env.step([0, 0])

        self.assertEqual(info["notes_missed"], 1)
        self.assertEqual(info["notes_ignored"], 1)
        self.assertEqual(info["ignored_note_penalty"], 0.25)

    def test_overlapping_same_fret_sustains_are_coalesced(self):
        song = [
            Note(
                time=1.0,
                frets=(True, False, False, False, False),
                durations=(2.0, 0, 0, 0, 0),
                technique=NoteTechnique.STRUM,
            ),
            Note(
                time=1.5,
                frets=(True, False, False, False, False),
                durations=(3.0, 0, 0, 0, 0),
                technique=NoteTechnique.STRUM,
            ),
        ]
        env = GuitarHeroEnv(song, dt=0.1)
        env.reset()

        env.time = 1.0
        env._register_hit(env.notes[0])
        env.time = 1.5
        env._register_hit(env.notes[1])

        self.assertEqual(len(env.active_sustains), 1)
        self.assertEqual(env.active_sustains[0]["fret"], 0)
        self.assertEqual(env.active_sustains[0]["end_time"], 4.5)

        observation = env._get_observation()
        self.assertEqual(observation["active_sustains"][0, 0], 1.0)
        self.assertAlmostEqual(observation["active_sustains"][0, 1], 0.6)

        env.current_frets[0] = 1
        reward = env._process_sustains()
        self.assertAlmostEqual(reward, 0.025)

    def test_sustain_metrics_report_full_completion(self):
        song = [
            Note(
                time=1.0,
                frets=(True, False, False, False, False),
                durations=(1.0, 0, 0, 0, 0),
                technique=NoteTechnique.STRUM,
            ),
        ]
        env = GuitarHeroEnv(song, dt=0.5)
        env.reset()
        env.time = 1.0
        env._register_hit(env.notes[0])
        env.current_frets[0] = 1
        env._process_sustains()
        env.time = 1.5
        env._process_sustains()

        info = env._info()
        self.assertEqual(info["sustain_required_seconds"], 1.0)
        self.assertEqual(info["sustain_held_seconds"], 1.0)
        self.assertEqual(info["sustain_accuracy"], 1.0)
        self.assertEqual(info["sustain_completion"], 1.0)

    def test_sustain_metrics_reflect_releasing_a_sustain_early(self):
        song = [
            Note(
                time=1.0,
                frets=(True, False, False, False, False),
                durations=(1.0, 0, 0, 0, 0),
                technique=NoteTechnique.STRUM,
            ),
        ]
        env = GuitarHeroEnv(song, dt=0.5)
        env.reset()
        env.time = 1.0
        env._register_hit(env.notes[0])
        env.current_frets[0] = 1
        env._process_sustains()
        env.time = 1.5
        env.current_frets[0] = 0
        env._process_sustains()

        info = env._info()
        self.assertEqual(info["sustain_required_seconds"], 1.0)
        self.assertEqual(info["sustain_held_seconds"], 0.5)
        self.assertEqual(info["sustain_accuracy"], 0.5)
        self.assertEqual(info["sustain_completion"], 0.5)


class TechniqueInputTests(unittest.TestCase):
    def test_first_hopo_can_be_hit_without_an_existing_combo(self):
        song = [
            Note(
                time=1.0,
                frets=(False, True, False, False, False),
                durations=(0, 0, 0, 0, 0),
                technique=NoteTechnique.HOPO,
            ),
        ]
        env = GuitarHeroEnv(song, dt=0.1)
        env.reset()
        env.time = 1.0

        _, reward, _, _, info = env.step([2, 0])

        self.assertEqual(reward, env.hit_reward)
        self.assertEqual(info["notes_hit"], 1)
        self.assertEqual(info["combo"], 1)


class SegmentBoundaryTests(unittest.TestCase):
    def test_segment_starts_do_not_begin_inside_an_existing_sustain(self):
        song = [
            Note(
                time=1.0,
                frets=(True, False, False, False, False),
                durations=(5.0, 0, 0, 0, 0),
                technique=NoteTechnique.STRUM,
            ),
            Note(
                time=2.0,
                frets=(False, True, False, False, False),
                durations=(0, 0, 0, 0, 0),
                technique=NoteTechnique.STRUM,
            ),
        ]
        env = GuitarHeroEnv(song, segment_seconds=0.9)

        env.reset(seed=0)

        self.assertEqual(env.start_time, 1.0)
        self.assertEqual(len(env.notes), 1)
        self.assertEqual(env.notes[0]["time"], 1.0)

    def test_segment_sustain_is_clipped_at_segment_end(self):
        song = [
            Note(
                time=1.0,
                frets=(True, False, False, False, False),
                durations=(5.0, 0, 0, 0, 0),
                technique=NoteTechnique.STRUM,
            ),
        ]
        env = GuitarHeroEnv(song, segment_seconds=1.0)

        env.reset(seed=0)

        self.assertEqual(env.start_time, 1.0)
        self.assertEqual(env.end_time, 2.0)
        self.assertEqual(env.notes[0]["durations"][0], 1.0)


class RenderingTests(unittest.TestCase):
    def test_renderer_outputs_landscape_rgb_observation(self):
        song = [
            Note(
                time=0.5,
                frets=(True, False, False, False, False),
                durations=(0, 0, 0, 0, 0),
                technique=NoteTechnique.STRUM,
            ),
        ]
        env = GuitarHeroEnv(song, dt=0.1)
        observation, _ = env.reset()
        screen = observation["screen"]

        self.assertEqual(screen.shape, (128, 192, 3))
        self.assertEqual(screen.dtype.name, "uint8")
        self.assertTrue(env.observation_space.contains(observation))
        self.assertTrue((screen == (14, 16, 21)).all(axis=2).any())
        self.assertTrue((screen == (30, 220, 70)).all(axis=2).any())


if __name__ == "__main__":
    unittest.main()
