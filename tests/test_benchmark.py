import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pretty_midi

from mst.benchmark import plan_pairs, provenance, publish, reusable
from mst.encoder_data import _window_starts
from mst.evaluate_encoder import _stratified_indices
from mst.evaluate_transfer import genre_of, prepare, profile
from mst.rolls import BAR, WINDOW, window


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.song = self.root / 'song.mid'
        self.ref = self.root / 'reference.mid'
        pm = pretty_midi.PrettyMIDI()
        lead = pretty_midi.Instrument(40, name='melody')
        lead.notes.append(pretty_midi.Note(90, 72, 0, 0.4))
        pm.instruments.append(lead)
        pm.write(str(self.song))
        pm.write(str(self.ref))

    def plan(self, bars=1, other=None):
        sources = [str(self.song)]
        if other:
            sources.append(str(other))
        ref = str(self.ref)
        return plan_pairs(sources, [ref], self.root / 'out', bars, {ref: genre_of(ref, 'jazz')}, False)

    def test_colliding_stems_fail_before_writing(self):
        other = self.root / 'another' / self.song.name
        other.parent.mkdir()
        other.write_bytes(self.song.read_bytes())
        with self.assertRaisesRegex(ValueError, 'Duplicate pair'):
            self.plan(other=other)
        self.assertFalse((self.root / 'out').exists())

    def test_rejects_stale_lengths_sources_and_prepared_clips(self):
        folder, info = next(iter(self.plan().items()))
        prepare(folder, info)
        with self.assertRaisesRegex(ValueError, 'bars'):
            self.plan(bars=2)
        original = self.song.read_bytes()
        self.song.write_bytes(b'changed source')
        with self.assertRaisesRegex(ValueError, 'song_sha256'):
            self.plan()
        self.song.write_bytes(original)
        (folder / 'content.mid').write_bytes(original)
        with self.assertRaisesRegex(ValueError, 'prepared clips'):
            self.plan()

    def test_legacy_and_changed_outputs_cannot_inherit_new_settings(self):
        settings = {'seed': 7, 'top_p': 0.8, 'sampler': 'bounded-v2'}
        self.assertEqual(provenance(self.song)['sampler'], 'unknown')
        with self.assertRaisesRegex(ValueError, 'unknown'):
            reusable(self.song, settings)
        publish(self.song, settings, lambda stage: stage.write_bytes(self.ref.read_bytes()))
        with self.assertRaisesRegex(ValueError, 'different'):
            reusable(self.song, dict(settings, seed=0))
        self.song.write_bytes(b'changed result')
        with self.assertRaisesRegex(ValueError, 'does not match'):
            provenance(self.song)

    def test_short_clip_and_silence_after_removing_the_lead(self):
        _, _, clip = profile(self.song)
        self.assertEqual(clip[4, 72, 0], 1)
        _, active, silent = profile(self.song, exclude_program=40)
        self.assertFalse(active)
        self.assertFalse(silent.any())

    def test_disjoint_pairs_and_held_notes(self):
        notes = np.array([[0, 100, 54, 2], [104, 18 * BAR, 60, 2]])
        for rng in (None, np.random.default_rng(42)):
            a, b = _window_starts(notes, 2, rng)
            self.assertGreaterEqual((b - a) * BAR, WINDOW)
            self.assertLessEqual(b * BAR + WINDOW, 18 * BAR)
        roll = window(notes, 80)
        np.testing.assert_array_equal(roll[2, 54, :20], 0.5)
        self.assertEqual(roll[2, 54, 20], 0)

    def test_genre_groups_do_not_collapse_to_first_class(self):
        genres = np.repeat(np.arange(6), 4000)
        probe = _stratified_indices(genres, 2000)
        self.assertEqual(len(set(probe)), 2000)
        self.assertTrue(np.all(np.bincount(genres[probe], minlength=6) >= 333))
