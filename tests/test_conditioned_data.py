import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from anticipation.config import TIME_RESOLUTION
from anticipation.vocab import DUR_OFFSET, NOTE_OFFSET, TIME_OFFSET

from mst.conditioned_data import ConditionedDataset


class ConditionedDataTests(unittest.TestCase):
    def cache(self, notes, starts, songs=1):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "songs.npz"
        events = np.array([(TIME_OFFSET + t * TIME_RESOLUTION, DUR_OFFSET + d * TIME_RESOLUTION, NOTE_OFFSET + p)
                           for t, d, p in notes], dtype=np.int32)
        beats = np.arange(301, dtype=np.float32)
        offsets = np.arange(songs + 1)
        np.savez(path, split=["valid"] * songs, events=np.tile(events.ravel(), songs), event_offsets=offsets * events.size,
                 beats=np.tile(beats, songs), beat_offsets=offsets * len(beats), win_starts=np.tile(starts, songs),
                 win_offsets=offsets * len(starts), embs=[(song, start) for song in range(songs) for start in starts])
        return path

    def test_silence_longer_than_clip_still_gives_shifted_targets(self):
        path = self.cache([(0, 1, 60), (250, 1, 62)], [0, 128])
        _, labels, _ = ConditionedDataset(path, "valid", 16, seed=0)[0]
        self.assertIn(labels[3].item(), [NOTE_OFFSET + 60, NOTE_OFFSET + 62])

    def test_style_excludes_real_onset_and_duration_at_token_cutoff(self):
        path = self.cache([(50, 1, 60), (51, 8, 61), (84, 1, 62)], [0, 224])
        ids, _, style = ConditionedDataset(path, "valid", 5, seed=0)[0]
        self.assertEqual(ids[3].item(), NOTE_OFFSET + 60)
        self.assertEqual(style[1].item(), 0)

    def test_reselects_target_when_clip_spans_all_style_windows(self):
        path = self.cache([(15, 1, 60), (39, 1, 62)], [0, 32])
        ids, _, style = ConditionedDataset(path, "valid", 128, seed=0)[0]
        self.assertEqual(ids[3].item(), NOTE_OFFSET + 62)
        self.assertEqual(style[1].item(), 0)

    def test_no_disjoint_passage_is_not_treated_as_correct_style(self):
        path = self.cache([(15, 1, 60)], [0, 32])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            ConditionedDataset(path, "valid", 16, seed=0)[0]
        with self.assertRaisesRegex(ValueError, "at least two songs"):
            ConditionedDataset(path, "valid", 16, shuffle_style=True, seed=0)

    def test_wrong_style_changes_song_but_not_target(self):
        path = self.cache([(15, 1, 60), (39, 1, 62)], [0, 32], songs=2)
        right = ConditionedDataset(path, "valid", 128, seed=0)
        wrong = ConditionedDataset(path, "valid", 128, shuffle_style=True, seed=0)
        for i in range(2):
            target, labels, style = right[i]
            other_target, other_labels, other_style = wrong[i]
            self.assertTrue(target.equal(other_target) and labels.equal(other_labels))
            self.assertEqual((style[0].item(), other_style[0].item()), (i, 1 - i))
