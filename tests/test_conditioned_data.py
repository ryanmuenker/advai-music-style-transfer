import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pretty_midi
from anticipation.config import MAX_DUR, TIME_RESOLUTION
from anticipation.vocab import DUR_OFFSET, NOTE_OFFSET, TIME_OFFSET

from mst.conditioned_data import CACHE_VERSION, ConditionedDataset, song_events


class ConditionedDataTests(unittest.TestCase):
    def cache(self, notes, starts, songs=1):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "songs.npz"
        events = np.array([(TIME_OFFSET + t * TIME_RESOLUTION, DUR_OFFSET + min(d * TIME_RESOLUTION, MAX_DUR - 1),
                            NOTE_OFFSET + p) for t, d, p in notes], dtype=np.int32)
        ends = np.array([(t + d) * TIME_RESOLUTION for t, d, _ in notes], dtype=np.int32)
        beats = np.arange(301, dtype=np.float32)
        offsets = np.arange(songs + 1)
        np.savez(path, cache_version=CACHE_VERSION, split=["valid"] * songs, events=np.tile(events, (songs, 1)),
                 event_offsets=offsets * len(events), end_ticks=np.tile(ends, songs),
                 beats=np.tile(beats, songs), beat_offsets=offsets * len(beats), win_starts=np.tile(starts, songs),
                 win_offsets=offsets * len(starts), embs=[(song, start) for song in range(songs) for start in starts])
        return path

    def test_cache_preserves_original_note_end_beyond_duration_vocabulary(self):
        with TemporaryDirectory() as tmp:
            midi = pretty_midi.PrettyMIDI()
            track = pretty_midi.Instrument(0)
            track.notes.append(pretty_midi.Note(80, 60, 0, 12))
            track.notes.extend(pretty_midi.Note(80, 70, i / 10, i / 10 + 0.05) for i in range(1, 100))
            midi.instruments.append(track)
            path = Path(tmp) / "held.mid"
            midi.write(str(path))
            events, ends, _ = song_events(path)
        self.assertEqual(events[0, 1], DUR_OFFSET + MAX_DUR - 1)
        self.assertEqual(ends[0], 12 * TIME_RESOLUTION)

    def test_held_note_excludes_window_ten_seconds_after_onset(self):
        path = self.cache([(30, 12, 60)], [0, 160])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            ConditionedDataset(path, "valid", 4, seed=0)[0]

    def test_anticipation_reselects_instead_of_leaking_held_control(self):
        path = self.cache([(30, 12, 60), (39, 1, 128 + 62)], [0, 160])
        ids, _, style = ConditionedDataset(path, "valid", 4, seed=0)[0]
        self.assertEqual(ids[3].item(), NOTE_OFFSET + 128 + 62)
        self.assertEqual(style[1].item(), 0)

    def test_legacy_cache_requires_rebuild(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.npz"
            np.savez(path, split=["train"])
            with self.assertRaisesRegex(ValueError, r"rebuild.*mst\.conditioned_data"):
                ConditionedDataset(path, "train", 4)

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
