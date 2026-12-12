import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pretty_midi
from anticipation.config import MAX_DUR, TIME_RESOLUTION
from anticipation.vocab import DUR_OFFSET, NOTE_OFFSET, TIME_OFFSET

from mst.conditioned_data import CACHE_VERSION, ConditionedDataset, build, cache_matches, embed_windows, song_events
from mst.encoder import StyleEncoder, save
from mst.rolls import song_notes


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

    def test_active_windows_include_sustains_but_exclude_silent_boundaries(self):
        notes = np.array([(160, 224, 60, 2), (384, 512, 64, 2)], dtype=np.int32)
        starts, peaks = embed_windows(lambda x: x.amax(dim=(1, 2, 3)), notes, "cpu", batch=3)
        np.testing.assert_array_equal(starts, [64, 96, 128, 160, 192, 288, 320, 352, 384])
        np.testing.assert_array_equal(peaks, [1, 1, 1, 1, 0.5, 1, 1, 1, 1])

    def test_cache_skips_songs_without_disjoint_activity_and_tracks_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rolls, encoder, data = root / "rolls.npz", root / "encoder.pt", root / "data.npz"
            names = ["ending.mid", "held.mid"]
            notes = []
            for name in names:
                midi = pretty_midi.PrettyMIDI()
                track = pretty_midi.Instrument(0)
                track.notes.extend(pretty_midi.Note(80, 60 + i % 12, 39 + i / 100, 39 + (i + 1) / 100)
                                   for i in range(100))
                if name == "held.mid":
                    track.notes.append(pretty_midi.Note(80, 50, 20, 40))
                midi.instruments.append(track)
                midi.write(str(root / name))
                notes.append(song_notes(midi))
            np.savez(rolls, notes=np.concatenate(notes), offsets=[0, len(notes[0]), sum(map(len, notes))],
                     genre=[0, 0], name=names, split=["test", "valid"])
            save(StyleEncoder(width=1, style_dim=4), encoder)
            build(rolls, root, encoder, data)
            self.assertTrue(cache_matches(data, rolls, encoder))
            self.assertFalse(cache_matches(data, rolls, encoder, split="valid"))
            ds = ConditionedDataset(data, "valid", 16, seed=0)
            np.testing.assert_array_equal(ds.d["name"], ["held.mid"])
            np.testing.assert_array_equal(ds.d["win_starts"], [64, 96, 128, 160, 192])
            self.assertGreaterEqual(ds[0][1][3].item(), NOTE_OFFSET + 60)
            with self.assertRaisesRegex(ValueError, "disjoint"):
                build(rolls, root, encoder, data, split="test")
            self.assertTrue(cache_matches(data, rolls, encoder))
            saved = encoder.read_bytes()
            encoder.write_bytes(saved[:-1] + bytes([saved[-1] ^ 1]))
            self.assertFalse(cache_matches(data, rolls, encoder))
            encoder.write_bytes(saved)
            with rolls.open("ab") as stream:
                stream.write(b"changed")
            self.assertFalse(cache_matches(data, rolls, encoder))

    def test_unusable_cache_is_not_reused(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.npz"
            source = Path(tmp) / "input"
            source.write_bytes(b"input")
            self.assertFalse(cache_matches(path, source, source))
            np.savez(path, cache_version=CACHE_VERSION)
            self.assertFalse(cache_matches(path, source, source))
            path.write_bytes(b"PK\x03\x04")
            self.assertFalse(cache_matches(path, source, source))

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
