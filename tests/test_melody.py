import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import pretty_midi

from mst.g2g import merge, prepare, write_midi
from mst.melody import clip_part, controls_clip, find_bass, find_melody, source_clip


def instrument(program, *notes, is_drum=False):
    part = pretty_midi.Instrument(program, is_drum=is_drum)
    part.notes = [pretty_midi.Note(90, *note) for note in notes]
    return part


class MelodyTests(unittest.TestCase):
    def test_prepare_protects_song_and_reference_before_writing(self):
        for name, reference in (("source.mid", False), ("content.mid", True), ("style.mid", True),
                                ("controls.mid", False), ("pair.json", True), ("alias.mid", True)):
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                d = Path(tmp)
                pm = pretty_midi.PrettyMIDI()
                pm.instruments = [instrument(0, (73, 0, 10))]
                pm.write(str(d / name))
                pm.write(str(d / "other.mid"))
                if name == "alias.mid":
                    (d / "style.mid").symlink_to(d / name)
                song, ref = (d / "other.mid", d / name) if reference else (d / name, d / "other.mid")
                before = {p.name: p.read_bytes() for p in d.iterdir()}
                with self.assertRaisesRegex(ValueError, "overwrite"):
                    prepare(SimpleNamespace(song=str(song), reference=str(ref), out=d, melody_track=None,
                                            start=0, ref_start=0, bars=1))
                self.assertEqual({p.name: p.read_bytes() for p in d.iterdir()}, before)

    def test_merge_uses_original_track_index_and_isolated_accompaniment(self):
        pm = pretty_midi.PrettyMIDI()
        pm.instruments = [instrument(0, (51, 0, 1)), instrument(1, (60, 0, 4)), instrument(2, (76, 0, 4))]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            find_melody(pm, "")
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            song = str(d / "song.mid")
            pm.write(song)
            prepare(SimpleNamespace(song=song, reference=song, out=d, melody_track="2", start=1, ref_start=1, bars=1))
            (d / "g2g_raw.mid").write_bytes((d / "content.mid").read_bytes())
            Path(song).unlink()
            merge(SimpleNamespace(pair_dir=d, genre=None))
            output = pretty_midi.PrettyMIDI(str(d / "g2g.mid"))
            self.assertEqual([(i.program, n.pitch) for i in output.instruments for n in i.notes], [(1, 60), (2, 76)])
            scores = json.loads((d / "g2g_metrics.json").read_text())
            self.assertAlmostEqual(scores["harmony_generated"], 1)
            self.assertAlmostEqual(scores["content"], 1)

    def test_held_notes_survive_both_clip_paths_without_touching_neighbors(self):
        pm = pretty_midi.PrettyMIDI()
        part = instrument(0, (48, 0, 1), (64, 0, 4), (67, 2, 4), (69, 3, 5))
        pm.instruments = [part, instrument(0, (35, 0, 2), is_drum=True)]
        controls = controls_clip([clip_part(part.notes, 1, 2, 40, "melody")])
        source = source_clip(pm, 1, 2)
        for clip in (controls, source):
            notes = clip.instruments[0].notes
            self.assertEqual([(n.pitch, n.start, n.end) for n in notes], [(64, 0, 2), (67, 1, 2)])
        self.assertTrue(source.instruments[1].is_drum)
        self.assertEqual(source.instruments[1].notes[0].end, 1)

    def test_fallback_bass_can_be_written_without_changing_intervals(self):
        pm = pretty_midi.PrettyMIDI()
        melody = instrument(40, (72, 0, 3))
        for pitches, expected in [([5, 80, 85], [5, 80, 85]), ([72, 76, 79], [48, 52, 55])]:
            accompaniment = instrument(1, *((pitch, i, i + 1) for i, pitch in enumerate(pitches)))
            pm.instruments = [melody, accompaniment]
            self.assertEqual([n.pitch for n in find_bass(pm, melody)], expected)
            self.assertEqual([n.pitch for n in accompaniment.notes], pitches)

    def test_failed_midi_publication_preserves_previous_file(self):
        pm = pretty_midi.PrettyMIDI()
        pm.instruments = [instrument(0, (60, 0, 1))]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "g2g.mid"
            write_midi(pm, path)
            pm.instruments[0].notes[0].pitch = -1
            with self.assertRaises(ValueError):
                write_midi(pm, path)
            self.assertEqual(pretty_midi.PrettyMIDI(str(path)).instruments[0].notes[0].pitch, 60)
            self.assertEqual(list(path.parent.iterdir()), [path])
