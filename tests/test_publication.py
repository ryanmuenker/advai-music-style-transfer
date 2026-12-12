import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pretty_midi

from mst.benchmark import digest, plan_pairs, provenance, reusable, write_json
from mst.evaluate_transfer import genre_of, prepare, retime
from mst.g2g_api import to_midi, to_sequence
from mst.instruments import GENRES
from mst.metrics import chroma_similarity
from mst.vendor.music_pb2 import NoteSequence


def excerpt():
    pm = pretty_midi.PrettyMIDI()
    part = pretty_midi.Instrument(40, name='melody')
    part.notes = [pretty_midi.Note(90, 72, i, i + 0.04) for i in range(4)]
    pm.instruments.append(part)
    return pm


class PublicationTests(unittest.TestCase):
    def test_bad_reference_does_not_poison_next_attempt(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            song = root / 'song.mid'
            ref = root / 'XMIDI_happy_funk_example.midi'
            excerpt().write(str(song))
            ref.write_bytes(b'bad reference')
            genres = {str(ref): genre_of(ref, 'jazz')}
            args = ([str(song)], [str(ref)], root / 'out', 2, genres, False)
            pair, inputs = next(iter(plan_pairs(*args).items()))
            with self.assertRaises((OSError, EOFError, ValueError)):
                prepare(pair, inputs)
            self.assertFalse(pair.exists())
            excerpt().write(str(ref))
            meta = prepare(pair, plan_pairs(*args)[pair])
            self.assertEqual(meta['genre'], 'jazz')
            self.assertEqual(meta['control_programs'], [GENRES['jazz']['lead']])
            self.assertEqual(plan_pairs(*args)[pair], meta)

    def test_recover_before_or_after_midi_rename(self):
        for renamed in (False, True):
            with self.subTest(renamed=renamed), TemporaryDirectory() as tmp:
                path = Path(tmp) / 'layered.mid'
                stage = path.with_suffix('.pending.mid')
                excerpt().write(str(stage))
                settings = {'seed': 7, 'sampler': 'bounded-v3'}
                pending = path.with_suffix('.pending.json')
                write_json(pending, dict(settings, midi_sha256=digest(stage)))
                if renamed:
                    stage.replace(path)
                self.assertTrue(reusable(path, settings))
                self.assertEqual(provenance(path)['seed'], 7)
                self.assertFalse(pending.exists())
                self.assertEqual(len(pretty_midi.PrettyMIDI(str(path)).instruments[0].notes), 4)

    def test_pending_record_cannot_label_other_music(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'layered.mid'
            excerpt().write(str(path))
            write_json(path.with_suffix('.pending.json'), {'seed': 7, 'midi_sha256': 'wrong'})
            with self.assertRaisesRegex(ValueError, 'does not match'):
                reusable(path, {'seed': 7})
            self.assertFalse(path.with_suffix('.generation.json').exists())

    def test_concurrent_json_writes_publish_one_complete_document(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'results.json'
            rows = [{'id': i, 'notes': [i] * 500} for i in range(20)]
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(lambda row: write_json(path, row), rows))
            self.assertIn(json.loads(path.read_text()), rows)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_subframe_notes_count_and_do_not_spill_past_boundaries(self):
        notes = excerpt().instruments[0].notes
        self.assertAlmostEqual(chroma_similarity(notes, notes), 1)
        self.assertEqual(chroma_similarity(notes, [pretty_midi.Note(90, 73, 0, 0.04)]), 0)
        left = [pretty_midi.Note(90, 72, 0, 1 / 12)]
        right = [pretty_midi.Note(90, 72, 1 / 12, 2 / 12)]
        self.assertEqual(chroma_similarity(left, right, window=1, stride=1), 0)

    def test_one_tick_control_survives_slow_tempo_export(self):
        pm = excerpt()
        pm.instruments[0].notes = [pretty_midi.Note(48, 72, 100 / 440, 101 / 440)]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'published.mid'
            retime(pm, 80).write(str(path))
            result = pretty_midi.PrettyMIDI(path)
            self.assertAlmostEqual(result.get_tempo_changes()[1][0], 80)
            note, = result.instruments[0].notes
            self.assertEqual((note.velocity, note.pitch), (48, 72))
            self.assertAlmostEqual(note.start, 100 / 440)
            self.assertAlmostEqual(note.end, 101 / 440)

    def test_service_timestamps_are_limited_in_beats_before_rescaling(self):
        seq = to_sequence(excerpt())
        seq.tempos[0].qpm = 60
        self.assertAlmostEqual(to_midi(seq, bars=1).get_end_time(), 3.04)
        seq.tempos[0].qpm = 120
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            to_midi(seq, bars=1)
        seq.notes[-1].end_time = 1e12
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            to_midi(seq, bars=8)

    def test_service_response_must_be_playable(self):
        with self.assertRaises(ValueError):
            to_midi(NoteSequence.FromString(b''))
        seq = to_sequence(excerpt())
        self.assertEqual(len(to_midi(seq).instruments[0].notes), 4)
        for attr, value in [('pitch', 128), ('program', -1), ('velocity', 128), ('start_time', -1),
                            ('end_time', 0), ('end_time', float('nan'))]:
            with self.subTest(attr=attr):
                bad = to_sequence(excerpt())
                setattr(bad.notes[0], attr, value)
                with self.assertRaises(ValueError):
                    to_midi(bad)
        for qpm in (0, -1, float('inf'), float('nan')):
            seq.tempos[0].qpm = qpm
            with self.assertRaises(ValueError):
                to_midi(seq)
