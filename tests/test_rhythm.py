import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import mido
import pretty_midi

from mst.benchmark import digest
from mst.rhythm import compare, evaluate, match, profile


def clip(*parts, tempo=120):
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    for program, drums, steps in parts:
        inst = pretty_midi.Instrument(program, is_drum=drums)
        for i, step in enumerate(steps):
            start = step * 15 / tempo
            inst.notes.append(pretty_midi.Note(90, 40 + i, start, start + 0.1))
        pm.instruments.append(inst)
    return pm


class RhythmTests(unittest.TestCase):
    def test_chords_programs_controls_and_tails(self):
        pm = clip((40, False, [1, 2]), (33, False, [3]), (11, False, [0, 0, 4, 16, 20]),
                  (12, False, [0, 4.1]), (40, True, [6, 6]), tempo=60)
        output = profile(pm, 1, [40, 33])
        target = profile(clip((40, False, [0, 4]), (0, True, [6]), tempo=150), 1)
        metrics = compare(output, target)
        self.assertEqual(metrics['density'], 3)
        self.assertAlmostEqual(metrics['offbeat'], 1 / 3)
        for key in ('onset_cosine', 'drum_cosine', 'ioi_cosine'):
            self.assertEqual(metrics[key], 1)

    def test_tempo_change_and_unfolded_intervals(self):
        midi = mido.MidiFile(ticks_per_beat=480)
        track = midi.add_track()
        for i in range(5):
            if i == 2:
                track.append(mido.MetaMessage('set_tempo', tempo=1000000))
            track.append(mido.Message('note_on', note=50))
            track.append(mido.Message('note_off', note=50, time=480))
        output = profile(pretty_midi.PrettyMIDI(mido_object=midi), 2)
        target = profile(clip((3, False, [0, 4, 8, 12, 16])), 2)
        self.assertEqual(compare(output, target)['onset_cosine'], 1)
        self.assertEqual(output.ioi[4], 4)
        shifted = profile(clip((3, False, [0, 4, 8, 16, 28])), 2)
        self.assertEqual(compare(output, shifted)['onset_cosine'], 1)
        self.assertLess(compare(output, shifted)['ioi_cosine'], 1)

    def test_missing_support_and_uninformative_output(self):
        empty = profile(clip(), 1)
        single = profile(clip((8, False, [0])), 1)
        drums = profile(clip((0, True, [0, 2])), 1)
        refs = {'empty': empty, 'single': single, 'drums': drums}
        silent = match(empty, refs, 'drums')
        self.assertEqual(silent['density_error'], 2)
        self.assertIsNone(silent['offbeat_error'])
        self.assertEqual(silent['drum_cosine'], 0)
        self.assertIsNone(silent['drum_cosine_both'])
        self.assertIsNone(silent['drum_retrieval'])
        self.assertIsNone(silent['ioi_cosine_wrong'])
        self.assertEqual(silent['onset_retrieval'], 0.5)
        self.assertIsNone(compare(drums, empty)['onset_cosine'])
        self.assertIsNone(compare(drums, single)['ioi_cosine'])
        self.assertIsNone(compare(drums, single)['drum_cosine'])

    def test_rank_splits_only_the_best_ties(self):
        own = profile(clip((0, True, [0, 4])), 1)
        other = profile(clip((1, True, [1])), 1)
        refs = {'a': own, 'b': other, 'c': own}
        result = match(own, refs, 'c')
        self.assertEqual(result['onset_cosine_wrong'], 0.5)
        self.assertEqual(result['drum_retrieval'], 0.5)
        self.assertEqual(result['density_retrieval'], 0.5)
        self.assertEqual(result['offbeat_retrieval'], 0.5)
        self.assertEqual(match(other, refs, 'c')['onset_retrieval'], 0)

    def test_manifest_controls_denominators_and_changed_files(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        inputs, rows = {}, []
        for pair, drums in [('a', True), ('b', False)]:
            folder = root / pair
            folder.mkdir()
            style = folder / 'style.mid'
            clip((1, drums, [1]), tempo=90).write(str(style))
            inputs[pair] = dict(reference=pair, genre='rock', bars=1, tempo=60, lead=29, control_programs=[29, 34],
                                clips={'style': digest(style)})
            for system in ('amt_palette', 'g2g'):
                path = folder / f'{system}.mid'
                clip((29, False, [0]), (34, False, [2])).write(str(path))
                rows.append(dict(pair=pair, system=system, generation={'midi_sha256': digest(path)}))
        transfer = dict(inputs=inputs, rows=rows, references=['a', 'b'], summary={'amt_palette': {'n': 2}, 'g2g': {'n': 2}})
        result = evaluate(root, transfer)
        g2g = next(r for r in result['rows'] if r['system'] == 'g2g')
        target = result['references'][g2g['reference']]
        self.assertEqual(g2g['histograms']['onset'][1], 1)
        self.assertEqual(g2g['histograms']['onset'], target['histograms']['onset'])
        self.assertEqual(target['histograms']['drum'][1], 1)
        self.assertEqual(sum(g2g['histograms']['drum']), 0)
        summary = result['summary']
        self.assertEqual(summary['g2g']['density'], 1)
        self.assertEqual(summary['g2g']['onset_cosine'], 1)
        amt = summary['amt_palette']
        self.assertEqual(amt['density'], 0)
        self.assertEqual(amt['support']['offbeat'], 0)
        self.assertIsNone(amt['offbeat'])
        self.assertEqual(amt['support']['drum_cosine'], 1)
        self.assertEqual(amt['drum_cosine'], 0)
        self.assertEqual(amt['support']['drum_cosine_both'], 0)
        for path in (root / 'a' / 'g2g.mid', root / 'b' / 'style.mid'):
            data = path.read_bytes()
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'does not match'):
                evaluate(root, transfer)
            path.write_bytes(data)
