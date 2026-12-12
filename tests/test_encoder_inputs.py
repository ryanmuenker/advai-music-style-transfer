import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pretty_midi
import torch
from anticipation.vocab import NOTE_OFFSET, REST

from mst.encoder import StyleEncoder, reference_style
from mst.evaluate_encoder import style_map
from mst.rolls import window


class EncoderInputTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write_piano(self, path, pitches, duration):
        pm = pretty_midi.PrettyMIDI(initial_tempo=120)
        piano = pretty_midi.Instrument(0)
        piano.notes = [pretty_midi.Note(80, pitch, i * duration, (i + 1) * duration)
                       for i, pitch in enumerate(pitches)]
        pm.instruments.append(piano)
        path.parent.mkdir(parents=True, exist_ok=True)
        pm.write(str(path))

    def test_one_bar_reference_matches_padded_roll(self):
        path = self.root / 'one_bar.mid'
        pitches = [60, 62, 64, 65]
        self.write_piano(path, pitches, 0.5)
        notes = np.array([(4 * i, 4 * (i + 1), pitch, 2) for i, pitch in enumerate(pitches)])
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(0)
            encoder = StyleEncoder(width=2).eval()
            expected = encoder(torch.from_numpy(window(notes, 0))[None])[0]
            torch.testing.assert_close(reference_style(path, encoder, 'cpu'), expected)
            self.write_piano(path, [], 0.5)
            with self.assertRaisesRegex(ValueError, 'no beat grid or notes'):
                reference_style(path, encoder, 'cpu')

    def test_map_for_fifteen_songs_and_singleton(self):
        path = self.root / 'map.png'
        x = np.random.default_rng(0).normal(size=(30, 8))
        genres = np.repeat(np.arange(15) % 3, 2)
        style_map(x[:1], genres[:1], path)
        self.assertFalse(path.exists())
        style_map(x, genres, path)
        self.assertTrue(path.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))

    def test_colliding_stems_keep_their_own_pitches_in_each_split(self):
        from mst.finetune import TokenFile

        source = self.root / 'source'
        out = self.root / 'tokens'
        name = 'XMIDI_happy_rock_10.mid'
        self.write_piano(source / name, [60] * 128, 0.125)
        self.write_piano(source / 'nested' / name, [64] * 128, 0.125)
        self.write_piano(source / (name + 'i'), [67] * 128, 0.125)
        subprocess.run([sys.executable, '-m', 'mst.tokenize_genre', str(source), '--genre', 'rock',
                        '--out', str(out)], check=True, cwd=Path(__file__).resolve().parents[1])
        for split, expected in [('train', {60, 64}), ('valid', {67})]:
            dataset = TokenFile(out / 'rock' / f'{split}.txt')
            pitches = {token - NOTE_OFFSET for row in dataset for token in row['input_ids'][3::3].tolist()
                       if NOTE_OFFSET <= token < REST}
            self.assertEqual(pitches, expected)
