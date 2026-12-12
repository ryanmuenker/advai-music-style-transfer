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
from mst.encoder_data import MIN_STEPS, PairDataset
from mst.evaluate_encoder import evaluate, style_map
from mst.rolls import window
from mst.tokenize_genre import _genre_subset
from mst.train_encoder import _ContrastiveBatches, _schedule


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

    def rolls(self, train_genres):
        genres = [*train_genres, 0, 1]
        path = self.root / 'rolls.npz'
        notes = [(0, MIN_STEPS, 60, genre) for genre in genres]
        np.savez(path, notes=notes, offsets=np.arange(len(genres) + 1), genre=genres,
                 split=['train'] * len(train_genres) + ['valid', 'valid'], name=np.arange(len(genres)).astype(str))
        return path

    def test_only_singleton_remainders_are_dropped(self):
        for count, sizes in [(2, [2]), (5, [4]), (6, [4, 2])]:
            with self.subTest(count=count):
                ds = PairDataset(self.rolls([0] * count))
                batches = _ContrastiveBatches(ds, 4, 'song')
                sampled = list(batches)
                self.assertEqual(len(batches), len(sizes))
                self.assertEqual([len(batch) for batch in sampled], sizes)
                self.assertEqual(len({i for batch in sampled for i in batch}), sum(sizes))

    def test_training_requires_negatives(self):
        for count, batch in [(0, 4), (1, 4), (4, 1)]:
            with self.assertRaisesRegex(ValueError, 'at least two training songs'):
                _ContrastiveBatches(PairDataset(self.rolls([0] * count)), batch, 'song')
        with self.assertRaisesRegex(ValueError, 'at least two training genres'):
            _ContrastiveBatches(PairDataset(self.rolls([0, 0])), 2, 'genre')
        ds = PairDataset(self.rolls([0] * 7 + [1]))
        batches = list(_ContrastiveBatches(ds, 3, 'genre'))
        self.assertEqual([len(batch) for batch in batches], [3, 3, 2])
        for batch in batches:
            self.assertEqual(set(ds.store.genre[batch]), {0, 1})

    def test_short_and_ten_update_schedules(self):
        for steps in (1, 3, 4, 10):
            with self.subTest(steps=steps):
                weight = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
                opt = torch.optim.AdamW([weight], lr=1e-3)
                sched = _schedule(opt, 1e-3, steps)
                for _ in range(steps):
                    before = weight.item()
                    opt.zero_grad()
                    weight.square().backward()
                    opt.step()
                    sched.step()
                    self.assertLess(weight.item(), before)
                self.assertEqual(sched.last_epoch, steps)

    def test_probe_eligibility_depends_on_training_genres(self):
        channels = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
        single = evaluate(channels, self.rolls([0, 0]), 'cpu')
        self.assertEqual(single, {'same_song_retrieval': 1.0})
        mixed = evaluate(channels, self.rolls([0, 0, 0, 1]), 'cpu', max_train_songs=2)
        self.assertEqual(mixed['linear_probe'], 1.0)
        self.assertEqual(mixed['same_song_retrieval'], 1.0)

    def test_max_files_is_independent_of_discovery_order_and_root(self):
        names = [Path(f'set{i % 3}/XMIDI_happy_rock_{i}.mid') for i in range(12)]
        names.append(Path('XMIDI_happy_pop_1.mid'))
        first, second = self.root / 'first', self.root / 'second'
        a = _genre_subset((first / name for name in names), first, 'rock', 5)
        b = _genre_subset((second / name for name in reversed(names)), second, 'rock', 5)
        self.assertEqual([p.relative_to(first) for p in a], [p.relative_to(second) for p in b])
        self.assertEqual(len(set(a)), 5)
        self.assertTrue(all('rock' in p.name for p in a))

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
