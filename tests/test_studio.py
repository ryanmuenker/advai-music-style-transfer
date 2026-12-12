import io
import json
import unittest
from collections import deque
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pretty_midi
import torch
from test_transfer_controls import late_note_model
from werkzeug.exceptions import BadRequest

from mst import studio
from mst.instruments import DRUMS
from mst.melody import song_tempo


def upload(*tracks, tempo=120):
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    midi.instruments.extend(tracks)
    data = io.BytesIO()
    midi.write(data)
    data.seek(0)
    return data, 'clip.mid'


def melody(start=0, end=4):
    lead = pretty_midi.Instrument(0, name='melody')
    lead.notes.append(pretty_midi.Note(90, 72, start, end))
    return lead


def rhythm(program, start=0):
    part = pretty_midi.Instrument(0 if program == DRUMS else program, is_drum=program == DRUMS)
    part.notes = [pretty_midi.Note(80, 36, start + i / 2, start + i / 2 + 0.25) for i in range(8)]
    return part


class StudioTests(unittest.TestCase):
    @unittest.skipUnless(studio.SOUNDFONT.is_file(), 'requires local studio soundfont')
    def test_downloads_keep_source_tempo_in_preset_and_layered_modes(self):
        task = Future()
        with torch.random.fork_rng(devices=[]):
            task.set_result(late_note_model(5, [30]))
        client = studio.app.test_client()
        directory = TemporaryDirectory()
        with directory, patch.object(studio, 'media', directory), patch.object(studio, 'model', task), \
                patch.object(studio, 'clips', deque()):
            for route, reference in (('preview', False), ('generate', False), ('generate', True)):
                data = {'bars': '2', 'source': upload(melody(end=16 / 3), tempo=90), 'genre': 'rock'}
                if reference:
                    data['reference'] = upload(rhythm(30))
                response = client.post('/api/' + route, headers={'X-Studio': '1'}, data=data)
                if route == 'preview':
                    clip = response.get_json()
                else:
                    clip = json.loads(response.data.splitlines()[-1])['clip']
                with client.get(clip['url'] + '.mid') as download:
                    pm = pretty_midi.PrettyMIDI(io.BytesIO(download.data))
                self.assertAlmostEqual(song_tempo(pm), 90, places=3)
                self.assertAlmostEqual(pm.get_end_time() * song_tempo(pm) / 60, 8)
                self.assertEqual([part.program for part in pm.instruments], [0] if route == 'preview' else [29, 30])

    def test_slow_song_limit_applies_to_available_excerpt(self):
        for start, onset in ((0, 0), (48, 49)):
            data = {'bars': '8', 'source': upload(melody(onset, start + 10), tempo=50)}
            with studio.app.test_request_context('/api/preview', method='POST', data=data):
                _, _, offset, length = studio._source()
                self.assertAlmostEqual(offset, start)
                self.assertAlmostEqual(length, 10, places=2)
        data = {'bars': '8', 'source': upload(melody(end=40), tempo=50)}
        with studio.app.test_request_context('/api/preview', method='POST', data=data):
            with self.assertRaisesRegex(BadRequest, '36 seconds'):
                studio._source()

    def test_missing_soundfont_leaves_no_preview_files(self):
        directory = Path(studio.media.name)
        before = set(directory.iterdir())
        render = partial(studio.render, soundfont=directory / 'missing.sf2')
        data = {'bars': '2', 'source': upload(melody())}
        with studio.app.test_request_context('/api/preview', method='POST', data=data):
            with patch.object(studio, 'render', render), self.assertRaisesRegex(OSError, 'soundfont'):
                studio._preview()
        self.assertEqual(set(directory.iterdir()), before)

    def test_interrupted_publication_cleans_partial_wav_and_midi(self):
        directory = Path(studio.media.name)
        before = set(directory.iterdir())

        def interrupted(path, wav):
            wav.write_bytes(b'RIFF')
            raise OSError('disk full')

        data = {'bars': '2', 'source': upload(melody())}
        with studio.app.test_request_context('/api/preview', method='POST', data=data):
            with patch.object(studio, 'render', interrupted), self.assertRaisesRegex(OSError, 'disk full'):
                studio._preview()
        self.assertEqual(set(directory.iterdir()), before)

    def test_only_populated_controls_exclude_reference_and_preset_bass(self):
        def instruments(source, *reference):
            data = {'bars': '2', 'genre': 'jazz', 'source': upload(*source)}
            if reference:
                data['reference'] = upload(*reference)
            with studio.app.test_request_context('/api/generate', method='POST', data=data):
                return studio._settings()[3]

        bass, drums = rhythm(33), rhythm(DRUMS)
        for source in ([melody()], [melody(), rhythm(32, start=5)]):
            self.assertEqual(instruments(source, bass), [33])
            self.assertEqual(instruments(source, drums, bass), [DRUMS, 33])
            self.assertIn(32, instruments(source))
        source = [melody(), rhythm(32)]
        self.assertEqual(instruments(source, drums, bass), [DRUMS])
        self.assertNotIn(32, instruments(source))
