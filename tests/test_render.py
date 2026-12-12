import unittest
import wave
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pretty_midi
from pretty_midi.fluidsynth import DEFAULT_SF2

from mst.render import render


class RenderTests(unittest.TestCase):
    def test_bend_and_volume_apply_only_to_their_track(self):
        midi = pretty_midi.PrettyMIDI()
        bent = pretty_midi.Instrument(80)
        bent.notes.append(pretty_midi.Note(100, 57, 0, 1))
        bent.pitch_bends.append(pretty_midi.PitchBend(8191, 0))
        bent.control_changes.append(pretty_midi.ControlChange(7, 0, 0.5))
        plain = pretty_midi.Instrument(80)
        plain.notes.append(pretty_midi.Note(100, 69, 1.25, 1.75))
        midi.instruments.extend([bent, plain])
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'parts.mid'
            midi.write(str(path))
            wav = render(path, soundfont=files('pretty_midi') / DEFAULT_SF2)
            with wave.open(str(wav), 'rb') as stream:
                rate = stream.getframerate()
                samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2')

        def section(start):
            return samples[int(start * rate):int((start + 0.3) * rate)].astype(float)

        def pitch(audio):
            return np.abs(np.fft.rfft(audio)).argmax() * rate / audio.size

        first, muted, second = section(0.1), section(0.65), section(1.35)
        self.assertAlmostEqual(pitch(first), 247, delta=5)
        self.assertLess(np.std(muted), np.std(first) / 5)
        self.assertGreater(np.std(second), np.std(first) / 5)
        self.assertAlmostEqual(pitch(second), 440, delta=5)
