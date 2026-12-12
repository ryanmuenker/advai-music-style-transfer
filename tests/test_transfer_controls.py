from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pretty_midi
import torch
from anticipation.config import MAX_DUR, MAX_PITCH
from anticipation.convert import events_to_compound, midi_to_events
from anticipation.tokenize import extract_instruments
from anticipation.vocab import DUR_OFFSET, NOTE_OFFSET, REST, VOCAB_SIZE
from transformers import GPT2Config, GPT2LMHeadModel

from mst.instruments import DRUMS
from mst.melody import controls_clip, source_clip
from mst.sampling import generate
from mst.transfer import arrange, arrange_layered


@torch.no_grad()
def late_note_model(onset, programs):
    model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=1, n_embd=4, n_positions=64, vocab_size=VOCAB_SIZE))
    model.transformer.ln_f.weight.zero_()
    model.transformer.ln_f.bias.fill_(1)
    logits = model.lm_head.weight.zero_()[:, 0]
    logits[onset] = 100
    logits[DUR_OFFSET - 1] = 50
    logits[DUR_OFFSET] = 200
    logits[DUR_OFFSET + MAX_DUR - 1] = 150
    logits[DUR_OFFSET + 1] = 100
    for program in programs:
        logits[NOTE_OFFSET + MAX_PITCH * program + 40] = 100
    logits[REST] = 50
    return model.eval()


class TransferControlTests(unittest.TestCase):
    def test_source_keeps_active_and_in_clip_performance_events(self):
        pm = pretty_midi.PrettyMIDI()
        lead = pretty_midi.Instrument(0)
        lead.notes.append(pretty_midi.Note(90, 60, 0, 4))
        lead.pitch_bends = [pretty_midi.PitchBend(p, t) for p, t in [(20, 0), (300, .5), (-64, 2), (0, 3)]]
        lead.control_changes = [pretty_midi.ControlChange(*cc) for cc in
                                [(64, 0, 0), (7, 40, .25), (64, 127, .5), (7, 90, 1), (64, 0, 2.5), (7, 0, 3)]]
        pm.instruments.append(lead)
        raw = BytesIO()
        source_clip(pm, 1, 2).write(raw)
        raw.seek(0)
        part, = pretty_midi.PrettyMIDI(raw).instruments
        self.assertEqual([(b.pitch, b.time) for b in part.pitch_bends], [(300, 0), (-64, 1)])
        self.assertCountEqual([(c.number, c.value, c.time) for c in part.control_changes],
                              [(7, 90, 0), (64, 127, 0), (64, 0, 1.5)])
        self.assertEqual(lead.control_changes[2].time, .5)
        self.assertEqual(lead.pitch_bends[2].time, 2)

    def test_controls_survive_single_layered_and_resumed_arrangements(self):
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            path, state = Path(tmp) / 'controls.mid', Path(tmp) / 'layers.pt'
            lead, bass = pretty_midi.Instrument(29, name='melody'), pretty_midi.Instrument(34, name='bass')
            lead.notes.append(pretty_midi.Note(116, 67, 0, 12))
            bass.notes.append(pretty_midi.Note(41, 36, .125, 11.5))
            controls_clip([lead, bass]).write(path)
            model = late_note_model(1199, [0, DRUMS])
            args = (model, path, 12, [29, 34])
            layers = [DRUMS, 0]

            def stop_after_drums(fraction, program):
                if program == 0:
                    raise InterruptedError

            def check(result, programs):
                raw = BytesIO()
                result.save(file=raw)
                raw.seek(0)
                parts = pretty_midi.PrettyMIDI(raw).instruments
                notes = [(DRUMS if i.is_drum else i.program, n.pitch, round(n.start, 5), round(n.end, 5))
                         for i in parts for n in i.notes]
                self.assertCountEqual(notes, [(29, 67, 0, 12), (34, 36, .125, 11.5)] +
                                      [(p, 40, 11.99, 12) for p in programs])
                self.assertCountEqual([(i.program, n.velocity) for i in parts if i.program in (29, 34)
                                       for n in i.notes], [(29, 116), (34, 41)])

            check(arrange(*args, [0]), [0])
            check(arrange_layered(*args, layers), layers)
            with self.assertRaises(InterruptedError):
                arrange_layered(*args, layers, checkpoint=state, progress=stop_after_drums)
            check(arrange_layered(*args, layers, checkpoint=state), layers)
            check(arrange_layered(*args, layers, checkpoint=state), layers)
            _, controls = extract_instruments(midi_to_events(str(path)), [29, 34])
            torch.save(dict(settings=(controls, 12, layers, .95, torch.initial_seed())), state)
            with self.assertRaisesRegex(ValueError, 'Different generation settings'):
                arrange_layered(*args, layers, checkpoint=state)

    def test_duration_draw_includes_last_real_amt_duration(self):
        with torch.random.fork_rng(devices=[]):
            model = late_note_model(0, [0])
            tokens = generate(model, [], 9.99, [0], .95)
            self.assertEqual(events_to_compound(tokens)[:4], [0, 999, 40, 0])
