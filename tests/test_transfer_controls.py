from contextlib import redirect_stderr
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mido
import pretty_midi
import torch
from anticipation.config import MAX_DUR, MAX_PITCH
from anticipation.convert import events_to_compound, midi_to_events
from anticipation.tokenize import extract_instruments
from anticipation.vocab import ANOTE_OFFSET, AUTOREGRESS, CONTROL_OFFSET, DUR_OFFSET, NOTE_OFFSET, REST, VOCAB_SIZE
from transformers import GPT2Config, GPT2LMHeadModel

from mst import transfer
from mst.instruments import DRUMS, reference_palette
from mst.melody import controls_clip, song_tempo, source_clip
from mst.sampling import generate
from mst.transfer import arrange, arrange_layered


@torch.no_grad()
def late_note_model(onset, programs):
    model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=1, n_embd=4, n_positions=64, vocab_size=VOCAB_SIZE,
                                      tie_word_embeddings=False))
    for param in model.parameters():
        param.zero_()
    model.transformer.ln_f.bias[0] = 1
    model.transformer.ln_f.weight[1] = 1
    model.transformer.wte.weight[NOTE_OFFSET:REST + 1, 1] = 1
    model.lm_head.weight[DUR_OFFSET - 1, 1] = 200
    logits = model.lm_head.weight[:, 0]
    logits[onset] = 100
    logits[DUR_OFFSET - 1] = 50
    logits[DUR_OFFSET + MAX_DUR - 1] = 150
    logits[DUR_OFFSET + 1] = 100
    for program in programs:
        logits[NOTE_OFFSET + MAX_PITCH * program + 40] = 100
        model.transformer.wte.weight[ANOTE_OFFSET + MAX_PITCH * program + 40, 1] = 1
    logits[REST] = 200
    return model.eval()


class TransferControlTests(unittest.TestCase):
    def test_cli_preserves_source_grid_and_short_controls(self):
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            for tempo, ppq in ((90, 480), (80, 330)):
                source = pretty_midi.PrettyMIDI(initial_tempo=tempo, resolution=ppq)
                part = pretty_midi.Instrument(0, name="melody")
                part.notes = [pretty_midi.Note(90, 72, 0, 32 * 60 / tempo),
                              pretty_midi.Note(71, 65, 100 / 440, 101 / 440)]
                source.instruments.append(part)
                path = Path(tmp) / f"song{tempo}.mid"
                source.write(path)
                original = pretty_midi.PrettyMIDI(str(path))
                expected = [(n.pitch, n.velocity, n.start, n.end) for n in original.instruments[0].notes]
                args = ["mst.transfer", str(path), "--bars", "8", "--out", tmp]
                with patch("sys.argv", args), patch.object(transfer, "load_model", return_value=late_note_model(5, [30])):
                    transfer.main()
                for name in ("source", "content", "controls_rock", "rock"):
                    pm = pretty_midi.PrettyMIDI(str(path.with_suffix("") / f"{name}.mid"))
                    self.assertAlmostEqual(song_tempo(pm), song_tempo(original), places=3)
                    if name != "content":
                        actual = [(n.pitch, n.velocity, n.start, n.end) for n in pm.instruments[0].notes]
                        self.assertEqual(len(actual), 2)
                        for found, wanted in zip(actual, expected):
                            self.assertEqual(found[:2], wanted[:2])
                            self.assertAlmostEqual(found[2], wanted[2], places=4)
                            self.assertAlmostEqual(found[3], wanted[3], places=4)
                        self.assertAlmostEqual(pm.get_end_time() * song_tempo(pm) / 60, 32, places=4)
                self.assertEqual(pm.instruments[1].program, 30)

    def test_cli_rejects_ignored_references_before_writing(self):
        with TemporaryDirectory() as tmp:
            for options, message in (
                (["a.mid", "--no-palette"], "--no-palette"),
                (["a.mid", "b.mid"], "--morph"),
                (["a.mid", "--reference", "b.mid"], "--morph"),
                (["a.mid", "b.mid", "c.mid"], "at most two"),
                (["a.mid", "b.mid", "--morph", "--blend", "0.5"], "--blend"),
            ):
                args = ["mst.transfer", "song.mid", "--out", tmp, "--reference", *options]
                with patch("sys.argv", args), redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as exc:
                    transfer.main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(message, err.getvalue())
                self.assertFalse(any(Path(tmp).iterdir()))

    def test_layer_order_and_eligibility_sum_tracks_by_program(self):
        pm = pretty_midi.PrettyMIDI()
        for program, count in ((25, 40), (0, 20), (25, 8), (24, 4), (24, 4), (DRUMS, 8)):
            part = pretty_midi.Instrument(0 if program == DRUMS else program, is_drum=program == DRUMS)
            part.notes = [pretty_midi.Note(90, 50, i, i + 1) for i in range(count)]
            pm.instruments.append(part)
        self.assertEqual(transfer.layer_order(pm, reference_palette(pm, 29)), [DRUMS, 25, 0, 24])

    def test_absolute_onsets_do_not_wrap_into_control_tokens(self):
        for offset in (0, CONTROL_OFFSET):
            events = [offset + t for t in (28000, DUR_OFFSET + 50, NOTE_OFFSET + 60)]
            track = mido.MidiTrack([mido.MetaMessage("end_of_track")])
            result = transfer._arrangement(mido.MidiFile(tracks=[track]), [], events)
            note, = pretty_midi.PrettyMIDI(mido_object=result).instruments[0].notes
            self.assertEqual((note.start, note.end), (280, 280.5))

    def test_zero_duration_draw_feeds_a_rest_and_no_sounded_note(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            model = late_note_model(0, [0])
            model.lm_head.weight[DUR_OFFSET, 0] = 200
            model.lm_head.weight[REST, 0] = 0
            inputs = []
            model.register_forward_pre_hook(lambda module, args: inputs.extend(args[0][0].tolist()))
            self.assertEqual(generate(model, [], 1, [0], .95), [])
            self.assertEqual(inputs, [AUTOREGRESS, 0, DUR_OFFSET, REST])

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
