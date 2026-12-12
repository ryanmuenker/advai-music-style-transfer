import argparse
import json
import time
from fractions import Fraction
from io import BytesIO
from math import ceil, lcm
from pathlib import Path

import mido
import pretty_midi
import torch
from anticipation import ops
from anticipation.config import MAX_PITCH, TIME_RESOLUTION
from anticipation.convert import midi_to_events
from anticipation.tokenize import extract_instruments
from anticipation.vocab import ANOTE_OFFSET, CONTROL_OFFSET, DUR_OFFSET, NOTE_OFFSET
from transformers import AutoModelForCausalLM

from mst.g2g import busiest_window
from mst.instruments import DRUMS, GENRES, palette, program_counts, reference_palette
from mst.melody import (bars_to_seconds, clip_part, controls_clip, default_start, find_bass, find_melody,
                        song_tempo, source_clip)
from mst.conditioned import StyledLM, StyleConditionedAMT, is_conditioned, morph
from mst.sampling import generate
from mst.metrics import content_scores

BASE_MODEL = "stanford-crfm/music-small-800k"


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(name=BASE_MODEL):
    if is_conditioned(name):
        return StyleConditionedAMT.load(name, device())
    return AutoModelForCausalLM.from_pretrained(name).to(device()).eval()


def _arrangement(original, control_programs, accompaniment):
    source = pretty_midi.PrettyMIDI(mido_object=original)
    tempo = song_tempo(source)
    ticks_per_beat = Fraction(mido.bpm2tempo(tempo) * TIME_RESOLUTION, 1_000_000)
    resolution = lcm(source.resolution, ticks_per_beat.numerator)
    if resolution > 32767:
        resolution = source.resolution * ceil(ticks_per_beat / source.resolution)
    result = pretty_midi.PrettyMIDI(initial_tempo=tempo, resolution=resolution)
    result.instruments.extend(i for i in source.instruments if i.program in control_programs and not i.is_drum)
    generated = {}
    tokens = iter(accompaniment)
    for onset, duration, note in zip(tokens, tokens, tokens, strict=True):
        offset = CONTROL_OFFSET if note >= ANOTE_OFFSET else 0
        program, pitch = divmod(note - offset - NOTE_OFFSET, MAX_PITCH)
        if program not in generated:
            generated[program] = pretty_midi.Instrument(0 if program == DRUMS else program, is_drum=program == DRUMS)
        start = onset - offset
        end = start + duration - offset - DUR_OFFSET
        generated[program].notes.append(pretty_midi.Note(72, pitch, start / TIME_RESOLUTION, end / TIME_RESOLUTION))
    result.instruments.extend(generated.values())
    with BytesIO() as raw:
        result.write(raw)
        raw.seek(0)
        return mido.MidiFile(file=raw)


def arrange(model, controls_midi, length, control_programs, allowed, top_p=0.95, schedule=None, then=None,
            switch_ticks=None, progress=None):
    original = mido.MidiFile(controls_midi)
    _, controls = extract_instruments(midi_to_events(original), control_programs)
    accompaniment = generate(model, controls, length, allowed, top_p, schedule, then, switch_ticks, progress)
    return _arrangement(original, control_programs, accompaniment)


def arrange_layered(model, controls_midi, length, control_programs, instruments, top_p=0.95, checkpoint=None,
                    progress=None):
    original = mido.MidiFile(controls_midi)
    _, controls = extract_instruments(midi_to_events(original), control_programs)
    start = 0
    settings = (3, controls, length, instruments, top_p, torch.initial_seed())
    if checkpoint is not None and checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True)
        if state["settings"] != settings:
            raise ValueError(f"Different generation settings: use a new output directory for {checkpoint}")
        controls, start = state["controls"], state["completed"]
        torch.set_rng_state(state["rng"])
    for index, instrument in enumerate(instruments[start:], start + 1):
        def report(fraction):
            progress((index - 1 + fraction) / len(instruments), instrument)

        part = generate(model, controls, length, [instrument], top_p, progress=report if progress else None)
        controls = ops.sort(controls + [CONTROL_OFFSET + token for token in part])
        if checkpoint is not None:
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(dict(settings=settings, controls=controls, completed=index, rng=torch.get_rng_state()), tmp)
            tmp.replace(checkpoint)
        print(f"Layer {index}/{len(instruments)}: program {instrument}, {len(part) // 3} notes", flush=True)
    accompaniment = ops.delete(controls, lambda event: (event[2] - ANOTE_OFFSET) // MAX_PITCH in control_programs)
    return _arrangement(original, control_programs, accompaniment)


def layer_order(pm, instruments):
    counts = program_counts(pm)
    return sorted(instruments, key=lambda p: (p != DRUMS, -counts[p]))


def control_parts(melody, bass, start, length, lead, bass_program):
    parts = [clip_part(melody.notes, start, length, lead, "melody")]
    if bass_program is not None:
        parts.append(clip_part(bass, start, length, bass_program, "bass"))
    return parts


def reference_clip(ref):
    length = bars_to_seconds(ref, 8)
    return source_clip(ref, busiest_window(ref, length), length)


def main():
    ap = argparse.ArgumentParser(description="Re-arrange a song's melody in a target genre")
    ap.add_argument("midi")
    ap.add_argument("--genre", nargs="+", default=["rock"], choices=sorted(GENRES))
    ap.add_argument("--model", default=BASE_MODEL, help="HF model, fine-tuned checkpoint, or style-conditioned checkpoint")
    ap.add_argument("--reference", nargs="+", action="extend",
                    help="one or two style reference MIDIs. Pretrained: use their instruments (two require --morph, "
                         "incompatible with --no-palette). Style-conditioned: use their style embeddings")
    ap.add_argument("--blend", type=float, help="style-conditioned model, two references: fixed mix, 0 = first")
    ap.add_argument("--morph", action="store_true",
                    help="with two references: change from the first style to the second during the clip")
    ap.add_argument("--distinct-only", action="store_true",
                    help="pretrained morph: exclude instruments shared by both references")
    ap.add_argument("--encoder", default="checkpoints/style_encoder.pt", help="style encoder for --reference")
    ap.add_argument("--melody-track", help="track index or unique name; auto-detected if omitted")
    ap.add_argument("--start", type=float, help="seconds; defaults to the downbeat before the first melody note")
    ap.add_argument("--length", type=float, default=30.0, help="seconds")
    ap.add_argument("--bars", type=int, help="clip length in 4/4 bars at the song's tempo (overrides --length)")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--no-palette", action="store_true", help="let the model choose any instrument")
    ap.add_argument("--no-bass", action="store_true", help="only keep the melody; let the model write the bass line")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--render", action="store_true", help="also write .wav files with fluidsynth")
    args = ap.parse_args()
    conditioned = is_conditioned(args.model)
    refs = len(args.reference or [])
    if refs > 2:
        ap.error("--reference accepts at most two references")
    if args.morph and refs != 2:
        ap.error("--morph requires exactly two references")
    if args.distinct_only and (not args.morph or conditioned):
        ap.error("--distinct-only requires --morph with the pretrained model")
    if args.blend is not None and (not conditioned or refs != 2 or args.morph or not 0 <= args.blend <= 1):
        ap.error("--blend requires two references, a style-conditioned model, no --morph and a weight from 0 to 1")
    if not conditioned and refs:
        if args.no_palette:
            ap.error("--no-palette cannot be used with --reference on the pretrained model")
        if refs == 2 and not args.morph:
            ap.error("two references require --morph with the pretrained model")

    pm = pretty_midi.PrettyMIDI(args.midi)
    melody = find_melody(pm, args.melody_track)
    bass = [] if args.no_bass else find_bass(pm, melody)
    start = args.start if args.start is not None else default_start(pm, melody)
    if args.bars is not None:
        args.length = bars_to_seconds(pm, args.bars)
    ref_clips = [] if conditioned else [reference_clip(pretty_midi.PrettyMIDI(r)) for r in args.reference or []]
    plans = {}
    for genre in args.genre:
        lead = GENRES[genre]["lead"]
        bass_program = None if args.no_bass else GENRES[genre]["bass"]
        parts = control_parts(melody, bass, start, args.length, lead, bass_program)
        controls = controls_clip(parts, song_tempo(pm), pm.resolution)
        control_programs = [p.program for p in controls.instruments]
        if bass_program not in control_programs:
            bass_program = None
        then = None
        if ref_clips:
            allowed = reference_palette(ref_clips[0], lead, bass_program)
            if args.morph:
                then = reference_palette(ref_clips[1], lead, bass_program)
            if args.distinct_only:
                allowed, then = sorted(set(allowed) - set(then)), sorted(set(then) - set(allowed))
                if not allowed or not then:
                    ap.error("each reference needs at least one distinct accompaniment instrument")
            if not allowed or (args.morph and not then):
                ap.error("each reference needs at least one eligible accompaniment instrument")
        else:
            allowed = None if args.no_palette else palette(genre, lead, bass_program)
        plans[genre] = controls, control_programs, allowed, then
    out = Path(args.out) / Path(args.midi).stem
    out.mkdir(parents=True, exist_ok=True)
    source = source_clip(pm, start, args.length)
    source.write(str(out / "source.mid"))
    content = source_clip(pm, start, args.length, exclude=[melody])
    content.write(str(out / "content.mid"))
    print(f"melody track: {melody.name!r} (program {melody.program}), "
          f"bass: {'off' if args.no_bass else f'{len(bass)} notes'}, clip {start:.1f}s-{start + args.length:.1f}s")

    model = load_model(args.model)
    schedule, suffix = None, ""
    if args.reference:
        suffix = "_" + "+".join(Path(r).stem for r in args.reference) + ("_morph" if args.morph else "")
    if isinstance(model, StyleConditionedAMT):
        style = None
        if args.reference:
            from mst.encoder import load as load_encoder, reference_style
            encoder, _ = load_encoder(args.encoder, model.device)
            styles = [reference_style(r, encoder, model.device) for r in args.reference]
            style = styles[0]
            if len(styles) == 2 and args.morph:
                ticks = TIME_RESOLUTION * args.length
                schedule = morph(styles[0], styles[1], 0.25 * ticks, 0.75 * ticks)
            elif len(styles) == 2:
                weight = 0.5 if args.blend is None else args.blend
                style = torch.lerp(styles[0], styles[1], weight)
                suffix += f"_blend{weight:g}"
        model = StyledLM(model, style)
    written = [out / "source.mid"]
    scores = {}
    for genre, (controls, control_programs, allowed, then) in plans.items():
        controls_path = out / f"controls_{genre}{suffix}.mid"
        controls.write(str(controls_path))
        torch.manual_seed(args.seed)
        t0 = time.time()
        if ref_clips and then is None:
            result = arrange_layered(model, controls_path, args.length, control_programs,
                                     layer_order(ref_clips[0], allowed), args.top_p)
        else:
            result = arrange(model, controls_path, args.length, control_programs, allowed, args.top_p, schedule,
                             then, TIME_RESOLUTION * args.length / 2)
        path = out / f"{genre}{suffix}.mid"
        result.save(str(path))
        written.append(path)
        scores[genre] = content_scores(source, pretty_midi.PrettyMIDI(str(path)), content, control_programs)
        print(f"{genre}: {path} ({time.time() - t0:.0f}s) " + " ".join(f"{k}={v:.3f}" for k, v in scores[genre].items()))
    (out / "metrics.json").write_text(json.dumps(scores, indent=2))

    if args.render:
        from mst.render import render
        for p in written:
            print("rendered", render(p))


if __name__ == "__main__":
    main()
