import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import pretty_midi
import torch
from anticipation import ops, sample
from anticipation.config import MAX_INSTR, MAX_PITCH
from anticipation.convert import events_to_midi, midi_to_events
from anticipation.tokenize import extract_instruments
from anticipation.vocab import NOTE_OFFSET
from transformers import AutoModelForCausalLM

from mst.instruments import GENRES, palette
from mst.melody import (bars_to_seconds, clip_part, controls_clip, default_start, find_bass, find_melody,
                        source_clip)
from mst.conditioned import PrefixedLM, StyleConditionedAMT, is_conditioned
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


@contextmanager
def instrument_palette(allowed, dev):
    if allowed is None:
        yield
        return
    allowed = set(allowed)
    blocked = torch.tensor([NOTE_OFFSET + i * MAX_PITCH + p
                            for i in range(MAX_INSTR) if i not in allowed
                            for p in range(MAX_PITCH)], device=dev)
    original = sample.instr_logits

    def constrained(logits, full_history):
        logits = original(logits, full_history)
        logits[blocked] = -float("inf")
        return logits

    sample.instr_logits = constrained
    try:
        yield
    finally:
        sample.instr_logits = original


def arrange(model, controls_midi, length, control_programs, allowed, top_p=0.95):
    events = midi_to_events(str(controls_midi))
    _, controls = extract_instruments(events, list(control_programs))
    with instrument_palette(allowed, model.device):
        accompaniment = sample.generate(model, 0, length, controls=controls, top_p=top_p)
    return events_to_midi(ops.combine(accompaniment, controls))


def main():
    ap = argparse.ArgumentParser(description="Re-arrange a song's melody in a target genre")
    ap.add_argument("midi")
    ap.add_argument("--genre", nargs="+", default=["rock"], choices=sorted(GENRES))
    ap.add_argument("--model", default=BASE_MODEL, help="HF model, fine-tuned checkpoint, or style-conditioned checkpoint")
    ap.add_argument("--reference", help="style reference MIDI (style-conditioned models only)")
    ap.add_argument("--encoder", default="checkpoints/style_encoder.pt", help="style encoder for --reference")
    ap.add_argument("--melody-track", help="track index or name; auto-detected if omitted")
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

    pm = pretty_midi.PrettyMIDI(args.midi)
    melody = find_melody(pm, args.melody_track)
    bass = [] if args.no_bass else find_bass(pm, melody)
    start = args.start if args.start is not None else default_start(pm, melody)
    if args.bars:
        args.length = bars_to_seconds(pm, args.bars)
    out = Path(args.out) / Path(args.midi).stem
    out.mkdir(parents=True, exist_ok=True)
    source = source_clip(pm, start, args.length)
    source.write(str(out / "source.mid"))
    print(f"melody track: {melody.name!r} (program {melody.program}), "
          f"bass: {'off' if args.no_bass else f'{len(bass)} notes'}, clip {start:.1f}s-{start + args.length:.1f}s")

    model = load_model(args.model)
    if isinstance(model, StyleConditionedAMT):
        style = None
        if args.reference:
            from mst.encoder import load as load_encoder, reference_style
            encoder, _ = load_encoder(args.encoder, model.device)
            style = reference_style(args.reference, encoder, model.device)
        model = PrefixedLM(model, style)
    elif args.reference:
        raise SystemExit("--reference needs a style-conditioned --model (trained with mst.train_conditioned)")
    suffix = f"_{Path(args.reference).stem}" if args.reference else ""
    written = [out / "source.mid"]
    scores = {}
    for genre in args.genre:
        lead = GENRES[genre]["lead"]
        bass_program = None if args.no_bass else GENRES[genre]["bass"]
        parts = [clip_part(melody.notes, start, args.length, lead, "melody")]
        if bass_program is not None:
            parts.append(clip_part(bass, start, args.length, bass_program, "bass"))
        controls_path = out / f"controls_{genre}{suffix}.mid"
        controls_clip(parts).write(str(controls_path))
        control_programs = [p.program for p in parts if p.notes]
        torch.manual_seed(args.seed)
        t0 = time.time()
        allowed = None if args.no_palette else palette(genre, lead, bass_program)
        result = arrange(model, controls_path, args.length, control_programs, allowed, args.top_p)
        path = out / f"{genre}{suffix}.mid"
        result.save(str(path))
        written.append(path)
        scores[genre] = content_scores(source, pretty_midi.PrettyMIDI(str(path)), melody.name, control_programs)
        print(f"{genre}: {path} ({time.time() - t0:.0f}s) " + " ".join(f"{k}={v:.3f}" for k, v in scores[genre].items()))
    (out / "metrics.json").write_text(json.dumps(scores, indent=2))

    if args.render:
        from mst.render import render
        for p in written:
            print("rendered", render(p))


if __name__ == "__main__":
    main()
