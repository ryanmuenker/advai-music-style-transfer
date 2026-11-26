import numpy as np
import pretty_midi

NAME_HINTS = ("melody", "vocal", "voice", "lead", "singer")


def monophony(inst):
    notes = sorted(inst.notes, key=lambda n: n.start)
    if len(notes) < 2:
        return 1.0
    starts = np.array([n.start for n in notes])
    ends = np.maximum.accumulate(np.array([n.end for n in notes]))
    overlaps = starts[1:] < ends[:-1] - 0.03
    return 1.0 - overlaps.mean()


def find_melody(pm: pretty_midi.PrettyMIDI, track=None):
    insts = [i for i in pm.instruments if i.notes and not i.is_drum]
    if not insts:
        raise ValueError("no pitched tracks")
    if track is not None:
        if str(track).isdigit():
            return pm.instruments[int(track)]
        for i in pm.instruments:
            if i.name.strip().lower() == str(track).lower():
                return i
        raise ValueError(f"track {track!r} not found")
    for i in insts:
        if any(h in i.name.lower() for h in NAME_HINTS):
            return i
    span = max(pm.get_end_time(), 1e-6)
    candidates = [i for i in insts if np.mean([n.pitch for n in i.notes]) >= 50 and not 32 <= i.program <= 39]
    if not candidates:
        raise ValueError("no melody-like track (only bass/low tracks); pass --melody-track explicitly")

    def score(i):
        pitches = np.array([n.pitch for n in i.notes])
        coverage = min(1.0, sum(n.end - n.start for n in i.notes) / span)
        return monophony(i) * (0.5 + coverage) * pitches.mean() / 127

    return max(candidates, key=score)


def find_bass(pm, melody):
    pitched = [i for i in pm.instruments if i.notes and not i.is_drum and i is not melody]
    explicit = [i for i in pitched if 32 <= i.program <= 39 or "bass" in i.name.lower()]
    if explicit:
        return sorted(max(explicit, key=lambda i: len(i.notes)).notes, key=lambda n: n.start)
    notes = sorted((n for i in pitched for n in i.notes), key=lambda n: (n.start, n.pitch))
    line = []
    for n in notes:
        if line and n.start - line[-1].start < 0.05:
            continue
        if line:
            line[-1].end = min(line[-1].end, n.start)
        line.append(pretty_midi.Note(n.velocity, n.pitch, n.start, n.end))
    while line and np.mean([n.pitch for n in line]) > 55:
        for n in line:
            n.pitch -= 12
    return line


def clip_part(notes, start, length, program, name):
    part = pretty_midi.Instrument(program=program, name=name)
    end = start + length
    part.notes = [pretty_midi.Note(n.velocity, n.pitch, n.start - start, min(n.end, end) - start)
                  for n in notes if start <= n.start < end]
    return part


def controls_clip(parts, tempo=120.0):
    out = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    out.instruments.extend(p for p in parts if p.notes)
    if not any(p.name == "melody" for p in out.instruments):
        raise ValueError("melody has no notes in the selected clip")
    return out


def song_tempo(pm):
    return float(pm.get_tempo_changes()[1][0])


def default_start(pm, melody):
    first = min(n.start for n in melody.notes)
    downbeats = [d for d in pm.get_downbeats() if d <= first]
    return float(downbeats[-1]) if downbeats else 0.0


def bars_to_seconds(pm, bars):
    return bars * 4 * 60.0 / song_tempo(pm)


def source_clip(pm, start, length, exclude=()):
    out = pretty_midi.PrettyMIDI(initial_tempo=song_tempo(pm))
    end = start + length
    for inst in pm.instruments:
        if inst in exclude:
            continue
        copy = pretty_midi.Instrument(program=inst.program, is_drum=inst.is_drum, name=inst.name)
        copy.notes = [pretty_midi.Note(n.velocity, n.pitch, n.start - start, min(n.end, end) - start)
                      for n in inst.notes if start <= n.start < end]
        if copy.notes:
            out.instruments.append(copy)
    return out
