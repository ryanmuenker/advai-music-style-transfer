from copy import copy
from itertools import chain, islice
from math import ceil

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
            index = int(track)
            if index < len(pm.instruments) and pm.instruments[index] in insts:
                return pm.instruments[index]
            raise ValueError(f"no pitched track at index {index}")
        matches = [i for i in insts if i.name.strip().lower() == str(track).strip().lower()]
        if not matches:
            raise ValueError(f"track {track!r} not found")
        if len(matches) > 1:
            raise ValueError(f"ambiguous track name {track!r}; pass the track index instead")
        return matches[0]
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
    if line:
        mean = sum(n.pitch for n in line) / len(line)
        octaves = min(min(n.pitch for n in line) // 12, int(np.ceil((mean - 55) / 12)))
        if octaves > 0:
            for n in line:
                n.pitch -= 12 * octaves
    return line


def clip_part(notes, start, length, program, name, is_drum=False):
    if length <= 0:
        raise ValueError("clip length must be positive")
    part = pretty_midi.Instrument(program=program, name=name, is_drum=is_drum)
    end = start + length
    part.notes = [pretty_midi.Note(n.velocity, n.pitch, max(n.start - start, 0.0), min(n.end - start, length))
                  for n in notes if n.start < end and start < n.end]
    return part


def tempo_resolution(resolution, source_tempo, target_tempo):
    ticks = ceil(resolution * source_tempo / target_tempo)
    if ticks > 32767:
        raise ValueError("Target tempo requires more than 32767 MIDI ticks per beat")
    return ticks


def controls_clip(parts, tempo=120.0, resolution=None):
    if resolution is None:
        resolution = tempo_resolution(220, 120, tempo)
    out = pretty_midi.PrettyMIDI(initial_tempo=tempo, resolution=resolution)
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


def _clip_events(events, start, end):
    active = {}
    index = 0
    for event in events:
        if event.time > start:
            break
        active[getattr(event, "number", None)] = event
        index += 1
    for event in chain(active.values(), islice(events, index, None)):
        if event.time >= end:
            break
        rebased = copy(event)
        rebased.time = max(0.0, event.time - start)
        yield rebased


def source_clip(pm, start, length, exclude=()):
    out = pretty_midi.PrettyMIDI(initial_tempo=song_tempo(pm), resolution=pm.resolution)
    for inst in pm.instruments:
        if inst in exclude:
            continue
        part = clip_part(inst.notes, start, length, inst.program, inst.name, inst.is_drum)
        if part.notes:
            part.pitch_bends.extend(_clip_events(inst.pitch_bends, start, start + length))
            part.control_changes.extend(_clip_events(inst.control_changes, start, start + length))
            out.instruments.append(part)
    return out
