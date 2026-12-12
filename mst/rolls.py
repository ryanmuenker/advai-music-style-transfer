import numpy as np

CHANNELS = ["drums", "bass", "keys", "guitar", "strings", "winds", "synth"]
STEPS_PER_BEAT = 4
WINDOW = 128
BAR = 4 * STEPS_PER_BEAT


def channel_of(inst):
    if inst.is_drum:
        return 0
    p = inst.program
    if 32 <= p <= 39:
        return 1
    if p <= 23:
        return 2
    if p <= 31:
        return 3
    if p <= 55:
        return 4
    if p <= 79:
        return 5
    return 6


def song_notes(pm):
    beats = pm.get_beats()
    end = pm.get_end_time()
    if len(beats) < 8:
        return None
    step = np.median(np.diff(beats))
    if beats[-1] < end:
        beats = np.concatenate([beats, np.arange(beats[-1] + step, end + step, step)])
    index = np.arange(len(beats)) * STEPS_PER_BEAT
    rows = []
    for inst in pm.instruments:
        if not inst.notes:
            continue
        ch = channel_of(inst)
        starts = np.array([n.start for n in inst.notes])
        ends = np.array([n.end for n in inst.notes])
        on = np.rint(np.interp(starts, beats, index)).astype(np.int32)
        off = np.maximum(on + 1, np.rint(np.interp(ends, beats, index)).astype(np.int32))
        pitch = np.array([n.pitch for n in inst.notes], dtype=np.int32)
        rows.append(np.stack([on, off, pitch, np.full_like(on, ch)], axis=1))
    if not rows:
        return None
    notes = np.concatenate(rows)
    return notes[np.argsort(notes[:, 0], kind="stable")]


def window(notes, start, length=WINDOW, transpose=0):
    roll = np.zeros((len(CHANNELS), 128, length), dtype=np.float32)
    lo = np.searchsorted(notes[:, 0], start - 4 * BAR)
    hi = np.searchsorted(notes[:, 0], start + length)
    for on, off, pitch, ch in notes[lo:hi]:
        if off <= start:
            continue
        if ch != 0:
            pitch += transpose
            if not 0 <= pitch < 128:
                continue
        a, b = max(on, start) - start, min(off, start + length) - start
        roll[ch, pitch, a:b] = 0.5
        if on >= start:
            roll[ch, pitch, on - start] = 1.0
    return roll


def length_steps(notes):
    return int(notes[:, 1].max()) if len(notes) else 0
