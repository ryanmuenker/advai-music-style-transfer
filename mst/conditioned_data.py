import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import pretty_midi
import torch
from anticipation import ops
from anticipation.config import MAX_PITCH, TIME_RESOLUTION
from anticipation.convert import compound_to_events, midi_to_compound
from anticipation.vocab import ANTICIPATE, AUTOREGRESS, CONTROL_OFFSET, NOTE_OFFSET, REST, SEPARATOR, TIME_OFFSET
from torch.utils.data import Dataset

from mst.benchmark import digest
from mst.encoder import load as load_encoder
from mst.rolls import BAR, STEPS_PER_BEAT, WINDOW, window

CACHE_VERSION = 3
EMB_STRIDE = 2 * BAR
SPAN_SECONDS = 60


def song_events(path):
    try:
        compound = midi_to_compound(str(path))
        events = np.asarray(compound_to_events(compound), dtype=np.int32).reshape(-1, 3)
        pm = pretty_midi.PrettyMIDI(str(path))
    except Exception:
        return None
    beats = pm.get_beats()
    if len(beats) < 8 or len(events) < 100:
        return None
    durations = np.asarray(compound[1::5], dtype=np.int32)
    durations[durations == -1] = TIME_RESOLUTION // 4
    end_ticks = events[:, 0] - TIME_OFFSET + durations
    step = np.median(np.diff(beats))
    beats = np.concatenate([beats, beats[-1] + step * np.arange(1, 4096)])
    return events, end_ticks, beats.astype(np.float32)


def _active_starts(notes):
    ends = np.empty(len(notes) + 1, dtype=notes.dtype)
    ends[0] = 0
    np.maximum.accumulate(notes[:, 1], out=ends[1:])
    starts = np.arange(0, int(ends[-1]) - WINDOW + 1, EMB_STRIDE)
    counts = np.searchsorted(notes[:, 0], starts + WINDOW)
    return starts[ends[counts] > starts]


@torch.no_grad()
def embed_windows(encoder, notes, device, batch=64, *, target=None):
    starts = _active_starts(notes)
    if not len(starts) or (target is not None and not _disjoint_events(*target, starts).any()):
        return starts[:0], np.empty((0, 0), dtype=np.float32)
    out = []
    for i in range(0, len(starts), batch):
        x = torch.from_numpy(np.stack([window(notes, s) for s in starts[i:i + batch]])).to(device)
        out.append(encoder(x).float().cpu().numpy())
    return starts, np.concatenate(out)


def _cache_metadata(rolls, encoder_path, split):
    return dict(cache_version=CACHE_VERSION, requested_split=split or "",
                encoder_sha256=digest(encoder_path), rolls_sha256=digest(rolls))


def cache_matches(path, rolls, encoder_path, split=None):
    if not Path(path).is_file():
        return False
    expected = _cache_metadata(rolls, encoder_path, split)
    try:
        cache = np.load(path)
        if not isinstance(cache, np.lib.npyio.NpzFile):
            return False
        with cache:
            return all(np.array_equal(cache[key], value) for key, value in expected.items())
    except (OSError, EOFError, BadZipFile, KeyError, ValueError):
        return False


def build(rolls, midi_dir, encoder_path, out, split=None):
    metadata = _cache_metadata(rolls, encoder_path, split)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    with np.load(rolls) as cache:
        d = dict(cache)
    names = d["name"]
    paths = d.get("path", names)
    indices = range(len(names)) if split is None else np.flatnonzero(d["split"] == split)
    with ProcessPoolExecutor() as ex:
        parsed = list(ex.map(song_events, (Path(midi_dir) / paths[j] for j in indices), chunksize=8))
    if not any(parsed):
        raise ValueError(f"No usable MIDI files found under {midi_dir} for {rolls}")
    encoder, _ = load_encoder(encoder_path, device)
    keep, events, end_ticks, beats, starts, embs = [], [], [], [], [], []
    for j, p in zip(indices, parsed):
        if p is None:
            continue
        notes = d["notes"][d["offsets"][j]:d["offsets"][j + 1]]
        s, e = embed_windows(encoder, notes, device, target=p)
        if not len(s):
            continue
        keep.append(j)
        events.append(p[0])
        end_ticks.append(p[1])
        beats.append(p[2])
        starts.append(s)
        embs.append(e.astype(np.float16))

    def offsets(parts):
        return np.cumsum([0] + [len(x) for x in parts])

    if not keep:
        raise ValueError("No songs have an active style window and a disjoint target")
    out = Path(out) if str(out).endswith(".npz") else Path(f"{out}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = np.array(keep)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / out.name
        np.savez(staged, **metadata, events=np.concatenate(events), event_offsets=offsets(events),
                 end_ticks=np.concatenate(end_ticks),
                 beats=np.concatenate(beats), beat_offsets=offsets(beats),
                 win_starts=np.concatenate(starts), embs=np.concatenate(embs), win_offsets=offsets(starts),
                 name=names[keep], path=paths[keep], genre=d["genre"][keep], split=d["split"][keep])
        if metadata != _cache_metadata(rolls, encoder_path, split):
            raise RuntimeError("Encoder or rolls changed while building the conditioning cache; rebuild it")
        staged.replace(out)
    print(f"{len(keep)}/{len(indices)} songs -> {out}")


def _event_steps(on, off, beats):
    grid = np.arange(len(beats)) * STEPS_PER_BEAT
    start = np.interp(on / TIME_RESOLUTION, beats, grid)
    end = np.interp(off / TIME_RESOLUTION, beats, grid)
    return start, np.maximum(np.rint(start) + 1, end)


def _disjoint_events(events, end_ticks, beats, starts):
    on, off = _event_steps(events[:, 0] - TIME_OFFSET, end_ticks, beats)
    after = on >= starts[0] + WINDOW
    return after if after.any() else off <= starts[-1]


class ConditionedDataset(Dataset):
    def __init__(self, path, split, seq_len, shuffle_style=False, seed=None):
        if seq_len < 2:
            raise ValueError("seq_len must allow a start token and at least one target")
        with np.load(path) as d:
            if int(d.get("cache_version", 0)) != CACHE_VERSION:
                raise ValueError(f"Incompatible conditioning cache {path}; rebuild with python -m mst.conditioned_data")
            self.d = dict(d)
        self.index = np.flatnonzero(self.d["split"] == split)
        if not len(self.index):
            raise ValueError(f"No songs in the {split} split of {path}")
        if shuffle_style and len(self.index) < 2:
            raise ValueError(f"Wrong-style evaluation needs at least two songs in the {split} split")
        self.seq_len = seq_len
        self.shuffle_style = shuffle_style
        self.seed = seed

    def __len__(self):
        return len(self.index)

    def _part(self, key, offsets, j):
        o = self.d[offsets]
        return self.d[key][o[j]:o[j + 1]]

    def _target(self, events, end_ticks, beats, starts, rng):
        onsets = events[:, 0]
        end = (int(onsets[-1]) - TIME_OFFSET) / TIME_RESOLUTION
        t0 = int(rng.uniform(0, max(0.0, end - 20)) * TIME_RESOLUTION) + TIME_OFFSET
        lo = np.searchsorted(onsets, t0)
        origin = int(onsets[lo]) - TIME_OFFSET
        hi = np.searchsorted(onsets, t0 + SPAN_SECONDS * TIME_RESOLUTION, side="right")
        if hi == lo:
            hi = np.searchsorted(onsets, onsets[lo] + SPAN_SECONDS * TIME_RESOLUTION, side="right")
        clip = events[lo:hi].copy()
        clip[:, 0] -= origin
        last = int(clip[-1, 0]) - TIME_OFFSET
        body_ends = end_ticks[lo:hi]
        programs = (clip[:, 2] - NOTE_OFFSET) // MAX_PITCH
        instruments = np.unique(programs)
        if len(instruments) > 1 and rng.random() > 0.1:
            subset = rng.choice(instruments, int(rng.integers(1, len(instruments))), replace=False)
            mask = np.isin(programs, subset)
            controls = (clip[mask] + CONTROL_OFFSET).ravel().tolist()
            control_ends, body_ends = body_ends[mask], body_ends[~mask]
            clip = clip[~mask]
            z = ANTICIPATE
        else:
            controls, control_ends, z = [], [], AUTOREGRESS
        body = ops.pad(clip.ravel().tolist(), last)
        tokens, _ = ops.anticipate(body, controls)
        seq = [z] + tokens[:self.seq_len - 1]
        retained = np.asarray(tokens[:3 * ((len(seq) + 1) // 3)]).reshape(-1, 3)
        control = retained[:, 2] >= CONTROL_OFFSET
        note = ~control & (retained[:, 2] != REST)
        on = origin + retained[:, 0] - control * CONTROL_OFFSET - TIME_OFFSET
        off = on.copy()
        off[note] = body_ends[:note.sum()]
        off[control] = control_ends[:control.sum()]
        on, off = _event_steps(on, off, beats)
        far = np.flatnonzero((starts + WINDOW <= on.min()) | (starts >= off.max()))
        return seq, far

    def __getitem__(self, i):
        rng = np.random.default_rng(None if self.seed is None else self.seed + i)
        j = self.index[i]
        events = self._part("events", "event_offsets", j)
        end_ticks = self._part("end_ticks", "event_offsets", j)
        beats = self._part("beats", "beat_offsets", j)
        starts = self._part("win_starts", "win_offsets", j)
        seq, far = self._target(events, end_ticks, beats, starts, rng)
        if not len(far):
            eligible = _disjoint_events(events, end_ticks, beats, starts)
            if not eligible.any():
                raise ValueError(f"Song {j} has no disjoint target and style window")
            seq, far = self._target(events[eligible], end_ticks[eligible], beats, starts, rng)
        labels = list(seq) + [-100] * (self.seq_len - len(seq))
        seq = seq + [SEPARATOR] * (self.seq_len - len(seq))

        if self.shuffle_style:
            other = self.index[(i + rng.integers(1, len(self.index))) % len(self.index)]
            embs = self._part("embs", "win_offsets", other)
            k = rng.integers(len(embs))
        else:
            embs = self._part("embs", "win_offsets", j)
            k = rng.choice(far)
        return (torch.tensor(seq, dtype=torch.long), torch.tensor(labels, dtype=torch.long),
                torch.from_numpy(embs[k].astype(np.float32)))


def main():
    ap = argparse.ArgumentParser(description="Build style-conditioned training data (AMT events + style embeddings)")
    ap.add_argument("--rolls", required=True, help="note cache from mst.encoder_data")
    ap.add_argument("--midi-dir", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=("train", "valid", "test"), help="cache only this split")
    args = ap.parse_args()
    build(args.rolls, args.midi_dir, args.encoder, args.out, split=args.split)


if __name__ == "__main__":
    main()
