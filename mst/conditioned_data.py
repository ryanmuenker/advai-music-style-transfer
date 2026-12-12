import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pretty_midi
import torch
from anticipation import ops
from anticipation.config import TIME_RESOLUTION
from anticipation.convert import midi_to_events
from anticipation.tokenize import extract_instruments
from anticipation.vocab import ANTICIPATE, AUTOREGRESS, CONTROL_OFFSET, DUR_OFFSET, SEPARATOR, TIME_OFFSET
from torch.utils.data import Dataset

from mst.encoder import load as load_encoder
from mst.rolls import BAR, STEPS_PER_BEAT, WINDOW, length_steps, window

EMB_STRIDE = 2 * BAR
SPAN_SECONDS = 60


def song_events(path):
    try:
        events = np.array(midi_to_events(str(path)), dtype=np.int32)
        pm = pretty_midi.PrettyMIDI(str(path))
    except Exception:
        return None
    beats = pm.get_beats()
    if len(beats) < 8 or len(events) < 300:
        return None
    step = np.median(np.diff(beats))
    beats = np.concatenate([beats, beats[-1] + step * np.arange(1, 4096)])
    return events, beats.astype(np.float32)


@torch.no_grad()
def embed_windows(encoder, notes, device, batch=64):
    starts = np.arange(0, length_steps(notes) - WINDOW + 1, EMB_STRIDE)
    out = []
    for i in range(0, len(starts), batch):
        x = torch.from_numpy(np.stack([window(notes, s) for s in starts[i:i + batch]])).to(device)
        out.append(encoder(x).float().cpu().numpy())
    return starts, np.concatenate(out)


def build(rolls, midi_dir, encoder_path, out):
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    d = dict(np.load(rolls))
    names = d["name"]
    paths = d.get("path", names)
    with ProcessPoolExecutor() as ex:
        parsed = list(ex.map(song_events, (Path(midi_dir) / p for p in paths), chunksize=8))
    if not any(parsed):
        raise ValueError(f"No usable MIDI files found under {midi_dir} for {rolls}")
    encoder, _ = load_encoder(encoder_path, device)
    keep, events, beats, starts, embs = [], [], [], [], []
    for j, p in enumerate(parsed):
        if p is None:
            continue
        notes = d["notes"][d["offsets"][j]:d["offsets"][j + 1]]
        s, e = embed_windows(encoder, notes, device)
        keep.append(j)
        events.append(p[0])
        beats.append(p[1])
        starts.append(s)
        embs.append(e.astype(np.float16))

    def offsets(parts):
        return np.cumsum([0] + [len(x) for x in parts])

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    keep = np.array(keep)
    np.savez(out, events=np.concatenate(events), event_offsets=offsets(events),
             beats=np.concatenate(beats), beat_offsets=offsets(beats),
             win_starts=np.concatenate(starts), embs=np.concatenate(embs), win_offsets=offsets(starts),
             name=names[keep], path=paths[keep], genre=d["genre"][keep], split=d["split"][keep])
    print(f"{len(keep)}/{len(names)} songs -> {out}")


def _event_steps(events, beats, origin=0):
    offset = (events[:, 2] >= CONTROL_OFFSET) * CONTROL_OFFSET
    on = origin + events[:, 0] - offset - TIME_OFFSET
    off = on + events[:, 1] - offset - DUR_OFFSET
    grid = np.arange(len(beats)) * STEPS_PER_BEAT
    start = np.interp(on / TIME_RESOLUTION, beats, grid)
    end = np.interp(off / TIME_RESOLUTION, beats, grid)
    return start, np.maximum(np.rint(start) + 1, end)


class ConditionedDataset(Dataset):
    def __init__(self, path, split, seq_len, shuffle_style=False, seed=None):
        if seq_len < 2:
            raise ValueError("seq_len must allow a start token and at least one target")
        with np.load(path) as d:
            self.d = dict(d)
        self.index = np.flatnonzero(self.d["split"] == split)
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

    def _target(self, events, beats, starts, rng):
        onsets = events[:, 0]
        end = (int(onsets[-1]) - TIME_OFFSET) / TIME_RESOLUTION
        t0 = int(rng.uniform(0, max(0.0, end - 20)) * TIME_RESOLUTION) + TIME_OFFSET
        lo = np.searchsorted(onsets, t0)
        origin = int(onsets[lo]) - TIME_OFFSET
        hi = np.searchsorted(onsets, t0 + SPAN_SECONDS * TIME_RESOLUTION, side="right")
        if hi == lo:
            hi = np.searchsorted(onsets, onsets[lo] + SPAN_SECONDS * TIME_RESOLUTION, side="right")
        clip = ops.translate(events[lo:hi].ravel().tolist(), -origin, seconds=False)

        instruments = list(ops.get_instruments(clip).keys())
        if len(instruments) > 1 and rng.random() > 0.1:
            subset = rng.choice(instruments, int(rng.integers(1, len(instruments))), replace=False)
            body, controls = extract_instruments(clip, list(subset))
            z = ANTICIPATE
        else:
            body, controls, z = clip, [], AUTOREGRESS
        body = ops.pad(body, ops.max_time(clip, seconds=False))
        tokens, _ = ops.anticipate(body, controls)
        seq = [z] + tokens[:self.seq_len - 1]
        retained = np.asarray(tokens[:3 * ((len(seq) + 1) // 3)]).reshape(-1, 3)
        on, off = _event_steps(retained, beats, origin)
        far = np.flatnonzero((starts + WINDOW <= on.min()) | (starts >= off.max()))
        return seq, far

    def __getitem__(self, i):
        rng = np.random.default_rng(None if self.seed is None else self.seed + i)
        j = self.index[i]
        events = self._part("events", "event_offsets", j).reshape(-1, 3)
        beats = self._part("beats", "beat_offsets", j)
        starts = self._part("win_starts", "win_offsets", j)
        seq, far = self._target(events, beats, starts, rng)
        if not len(far):
            on, off = _event_steps(events, beats)
            eligible = events[on >= starts[0] + WINDOW]
            if not len(eligible):
                eligible = events[off <= starts[-1]]
            if not len(eligible):
                raise ValueError(f"Song {j} has no disjoint target and style window")
            seq, far = self._target(eligible, beats, starts, rng)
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
    args = ap.parse_args()
    build(args.rolls, args.midi_dir, args.encoder, args.out)


if __name__ == "__main__":
    main()
