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
from anticipation.vocab import ANTICIPATE, AUTOREGRESS, SEPARATOR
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
    with ProcessPoolExecutor() as ex:
        parsed = list(ex.map(song_events, [Path(midi_dir) / n for n in names], chunksize=8))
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
             name=names[keep], genre=d["genre"][keep], split=d["split"][keep])
    print(f"{len(keep)}/{len(names)} songs -> {out}")


class ConditionedDataset(Dataset):
    def __init__(self, path, split, seq_len, shuffle_style=False, seed=None):
        d = np.load(path)
        self.d = {k: d[k] for k in d.files}
        self.index = np.flatnonzero(self.d["split"] == split)
        self.seq_len = seq_len
        self.shuffle_style = shuffle_style
        self.seed = seed

    def __len__(self):
        return len(self.index)

    def _part(self, key, offsets, j):
        o = self.d[offsets]
        return self.d[key][o[j]:o[j + 1]]

    def __getitem__(self, i):
        rng = np.random.default_rng(None if self.seed is None else self.seed + i)
        j = self.index[i]
        events = self._part("events", "event_offsets", j).tolist()
        beats = self._part("beats", "beat_offsets", j)
        end = ops.max_time(events, seconds=True)
        t0 = float(rng.uniform(0, max(0.0, end - 20)))
        clip = ops.clip(events, t0, t0 + SPAN_SECONDS, clip_duration=False)
        clip = ops.translate(clip, -ops.min_time(clip, seconds=False), seconds=False)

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
        span = ops.max_time(seq[1:], seconds=True) if len(seq) > 1 else 0
        labels = list(seq) + [-100] * (self.seq_len - len(seq))
        seq = seq + [SEPARATOR] * (self.seq_len - len(seq))

        steps = np.interp([t0, t0 + span], beats, np.arange(len(beats)) * STEPS_PER_BEAT)
        style_song = self.index[rng.integers(len(self.index))] if self.shuffle_style else j
        starts = self._part("win_starts", "win_offsets", style_song)
        embs = self._part("embs", "win_offsets", style_song)
        far = np.flatnonzero((starts + WINDOW <= steps[0]) | (starts >= steps[1]))
        k = rng.choice(far) if len(far) else int(np.argmax(np.abs(starts - steps.mean())))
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
