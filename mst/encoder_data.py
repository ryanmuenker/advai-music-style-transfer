import argparse
import hashlib
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pretty_midi
import torch
from torch.utils.data import Dataset

from mst.instruments import XMIDI_GENRES
from mst.rolls import BAR, WINDOW, length_steps, song_notes, window

MIN_STEPS = 2 * WINDOW + 2 * BAR


def split_of(name):
    h = hashlib.md5(name.encode()).hexdigest()[0]
    return {"f": "test", "e": "valid"}.get(h, "train")


def parse(path):
    m = re.match(r"XMIDI_([^_]+)_([^_]+)_", path.name)
    if not m or m.group(2).lower() not in XMIDI_GENRES:
        return None
    try:
        notes = song_notes(pretty_midi.PrettyMIDI(str(path)))
    except Exception:
        return None
    if notes is None or length_steps(notes) < MIN_STEPS:
        return None
    return path.name, XMIDI_GENRES.index(m.group(2).lower()), m.group(1).lower(), notes


def build(midi_dir, out, per_genre=None):
    files = sorted(Path(midi_dir).rglob("*.mid*"))
    if per_genre:
        rng = np.random.default_rng(0)
        by_genre = {}
        for f in files:
            m = re.match(r"XMIDI_[^_]+_([^_]+)_", f.name)
            if m:
                by_genre.setdefault(m.group(1).lower(), []).append(f)
        files = [f for group in by_genre.values() for f in rng.permutation(group)[:per_genre]]
    with ProcessPoolExecutor() as ex:
        parsed = ex.map(parse, files, chunksize=16)
        songs = [(f.relative_to(midi_dir).as_posix(), *s) for f, s in zip(files, parsed) if s]
    paths, names, genres, emotions, notes = zip(*songs)
    offsets = np.cumsum([0] + [len(n) for n in notes])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, notes=np.concatenate(notes), offsets=offsets,
                        genre=np.array(genres), emotion=np.array(emotions), name=np.array(names),
                        path=np.array(paths), split=np.array([split_of(n) for n in names]))
    print(f"{len(songs)}/{len(files)} songs kept -> {out}")


class SongStore:
    def __init__(self, path, split):
        d = np.load(path)
        keep = np.flatnonzero(d["split"] == split)
        self.all_notes, self.offsets = d["notes"], d["offsets"]
        self.index = keep
        self.genre = d["genre"][keep]
        self.name = d["name"][keep]
        self.path = d["path"][keep] if "path" in d else self.name

    def __len__(self):
        return len(self.index)

    def notes(self, i):
        j = self.index[i]
        return self.all_notes[self.offsets[j]:self.offsets[j + 1]]


def _window_starts(notes, count, rng=None):
    width = WINDOW // BAR
    spare = length_steps(notes) // BAR - count * width
    if spare < 0:
        raise ValueError(f"Song is too short for {count} disjoint windows")
    if rng is None:
        offsets = (round(spare * (k + 1) / (count + 1)) for k in range(count))
    else:
        offsets = sorted(rng.integers(spare + 1, size=count))
    return [k * width + offset for k, offset in enumerate(offsets)]


class PairDataset(Dataset):
    def __init__(self, path, split="train", max_transpose=6):
        self.store = SongStore(path, split)
        self.max_transpose = max_transpose

    def __len__(self):
        return len(self.store)

    def __getitem__(self, i):
        return self.sample(i, np.random.default_rng())

    def sample(self, i, rng):
        notes = self.store.notes(i)
        views = [window(notes, s * BAR, transpose=int(rng.integers(-self.max_transpose, self.max_transpose + 1)))
                 for s in _window_starts(notes, 2, rng)]
        return torch.from_numpy(views[0]), torch.from_numpy(views[1]), i, int(self.store.genre[i])


class WindowDataset(Dataset):
    def __init__(self, path, split, per_song=2, transpose=0):
        self.store = SongStore(path, split)
        self.items = []
        rng = np.random.default_rng(0)
        for i in range(len(self.store)):
            for bar in _window_starts(self.store.notes(i), per_song):
                shift = int(rng.integers(-transpose, transpose + 1)) if transpose else 0
                self.items.append((i, bar, shift))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, j):
        i, bar, shift = self.items[j]
        return torch.from_numpy(window(self.store.notes(i), bar * BAR, transpose=shift)), i, int(self.store.genre[i])


def main():
    ap = argparse.ArgumentParser(description="Parse XMIDI files into a beat-grid note cache for the style encoder")
    ap.add_argument("midi_dir")
    ap.add_argument("--out", default="data/rolls/xmidi.npz")
    ap.add_argument("--per-genre", type=int, help="random cap per genre (seeded); all files if omitted")
    args = ap.parse_args()
    build(args.midi_dir, args.out, args.per_genre)


if __name__ == "__main__":
    main()
