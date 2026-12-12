import argparse
import hashlib
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from anticipation.convert import midi_to_compound
from anticipation.tokenize import tokenize


def genre_of(path):
    m = re.match(r"XMIDI_[^_]+_([^_]+)_", path.name)
    return m.group(1).lower() if m else None


def split_of(path):
    return "valid" if hashlib.md5(path.name.encode()).hexdigest()[0] == "f" else "train"


def to_compound(job):
    midi, dst = job
    try:
        tokens = midi_to_compound(str(midi))
    except Exception:
        return None
    dst.write_text(" ".join(map(str, tokens)))
    return job


def _genre_subset(paths, root, genre, limit):
    files = [p for p in paths if p.suffix.lower() in {".mid", ".midi"} and genre_of(p) == genre]
    files.sort(key=lambda p: p.relative_to(root).as_posix())
    random.Random(0).shuffle(files)
    del files[limit:]
    return files


def main():
    ap = argparse.ArgumentParser(description="Tokenize one XMIDI genre for Anticipatory Music Transformer fine-tuning")
    ap.add_argument("xmidi_dir")
    ap.add_argument("--genre", required=True)
    ap.add_argument("--max-files", type=int, default=2000)
    ap.add_argument("--augment", type=int, default=10, help="multiple of 10; 10 = the paper's anticipatory mix")
    ap.add_argument("--out", default="data/tokens")
    args = ap.parse_args()

    root = Path(args.xmidi_dir)
    files = _genre_subset(root.rglob("*"), root, args.genre, args.max_files)
    if not files:
        raise SystemExit(f"no XMIDI files for genre {args.genre!r} in {args.xmidi_dir}")

    out = Path(args.out) / args.genre
    compound_dir = out / "compound"
    jobs = [(p, compound_dir / p.parent.relative_to(root) / f"{p.name}.compound.txt") for p in files]
    for parent in {dst.parent for _, dst in jobs}:
        parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor() as ex:
        done = [d for d in ex.map(to_compound, jobs, chunksize=16) if d]
    print(f"{args.genre}: converted {len(done)}/{len(files)} files")

    for split in ("train", "valid"):
        part = [str(dst) for src, dst in done if split_of(src) == split]
        stats = tokenize(part, str(out / f"{split}.txt"), args.augment)
        print(f"{split}: {len(part)} files -> {stats[0]} sequences of 1024 tokens")


if __name__ == "__main__":
    main()
