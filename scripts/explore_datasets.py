import argparse
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pretty_midi

ROOT = Path(__file__).resolve().parents[1] / "data" / "raw"
FAMILIES = ["Piano", "Chromatic Perc", "Organ", "Guitar", "Bass", "Strings", "Ensemble", "Brass",
            "Reed", "Pipe", "Synth Lead", "Synth Pad", "Synth FX", "Ethnic", "Percussive", "SFX"]


def midis(d):
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in (".mid", ".midi") and p.is_file())


def groups(root=ROOT):
    g = defaultdict(list)
    for p in midis(root / "pop909"):
        if re.fullmatch(r"\d{3}\.mid", p.name):
            g["POP909 · pop"].append(p)
    for p in midis(root / "pijama"):
        g["PiJAMA · jazz"].append(p)
    for p in midis(root / "adl"):
        parts = p.relative_to(root / "adl").parts
        genre = next((x for x in parts if x not in ("midi", "adl-piano-midi")), "?")
        g[f"ADL · {genre}"].append(p)
    for p in midis(root / "xmidi_subset"):
        m = re.match(r"XMIDI_([^_]+)_([^_]+)_", p.name)
        if m:
            g[f"XMIDI · {m.group(2).lower()}"].append(p)
    return g


def stats(path):
    try:
        pm = pretty_midi.PrettyMIDI(str(path))
    except Exception:
        return None
    insts = [i for i in pm.instruments if i.notes]
    if not insts:
        return None
    dur = pm.get_end_time()
    if dur <= 1:
        return None
    pitched = [i for i in insts if not i.is_drum]
    notes = [n for i in pitched for n in i.notes]
    fams = {FAMILIES[i.program // 8] for i in pitched}
    roll = pm.get_piano_roll(fs=10)
    sounding = (roll > 0).sum(0)
    poly = sounding[sounding > 0].mean() if (sounding > 0).any() else 0
    return dict(
        dur=dur,
        tracks=len(insts),
        drums=any(i.is_drum for i in insts),
        piano_only=fams == {"Piano"} and not any(i.is_drum for i in insts),
        fams=fams,
        nps=len(notes) / dur,
        poly=poly,
    )


def main():
    parser = argparse.ArgumentParser(description="Summarize MIDI datasets by genre.")
    parser.add_argument("sample", type=int, nargs="?", default=200, help="files per group (default: 200)")
    parser.add_argument("--root", type=Path, default=ROOT, help="raw dataset directory (default: %(default)s)")
    args = parser.parse_args()
    if args.sample < 1:
        parser.error("sample must be positive")
    g = groups(args.root)
    if not g:
        parser.error(f"No matching MIDI files found under {args.root}. "
                     "Follow the README setup for pop909/POP909/001/001.mid and "
                     "xmidi_subset/XMIDI_<mood>_<genre>_*.midi, or set --root to the raw data directory.")
    rng = random.Random(0)
    jobs = {k: rng.sample(v, min(args.sample, len(v))) for k, v in g.items()}
    with ProcessPoolExecutor() as ex:
        res = {k: [r for r in ex.map(stats, v, chunksize=8) if r] for k, v in jobs.items()}

    print(f"| Dataset · genre | Files | Parsed sample | Median min | Tracks | Drums % | Piano-only % | Notes/s | Polyphony | Top instrument families |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k in sorted(g, key=lambda k: (k.split(" · ")[0], -len(g[k]))):
        r = res[k]
        if not r:
            print(f"| {k} | {len(g[k])} | 0 | | | | | | | |")
            continue
        fam = Counter(f for x in r for f in x["fams"])
        top = ", ".join(f"{f} {100 * c // len(r)}%" for f, c in fam.most_common(3))
        print(f"| {k} | {len(g[k])} | {len(r)} | {np.median([x['dur'] for x in r]) / 60:.1f} | "
              f"{np.median([x['tracks'] for x in r]):.0f} | {100 * np.mean([x['drums'] for x in r]):.0f} | "
              f"{100 * np.mean([x['piano_only'] for x in r]):.0f} | {np.median([x['nps'] for x in r]):.1f} | "
              f"{np.median([x['poly'] for x in r]):.1f} | {top} |")


if __name__ == "__main__":
    main()
