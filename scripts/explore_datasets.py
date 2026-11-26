import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pretty_midi

ROOT = Path(__file__).parent / "datasets"
SAMPLE = int(sys.argv[1]) if len(sys.argv) > 1 else 200
FAMILIES = ["Piano", "Chromatic Perc", "Organ", "Guitar", "Bass", "Strings", "Ensemble", "Brass",
            "Reed", "Pipe", "Synth Lead", "Synth Pad", "Synth FX", "Ethnic", "Percussive", "SFX"]


def midis(d):
    return [p for p in d.rglob("*") if p.suffix.lower() in (".mid", ".midi")]


def groups():
    g = defaultdict(list)
    for p in midis(ROOT / "pop909"):
        if re.fullmatch(r"\d{3}\.mid", p.name):
            g["POP909 · pop"].append(p)
    for p in midis(ROOT / "pijama"):
        g["PiJAMA · jazz"].append(p)
    for p in midis(ROOT / "adl"):
        parts = p.relative_to(ROOT / "adl").parts
        genre = next((x for x in parts if x not in ("midi", "adl-piano-midi")), "?")
        g[f"ADL · {genre}"].append(p)
    for p in midis(ROOT / "xmidi"):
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
    g = groups()
    rng = random.Random(0)
    jobs = {k: rng.sample(v, min(SAMPLE, len(v))) for k, v in g.items()}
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
