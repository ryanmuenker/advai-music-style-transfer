import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pretty_midi

from mst.benchmark import write_json
from mst.instruments import GENRES
from mst.melody import bars_to_seconds, clip_part, controls_clip, default_start, find_melody, song_tempo, source_clip
from mst.metrics import content_scores


def write_midi(pm, path):
    path = Path(path)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            pm.write(tmp)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def busiest_window(pm, length):
    def richness(start):
        counts = [sum(start <= n.start < start + length for n in i.notes) for i in pm.instruments]
        return (sum(c > 8 for c in counts), sum(counts))
    return float(max(pm.get_downbeats()[::4], key=richness))


def prepare(args):
    out = Path(args.out).resolve()
    inputs = [Path(p).resolve(strict=True) for p in (args.song, args.reference)]
    for name in ("source.mid", "content.mid", "style.mid", "controls.mid", "pair.json",
                 "g2g_raw.mid", "g2g.mid", "g2g_metrics.json"):
        dest = out / name
        if dest.exists() and any(dest.samefile(p) for p in inputs):
            raise ValueError(f"{dest} would overwrite an input; choose a different --out")
    song = pretty_midi.PrettyMIDI(args.song)
    melody = find_melody(song, args.melody_track)
    start = args.start if args.start is not None else default_start(song, melody)
    length = bars_to_seconds(song, args.bars)
    ref = pretty_midi.PrettyMIDI(args.reference)
    ref_len = bars_to_seconds(ref, args.bars)
    ref_start = args.ref_start if args.ref_start is not None else busiest_window(ref, ref_len)
    lead = clip_part(melody.notes, start, length, melody.program, "melody")
    controls = controls_clip([lead], song_tempo(song), song.resolution)
    out.mkdir(parents=True, exist_ok=True)
    write_midi(source_clip(song, start, length), out / "source.mid")
    write_midi(source_clip(song, start, length, exclude=[melody]), out / "content.mid")
    write_midi(source_clip(ref, ref_start, ref_len), out / "style.mid")
    write_midi(controls, out / "controls.mid")

    meta = {"song": str(inputs[0]), "reference": str(inputs[1]), "melody_track": melody.name,
            "melody_index": song.instruments.index(melody),
            "start": start, "length": length, "ref_start": ref_start, "bars": args.bars}
    write_json(out / "pair.json", meta)
    print(json.dumps(meta))


def merged_arrangement(pair_dir, meta, genre, raw):
    controls_path = pair_dir / "controls.mid"
    if not controls_path.is_file():
        raise ValueError("missing prepared melody; run mst.g2g prepare again before merging")
    controls = pretty_midi.PrettyMIDI(controls_path)
    melody = find_melody(controls, "melody")
    lead = GENRES[genre]["lead"] if genre else melody.program
    raw_tempo = float(raw.get_tempo_changes()[1][0])
    stretch = meta["length"] / (meta["bars"] * 4 * 60.0 / raw_tempo)
    output = pretty_midi.PrettyMIDI(initial_tempo=raw_tempo / stretch, resolution=max(raw.resolution, controls.resolution))
    for inst in raw.instruments:
        if inst.program == lead and not inst.is_drum:
            continue
        part = pretty_midi.Instrument(program=inst.program, is_drum=inst.is_drum)
        part.notes = [pretty_midi.Note(n.velocity, n.pitch, n.start * stretch, n.end * stretch) for n in inst.notes]
        output.instruments.append(part)
    if not any(i.notes for i in output.instruments):
        raise ValueError("Groove2Groove returned no accompaniment after lead exclusion")
    melody.program = lead
    output.instruments.append(melody)
    return output


def merge(args):
    pair_dir = Path(args.pair_dir)
    meta = json.loads((pair_dir / "pair.json").read_text())
    raw = pretty_midi.PrettyMIDI(str(pair_dir / "g2g_raw.mid"))
    output = merged_arrangement(pair_dir, meta, args.genre, raw)
    lead = output.instruments[-1].program
    write_midi(output, pair_dir / "g2g.mid")

    source = pretty_midi.PrettyMIDI(str(pair_dir / "source.mid"))
    content = pretty_midi.PrettyMIDI(str(pair_dir / "content.mid"))
    scores = content_scores(source, pretty_midi.PrettyMIDI(str(pair_dir / "g2g.mid")), content, [lead])
    write_json(pair_dir / "g2g_metrics.json", scores)
    print(json.dumps(scores))


def main():
    ap = argparse.ArgumentParser(description="Prepare Groove2Groove inputs and merge its output with the melody")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="write content.mid (accompaniment), style.mid (reference), source.mid")
    p.add_argument("song")
    p.add_argument("reference")
    p.add_argument("--out", required=True)
    p.add_argument("--bars", type=int, default=8)
    p.add_argument("--start", type=float)
    p.add_argument("--ref-start", type=float)
    p.add_argument("--melody-track", help="track index or unique name; auto-detected if omitted")
    p.set_defaults(fn=prepare)
    m = sub.add_parser("merge", help="add the source melody back onto g2g_raw.mid and score it")
    m.add_argument("pair_dir")
    m.add_argument("--genre", choices=sorted(GENRES), help="re-voice the melody with this genre's lead")
    m.set_defaults(fn=merge)
    args = ap.parse_args()
    try:
        args.fn(args)
    except ValueError as error:
        ap.error(str(error))


if __name__ == "__main__":
    main()
