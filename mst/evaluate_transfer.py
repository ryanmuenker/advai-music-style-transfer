import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pretty_midi
import torch

from mst.conditioned import StyledLM
from mst.encoder import load as load_encoder
from mst.encoder_data import WindowDataset
from mst.evaluate_encoder import handcrafted
from mst.g2g import busiest_window
from mst.instruments import GENRES, palette, reference_palette
from mst.melody import (bars_to_seconds, clip_part, controls_clip, default_start, find_bass, find_melody,
                        song_tempo, source_clip)
from mst.metrics import content_scores
from mst.rolls import song_notes, window
from mst.transfer import BASE_MODEL, arrange, arrange_layered, layer_order, load_model

SEEDS = 3
AMT_SYSTEMS = {
    "amt_free": dict(model="base", palette=None, style=False),
    "amt_palette": dict(model="base", palette="genre", style=False),
    **{f"ref_s{k}": dict(model="base", palette="reference", style=False, seed=k) for k in range(SEEDS)},
    "layered": dict(model="base", palette="layered", style=False),
    "ours_no_style": dict(model="conditioned", palette=None, style=False),
    "ours": dict(model="conditioned", palette=None, style=True),
}
LABELS = {
    "amt_free": "Pretrained AMT, no style input",
    "amt_palette": "Pretrained AMT + genre instrument list",
    "ours_no_style": "Learned conditioning, style removed",
    "ours": "Learned conditioning (additive + LoRA)",
    "ref_s0": "Reference instruments as allowed set",
    "ref_rerank": "Allowed set + encoder reranking (best of 3)",
    "layered": "Layered: one reference instrument at a time",
    "g2g": "Groove2Groove",
}


def genre_of(path):
    return re.match(r"XMIDI_[^_]+_([^_]+)_", Path(path).name).group(1).lower()


def pick_references(rolls, midi_dir, genres, per_genre):
    d = np.load(rolls)
    names = [n for n, s in zip(d["name"], d["split"]) if s == "test"]
    chosen = []
    for g in genres:
        ranked = []
        for n in sorted(x for x in names if genre_of(x) == g):
            pm = pretty_midi.PrettyMIDI(str(Path(midi_dir) / n))
            start = busiest_window(pm, bars_to_seconds(pm, 8))
            clip = source_clip(pm, start, bars_to_seconds(pm, 8))
            busy = sum(len(i.notes) > 8 for i in clip.instruments)
            ranked.append((-busy, n))
            if len(ranked) >= 12:
                break
        chosen += [str(Path(midi_dir) / n) for _, n in sorted(ranked)[:per_genre]]
    return chosen


def retime(pm, tempo):
    out = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    out.instruments = pm.instruments
    return out


def prepare(song, reference, out, bars):
    out.mkdir(parents=True, exist_ok=True)
    pm = pretty_midi.PrettyMIDI(song)
    melody = find_melody(pm)
    start, length = default_start(pm, melody), bars_to_seconds(pm, bars)
    genre = genre_of(reference)
    lead, bass_program = GENRES[genre]["lead"], GENRES[genre]["bass"]
    source_clip(pm, start, length).write(str(out / "source.mid"))
    source_clip(pm, start, length, exclude=[melody]).write(str(out / "content.mid"))
    parts = [clip_part(melody.notes, start, length, lead, "melody"),
             clip_part(find_bass(pm, melody), start, length, bass_program, "bass")]
    controls_clip(parts).write(str(out / "controls.mid"))
    ref = pretty_midi.PrettyMIDI(reference)
    ref_len = bars_to_seconds(ref, bars)
    source_clip(ref, busiest_window(ref, ref_len), ref_len).write(str(out / "style.mid"))
    meta = dict(song=song, reference=reference, genre=genre, melody_track=melody.name, start=start, length=length,
                bars=bars, tempo=song_tempo(pm), lead=lead, control_programs=[p.program for p in parts if p.notes])
    (out / "pair.json").write_text(json.dumps(meta, indent=2))
    return meta


@torch.no_grad()
def embed_clip(path, encoder, device):
    notes = song_notes(pretty_midi.PrettyMIDI(str(path)))
    return encoder(torch.from_numpy(window(notes, 0))[None].to(device))[0]


def rerank(pairs, encoder_path):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    encoder = load_encoder(encoder_path, device)[0]
    for d, meta in pairs:
        candidates = [d / f"ref_s{k}.mid" for k in range(SEEDS)]
        if not all(c.exists() for c in candidates):
            continue
        target = embed_clip(d / "style.mid", encoder, device)
        sims = [float(torch.cosine_similarity(embed_clip(c, encoder, device), target, dim=0)) for c in candidates]
        best = int(np.argmax(sims))
        (d / "ref_rerank.mid").write_bytes(candidates[best].read_bytes())
        (d / "rerank.json").write_text(json.dumps({"similarities": sims, "chosen": best}))


def generate(pairs, systems, conditioned_path, encoder_path, seed, top_p):
    loaded = {}
    for system in systems:
        spec = AMT_SYSTEMS[system]
        todo = [(d, m) for d, m in pairs if not (d / f"{system}.mid").exists()]
        if not todo:
            continue
        key = spec["model"]
        if key not in loaded:
            loaded.clear()
            loaded[key] = load_model(BASE_MODEL if key == "base" else conditioned_path)
        model = loaded[key]
        encoder = load_encoder(encoder_path, model.device)[0] if spec["style"] else None
        for d, meta in todo:
            lm = model
            if key == "conditioned":
                lm = StyledLM(model, embed_clip(d / "style.mid", encoder, model.device) if spec["style"] else None)
            bass = GENRES[meta["genre"]]["bass"]
            allowed = {"genre": lambda: palette(meta["genre"], meta["lead"], bass),
                       "reference": lambda: reference_palette(pretty_midi.PrettyMIDI(str(d / "style.mid")), meta["lead"], bass),
                       "layered": lambda: reference_palette(pretty_midi.PrettyMIDI(str(d / "style.mid")), meta["lead"], bass),
                       None: lambda: None}[spec["palette"]]()
            torch.manual_seed(spec.get("seed", seed))
            t0 = time.time()
            try:
                if spec["palette"] == "layered":
                    order = layer_order(pretty_midi.PrettyMIDI(str(d / "style.mid")), allowed)
                    result = arrange_layered(lm, d / "controls.mid", meta["length"], meta["control_programs"],
                                             order, top_p, d / "layers.pt")
                else:
                    result = arrange(lm, d / "controls.mid", meta["length"], meta["control_programs"], allowed, top_p)
            except AssertionError:
                print(f"{d.name} {system} produced an invalid event sequence; skipped", flush=True)
                continue
            tmp = d / f"{system}.tmp.mid"
            result.save(str(tmp))
            retime(pretty_midi.PrettyMIDI(str(tmp)), meta["tempo"]).write(str(d / f"{system}.mid"))
            tmp.unlink()
            if system == "layered":
                (d / "layers.pt").unlink()
            print(f"{d.name} {system} {time.time() - t0:.0f}s", flush=True)


def run_g2g(pairs):
    from types import SimpleNamespace

    from mst.g2g import merge
    from mst.g2g_api import transfer
    for d, meta in pairs:
        if (d / "g2g.mid").exists():
            continue
        try:
            raw = transfer(pretty_midi.PrettyMIDI(str(d / "content.mid")), pretty_midi.PrettyMIDI(str(d / "style.mid")))
        except RuntimeError as e:
            print(f"{d.name} g2g failed: {e}", flush=True)
            continue
        raw.write(str(d / "g2g_raw.mid"))
        merge(SimpleNamespace(pair_dir=str(d), genre=meta["genre"]))
        time.sleep(3)


def profile(path, exclude_program=None):
    pm = pretty_midi.PrettyMIDI(str(path))
    if exclude_program is not None:
        pm.instruments = [i for i in pm.instruments if i.is_drum or i.program != exclude_program]
    notes = song_notes(pm)
    roll = torch.from_numpy(window(notes, 0))
    feats, _, _ = handcrafted([(roll, 0, 0)])
    channels = set(np.flatnonzero((roll == 1).sum((1, 2)).numpy() >= 4).tolist())
    return feats[0], channels, roll


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def score(pairs, systems, rolls, encoder_path):
    stats = handcrafted(WindowDataset(rolls, "valid", per_song=1))[0]
    mean, std = stats.mean(0), stats.std(0) + 1e-6
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    encoder = load_encoder(encoder_path, device)[0]

    def enc(roll):
        with torch.no_grad():
            return encoder(roll[None].to(device))[0].cpu().numpy()

    refs = {}
    for d, meta in pairs:
        if meta["reference"] not in refs:
            f, ch, roll = profile(d / "style.mid")
            refs[meta["reference"]] = ((f - mean) / std, ch, enc(roll))
    ref_names = list(refs)
    rows = []
    for d, meta in pairs:
        source = pretty_midi.PrettyMIDI(str(d / "source.mid"))
        for system in systems:
            path = d / f"{system}.mid"
            if not path.exists():
                continue
            output = pretty_midi.PrettyMIDI(str(path))
            content = content_scores(source, output, meta["melody_track"], meta["control_programs"]
                                     if system != "g2g" else [meta["lead"]])
            f, ch, roll = profile(path, exclude_program=meta["lead"])
            f, e = (f - mean) / std, enc(roll)
            own = refs[meta["reference"]]
            prof = [cosine(f, refs[r][0]) for r in ref_names]
            encs = [cosine(e, refs[r][2]) for r in ref_names]
            target = ref_names.index(meta["reference"])
            rows.append(dict(
                pair=d.name, system=system, genre=meta["genre"], **content,
                notes=sum(len(i.notes) for i in output.instruments),
                instrument_overlap=len(ch & own[1]) / max(1, len(ch | own[1])),
                profile_similarity=prof[target], profile_retrieval=float(int(np.argmax(prof)) == target),
                encoder_similarity=encs[target], encoder_retrieval=float(int(np.argmax(encs)) == target),
            ))
    return rows, len(ref_names)


def summarise(rows, n_refs):
    metrics = ["content", "harmony_generated", "instrument_overlap", "profile_similarity", "profile_retrieval",
               "encoder_similarity", "encoder_retrieval"]
    lines = ["| System | n | " + " | ".join(m.replace("_", " ") for m in metrics) + " |",
             "|---|---|" + "---|" * len(metrics)]
    summary = {}
    for system in LABELS:
        sub = [r for r in rows if r["system"] == system]
        if not sub:
            continue
        summary[system] = {m: float(np.mean([r[m] for r in sub])) for m in metrics} | {"n": len(sub)}
        lines.append(f"| {LABELS[system]} | {len(sub)} | " + " | ".join(f"{summary[system][m]:.3f}" for m in metrics) + " |")
    lines.append(f"\nRetrieval chance = {1 / n_refs:.3f} ({n_refs} references).")
    return summary, "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Compare style-transfer systems on (song, reference) pairs")
    ap.add_argument("--songs", nargs="+", required=True)
    ap.add_argument("--references", nargs="*", help="reference MIDIs; picked from the XMIDI test split if omitted")
    ap.add_argument("--genres", nargs="+", default=["rock", "jazz", "classical", "country"])
    ap.add_argument("--per-genre", type=int, default=1)
    ap.add_argument("--midi-dir", default="data/raw/xmidi_subset")
    ap.add_argument("--rolls", default="data/rolls/xmidi_subset.npz")
    ap.add_argument("--encoder", default="checkpoints/style_encoder_subset.pt")
    ap.add_argument("--conditioned", default="checkpoints/amt-style")
    ap.add_argument("--systems", nargs="+", default=["g2g", "amt_palette", "ref", "ours", "ours_no_style"],
                    choices=["amt_free", "amt_palette", "ref", "layered", "ours", "ours_no_style", "g2g"])
    ap.add_argument("--bars", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--out", default="outputs/bounded")
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    references = args.references or pick_references(args.rolls, args.midi_dir, args.genres, args.per_genre)
    pairs = []
    for song in args.songs:
        for ref in references:
            d = out / f"{Path(song).stem}__{Path(ref).stem}"
            meta = json.loads((d / "pair.json").read_text()) if (d / "pair.json").exists() else prepare(song, ref, d, args.bars)
            pairs.append((d, meta))
    print(f"{len(pairs)} pairs: {len(args.songs)} songs x {len(references)} references", flush=True)
    amt = [x for s in args.systems if s != "g2g" for x in ([f"ref_s{k}" for k in range(SEEDS)] if s == "ref" else [s])]
    if not args.score_only:
        if "g2g" in args.systems:
            run_g2g(pairs)
        generate(pairs, amt, args.conditioned, args.encoder, args.seed, args.top_p)
    rerank(pairs, args.encoder)

    rows, n_refs = score(pairs, list(LABELS), args.rolls, args.encoder)
    summary, table = summarise(rows, n_refs)
    (out / "results.json").write_text(json.dumps({"summary": summary, "rows": rows, "references": references,
                                                "sampler": "bounded", "seed": args.seed, "top_p": args.top_p}, indent=2))
    (out / "results.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
