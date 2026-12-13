import argparse
import gc
import json
import re
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pretty_midi
import torch
from filelock import FileLock, Timeout

from mst.benchmark import clip_hashes, digest, plan_pairs, provenance, publish, reusable, write_json, write_text
from mst.conditioned import StyledLM, checkpoint_dir
from mst.encoder import load as load_encoder
from mst.encoder_data import WindowDataset
from mst.evaluate_encoder import handcrafted
from mst.g2g import busiest_window, write_midi
from mst.instruments import GENRES, palette, reference_palette
from mst.melody import (bars_to_seconds, clip_part, controls_clip, default_start, find_bass, find_melody,
                        song_tempo, source_clip, tempo_resolution)
from mst.metrics import content_scores
from mst.rolls import BAR, WINDOW, scoring_roll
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


def genre_of(path, fallback=None):
    match = re.match(r"XMIDI_[^_]+_([^_]+)_", Path(path).name)
    genre = match.group(1).lower() if match else None
    if genre not in GENRES:
        genre = fallback
    if genre not in GENRES:
        raise ValueError(f"{path}: specify --reference-genre for a reference without a known XMIDI genre")
    return genre


def pick_references(rolls, midi_dir, genres, per_genre, *, split="test", bars=8):
    with np.load(rolls) as d:
        names = d["path" if "path" in d else "name"][d["split"] == split]
    chosen = []
    for g in genres:
        ranked = []
        for n in sorted(x for x in names if genre_of(x) == g):
            pm = pretty_midi.PrettyMIDI(str(Path(midi_dir) / n))
            length = bars_to_seconds(pm, bars)
            clip = source_clip(pm, busiest_window(pm, length), length)
            busy = sum(len(i.notes) > 8 for i in clip.instruments)
            ranked.append((-busy, n))
            if len(ranked) >= 12:
                break
        chosen += [str(Path(midi_dir) / n) for _, n in sorted(ranked)[:per_genre]]
    return chosen


def retime(pm, tempo):
    source_tempo = song_tempo(pm)
    if source_tempo == tempo:
        return pm
    out = pretty_midi.PrettyMIDI(initial_tempo=tempo, resolution=tempo_resolution(pm.resolution, source_tempo, tempo))
    out.instruments = pm.instruments
    return out


def prepare(out, inputs):
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        meta = _prepare(stage, inputs)
        stage.replace(out)
    return meta


def _prepare(out, inputs):
    song, reference, genre, bars = (inputs[k] for k in ("song", "reference", "genre", "bars"))
    pm = pretty_midi.PrettyMIDI(song)
    melody = find_melody(pm)
    start, length = default_start(pm, melody), bars_to_seconds(pm, bars)
    lead, bass_program = GENRES[genre]["lead"], GENRES[genre]["bass"]
    source_clip(pm, start, length).write(str(out / "source.mid"))
    source_clip(pm, start, length, exclude=[melody]).write(str(out / "content.mid"))
    parts = [clip_part(melody.notes, start, length, lead, "melody"),
             clip_part(find_bass(pm, melody), start, length, bass_program, "bass")]
    controls_clip(parts, song_tempo(pm), pm.resolution).write(str(out / "controls.mid"))
    ref = pretty_midi.PrettyMIDI(reference)
    ref_len = bars_to_seconds(ref, bars)
    source_clip(ref, busiest_window(ref, ref_len), ref_len).write(str(out / "style.mid"))
    meta = dict(inputs, melody_index=pm.instruments.index(melody), melody_track=melody.name, start=start,
                length=length, tempo=song_tempo(pm), lead=lead, control_programs=[p.program for p in parts if p.notes],
                clips=clip_hashes(out))
    write_json(out / "pair.json", meta)
    return meta


def _roll(path, exclude_program=None):
    pm = pretty_midi.PrettyMIDI(str(path))
    if exclude_program is not None:
        pm.instruments = [i for i in pm.instruments if i.is_drum or i.program != exclude_program]
    return torch.from_numpy(scoring_roll(pm))


@torch.no_grad()
def embed_clip(path, encoder, device, exclude_program=None):
    return encoder(_roll(path, exclude_program)[None].to(device))[0]


def rerank(pairs, encoder_path):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    encoder = load_encoder(encoder_path, device)[0]
    for d, meta in pairs:
        candidates = [d / f"ref_s{k}.mid" for k in range(SEEDS)]
        if not all(c.exists() for c in candidates):
            continue
        target = embed_clip(d / "style.mid", encoder, device)
        sims = [float(torch.cosine_similarity(embed_clip(c, encoder, device, meta["lead"]), target, dim=0))
                for c in candidates]
        best = int(np.argmax(sims))
        selection = dict(similarities=sims, chosen=best, encoder_sha256=digest(encoder_path), exclude=meta["lead"],
                         candidates=[digest(c) for c in candidates])
        publish(d / "ref_rerank.mid", {**provenance(candidates[best]), "selection": selection},
                lambda stage: shutil.copyfile(candidates[best], stage))


def generate(pairs, systems, conditioned_path, encoder_path, seed, top_p):
    groups = {}
    adapter = None
    for system in dict.fromkeys(systems):
        spec = AMT_SYSTEMS[system]
        settings = dict(sampler="bounded-v4", seed=spec.get("seed", seed), top_p=top_p, model=BASE_MODEL,
                        palette=spec["palette"])
        if spec["model"] == "conditioned":
            if adapter is None:
                adapter = checkpoint_dir(conditioned_path)
                weights = {p: digest(adapter / p) for p in
                           ("config.json", "style.pt", "adapter/adapter_config.json", "adapter/adapter_model.safetensors")}
            settings["model"] = weights
            settings["encoder_sha256"] = digest(encoder_path) if spec["style"] else None
        todo = []
        for d, meta in pairs:
            if not reusable(d / f"{system}.mid", settings):
                todo.append((d, meta))
            elif system == "layered":
                (d / "layers.pt").unlink(missing_ok=True)
        if todo:
            groups.setdefault(spec["model"], []).append((system, settings, todo))

    failures = []
    for key, jobs in groups.items():
        failures.extend(_generate_group(BASE_MODEL if key == "base" else adapter, jobs, encoder_path))
        gc.collect()
    return failures


def _generate_group(model_path, jobs, encoder_path):
    model = load_model(model_path)
    failures = []
    for system, settings, todo in jobs:
        spec = AMT_SYSTEMS[system]
        top_p = settings["top_p"]
        encoder = load_encoder(encoder_path, model.device)[0] if spec["style"] else None
        for d, meta in todo:
            lm = model
            if spec["model"] == "conditioned":
                lm = StyledLM(model, embed_clip(d / "style.mid", encoder, model.device) if spec["style"] else None)
            bass = GENRES[meta["genre"]]["bass"]
            if bass not in meta["control_programs"]:
                bass = None
            allowed = None
            if spec["palette"] == "genre":
                allowed = palette(meta["genre"], meta["lead"], bass)
            elif spec["palette"] in ("reference", "layered"):
                style = pretty_midi.PrettyMIDI(str(d / "style.mid"))
                allowed = reference_palette(style, meta["lead"], bass)
                if not allowed:
                    failures.append(dict(pair=d.name, system=system, reason="no eligible reference instruments"))
                    continue
            torch.manual_seed(settings["seed"])
            t0 = time.time()
            try:
                if spec["palette"] == "layered":
                    order = layer_order(style, allowed)
                    result = arrange_layered(lm, d / "controls.mid", meta["length"], meta["control_programs"],
                                             order, top_p, d / "layers.pt")
                else:
                    result = arrange(lm, d / "controls.mid", meta["length"], meta["control_programs"], allowed, top_p)
            except (TimeoutError, AssertionError) as error:
                reason = "sampling timeout" if isinstance(error, TimeoutError) else "invalid event sequence"
                failures.append(dict(pair=d.name, system=system, reason=reason))
                print(f"{d.name} {system}: {reason}; skipped", flush=True)
                continue
            path = d / f"{system}.mid"
            output = retime(pretty_midi.PrettyMIDI(mido_object=result), meta["tempo"])
            publish(path, settings, lambda stage: output.write(str(stage)))
            if system == "layered":
                (d / "layers.pt").unlink(missing_ok=True)
            print(f"{d.name} {system} {time.time() - t0:.0f}s", flush=True)
    return failures


def run_g2g(pairs):
    from mst.g2g import merged_arrangement
    from mst.g2g_api import transfer
    failures = []
    settings = dict(sampler="external", model="v01_drums", temperature=0.6)
    for d, meta in pairs:
        path = d / "g2g.mid"
        if reusable(path, settings):
            continue
        try:
            content = pretty_midi.PrettyMIDI(str(d / "content.mid"))
            raw = transfer(content, pretty_midi.PrettyMIDI(d / "style.mid"), bars=meta["bars"])
            output = merged_arrangement(d, meta, meta["genre"], raw)
            write_midi(raw, d / "g2g_raw.mid")
            publish(path, settings, lambda stage: output.write(str(stage)))
            scores = content_scores(pretty_midi.PrettyMIDI(d / "source.mid"), pretty_midi.PrettyMIDI(path),
                                    content, [meta["lead"]])
            write_json(d / "g2g_metrics.json", scores)
        except (RuntimeError, ValueError, OverflowError) as e:
            failures.append(dict(pair=d.name, system="g2g", reason=str(e)))
            print(f"{d.name} g2g failed: {e}", flush=True)
            continue
        time.sleep(3)
    return failures


def profile(path, exclude_program=None):
    roll = _roll(path, exclude_program)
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
        accompaniment = pretty_midi.PrettyMIDI(str(d / "content.mid"))
        for system in systems:
            path = d / f"{system}.mid"
            if not path.exists():
                continue
            output = pretty_midi.PrettyMIDI(str(path))
            excluded = meta["control_programs"] if system != "g2g" else [meta["lead"]]
            content = content_scores(source, output, accompaniment, excluded)
            f, ch, roll = profile(path, exclude_program=meta["lead"])
            f, e = (f - mean) / std, enc(roll)
            own = refs[meta["reference"]]
            prof = [cosine(f, refs[r][0]) for r in ref_names]
            encs = [cosine(e, refs[r][2]) for r in ref_names]
            target = ref_names.index(meta["reference"])
            rows.append(dict(
                pair=d.name, system=system, genre=meta["genre"], **content,
                generation=provenance(path),
                pitched_notes_outside_controls=sum(len(i.notes) for i in output.instruments
                                                   if not i.is_drum and i.program not in excluded),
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
    ap.add_argument("--reference-genre", choices=sorted(GENRES), help="genre for references with ordinary filenames")
    ap.add_argument("--genres", nargs="+", default=["rock", "jazz", "classical", "country"])
    ap.add_argument("--per-genre", type=int, default=1)
    ap.add_argument("--midi-dir", default="data/raw/xmidi_subset")
    ap.add_argument("--rolls", default="data/rolls/xmidi_subset.npz")
    ap.add_argument("--encoder", default="checkpoints/style_encoder_subset.pt")
    ap.add_argument("--conditioned", default="checkpoints/amt-style")
    ap.add_argument("--systems", nargs="+", default=["amt_palette", "ref", "ours", "ours_no_style"],
                    help="Local only by default. Explicit g2g sends excerpts to the public Groove2Groove service.",
                    choices=["amt_free", "amt_palette", "ref", "layered", "ours", "ours_no_style", "g2g"])
    ap.add_argument("--bars", type=int, choices=range(1, WINDOW // BAR + 1), default=WINDOW // BAR)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--out", default="outputs/benchmark")
    ap.add_argument("--score-only", action="store_true", help="score saved arrangements without changing them")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lock = FileLock(out / ".benchmark.lock", timeout=0)
    try:
        with lock:
            _run(args, out)
    except Timeout:
        ap.error(f"Another benchmark is using {out}. Choose a separate --out.")
    except ValueError as error:
        ap.error(str(error))


def _run(args, out):
    references = args.references or pick_references(args.rolls, args.midi_dir, args.genres, args.per_genre)
    if not references:
        raise ValueError("Select at least one reference")
    genres = {ref: genre_of(ref, args.reference_genre) for ref in references}
    plan = plan_pairs(args.songs, references, out, args.bars, genres, args.score_only)
    pairs = [(d, meta if "length" in meta else prepare(d, meta)) for d, meta in plan.items()]
    print(f"{len(pairs)} pairs: {len(args.songs)} songs x {len(references)} references", flush=True)
    amt = [x for s in args.systems if s != "g2g" for x in ([f"ref_s{k}" for k in range(SEEDS)] if s == "ref" else [s])]
    if not args.score_only:
        failures = generate(pairs, amt, args.conditioned, args.encoder, args.seed, args.top_p)
        if "ref" in args.systems:
            rerank(pairs, args.encoder)
        if "g2g" in args.systems:
            failures.extend(run_g2g(pairs))
        for failure in failures:
            write_json(out / failure["pair"] / f"{failure['system']}.failure.json", failure)

    rows, n_refs = score(pairs, list(LABELS), args.rolls, args.encoder)
    summary, table = summarise(rows, n_refs)
    failures = [json.loads(path.read_text()) for d, _ in pairs for path in sorted(d.glob("*.failure.json"))
                if not (d / path.name.replace(".failure.json", ".mid")).exists()]
    if failures:
        table += "\nIncomplete comparison:\n" + "\n".join(
            f"- {f['pair']} / {f['system']}: {f['reason']}" for f in failures)
    write_json(out / "results.json", dict(summary=summary, rows=rows, references=references,
                                          scoring_encoder_sha256=digest(args.encoder), failures=failures,
                                          inputs={d.name: meta for d, meta in pairs}))
    write_text(out / "results.md", table + "\n")
    print(table)


if __name__ == "__main__":
    main()
