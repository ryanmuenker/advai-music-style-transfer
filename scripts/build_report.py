"""Export both final reports from the archived metrics and figures (no model required)."""

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from statistics import fmean


DOCS = Path(__file__).resolve().parents[1] / "docs"
MAIN = ("amt_palette", "layered", "g2g")
SECONDARY = ("ours_no_style", "ours", "ref_s0", "ref_rerank")
LABEL = {
    "amt_palette": "Genre list",
    "layered": "Layered",
    "g2g": "Groove2Groove",
    "ours_no_style": "Null style",
    "ours": "Embedding",
    "ref_s0": "Reference list",
    "ref_rerank": "Rerank (3)",
}


def load(name):
    return json.loads((DOCS / name).read_text(encoding="utf-8"))


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(cells) + " |"

    return "\n".join([line(headers), line([":---"] + ["---:"] * (len(headers) - 1)),
                      *(line(cells) for cells in rows)])


def _archive_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _verify_generation(pair, system, generation, data, audit):
    if system == "g2g":
        expected = dict(sampler="external", model="v01_drums", temperature=0.6)
    else:
        adapted = system in ("ours", "ours_no_style")
        expected = dict(sampler="bounded-v2" if adapted else "bounded", top_p=0.95, seed=0,
                        palette={"amt_palette": "genre", "layered": "layered", "ref_s0": "reference",
                                 "ref_rerank": "reference"}.get(system))
        if adapted:
            expected.update(model={"style.pt": audit["adapter_sha256"],
                                   "adapter/adapter_model.safetensors": audit["lora_sha256"],
                                   "config.json": "7c67241724484716f03b9c2e02b4fa5744cde9383017a96f7c7787e59cb8c8d0",
                                   "adapter/adapter_config.json": "c99b1eb83df4b38cf5b1760e280513488f71bacf35b3ddc0f690fb8a7dc2112b"},
                            encoder_sha256=audit["encoder_sha256"] if system == "ours" else None)
        else:
            expected["model"] = "stanford-crfm/music-small-800k"
        if system == "ref_rerank":
            selection = generation.get("selection", {})
            candidates = selection.get("candidates", [])
            similarities = selection.get("similarities", [])
            chosen = selection.get("chosen")
            if (len(candidates) != 3 or len(similarities) != 3 or chosen != similarities.index(max(similarities))
                    or candidates[chosen] != generation.get("midi_sha256")
                    or selection.get("encoder_sha256") != audit["encoder_sha256"]
                    or selection.get("exclude") != data["inputs"][pair]["lead"]):
                raise ValueError(f"{pair}: reranking and scoring settings differ")
            expected["seed"] = chosen
    for key, value in expected.items():
        if key not in generation or generation[key] != value:
            raise ValueError(f"{pair}: {system} {key} differs from the reported experiment")


def transfer_fields(data):
    if data.get("failures"):
        raise ValueError("Incomplete benchmark; resolve recorded failures before export")
    audit = load("results/revalidation.json")
    if data.get("scoring_encoder_sha256") != audit["encoder_sha256"]:
        raise ValueError("Scoring encoder differs from the evaluated checkpoint")
    inputs = data["inputs"]
    if any(meta.get("bars") != 8 for meta in inputs.values()):
        raise ValueError("The reported experiment requires eight bars")
    if _archive_hash(inputs) != "a5b20ed282d51543d427d2359dea7b679269fcfa935314744193867111ede438":
        raise ValueError("Source, reference or prepared clip metadata differs from the archived experiment")
    if set(data["references"]) != {meta["reference"] for meta in inputs.values()}:
        raise ValueError("References do not match the archived inputs")
    refs = {Path(path).stem for path in data["references"]}
    if len(refs) != 4:
        raise ValueError("The final benchmark requires four distinct reference files.")
    pairs = sorted(f"{source}__{ref}" for source in ("001", "002") for ref in refs)
    subset = [p for p in pairs if p.startswith("001__")]
    rows = {system: {} for system in MAIN + SECONDARY}
    for row in data["rows"]:
        system, pair = row["system"], row["pair"]
        if system in rows:
            generation = row.get("generation", {})
            if pair not in inputs or row["genre"] != inputs[pair]["genre"]:
                raise ValueError(f"{pair}: unexpected pair or genre")
            _verify_generation(pair, system, generation, data, audit)
            if pair in rows[system]:
                raise ValueError(f"Duplicate {system} result for {pair}")
            rows[system][pair] = row
    for system, indexed in rows.items():
        expected = set(pairs if system in MAIN else subset)
        if indexed.keys() != expected:
            raise ValueError(f"{system}: final pair IDs do not match benchmark; "
                             f"missing={sorted(expected - indexed.keys())}, extra={sorted(indexed.keys() - expected)}")

    recordings = sorted((pair, system, row["generation"].get("midi_sha256"))
                        for system, indexed in rows.items() for pair, row in indexed.items())
    if _archive_hash(recordings) != "9307dc048430f35556e124ea36005c144a30b9885c753562b845d5a1257036e7":
        raise ValueError("Arrangements differ from the recordings used for the timing audit and figures")

    pilot = load("results/pilot.json")
    original = {s: {r["pair"]: r for r in pilot["rows"] if r["system"] == s} for s in MAIN}
    completed = sorted(original["layered"])
    if len(completed) != 3 or not set(completed).issubset(subset):
        raise ValueError("Expected the three completed pilot pairs for song 001")

    def pilot_metrics(system, source, label):
        return [label] + [f"{fmean(source[system][p][metric] for p in completed):.3f}"
                          for metric in ("harmony_generated", "instrument_overlap")]

    def mean(system, metric, group=pairs):
        return fmean(rows[system][p][metric] for p in group)

    def hits(system, metric, group=pairs):
        return sum(int(rows[system][p][metric]) for p in group)

    def main_metrics(system):
        return [LABEL[system]] + [f"{mean(system, metric):.3f}" for metric in
                                 ("content", "harmony_generated", "instrument_overlap", "profile_similarity")]

    def matching(system):
        return [LABEL[system], f"{hits(system, 'profile_retrieval')}/8", f"{mean(system, 'encoder_similarity'):.3f}",
                f"{hits(system, 'encoder_retrieval')}/8"]

    def ablation(system):
        return [LABEL[system], f"{mean(system, 'harmony_generated', subset):.3f}",
                f"{mean(system, 'instrument_overlap', subset):.3f}",
                f"{hits(system, 'profile_retrieval', subset)}/4", f"{hits(system, 'encoder_retrieval', subset)}/4"]

    wins = sum(rows["layered"][p]["instrument_overlap"] > rows["amt_palette"][p]["instrument_overlap"] for p in pairs)
    return {
        "pilot_table": table(["System and sampler", "Accomp. chroma", "Overlap"], (
            pilot_metrics("amt_palette", original, "Genre list, original"),
            pilot_metrics("layered", original, "Layered, original"),
            pilot_metrics("amt_palette", rows, "Genre list, bounded"),
            pilot_metrics("layered", rows, "Layered, bounded"),
            pilot_metrics("g2g", rows, "Groove2Groove"))),
        "main_table": table(["System", "Full chroma", "Accomp. chroma", "Overlap", "Profile cosine"],
                            map(main_metrics, MAIN)),
        "main_style_table": table(["System", "Profile hits", "Encoder cosine", "Encoder hits"], map(matching, MAIN)),
        "ablation_table": table(["System", "Accomp. chroma", "Overlap", "Profile hits", "Encoder hits"],
                                map(ablation, (*SECONDARY, "layered"))),
        "abstract_result": (f"On eight matched song/reference pairs, mean instrument-group overlap was "
                            f"{mean('layered', 'instrument_overlap'):.3f} for layered reference-guided generation, "
                            f"{mean('amt_palette', 'instrument_overlap'):.3f} for a hand-written genre list and "
                            f"{mean('g2g', 'instrument_overlap'):.3f} for the paired-data Groove2Groove baseline."),
        "main_readout": (f"Layering gave higher instrument-group overlap than the genre list on {wins} of eight pairs. "
                         f"Using the handcrafted profile, the intended reference was identified in "
                         f"{hits('layered', 'profile_retrieval')} of eight layered outputs versus "
                         f"{hits('amt_palette', 'profile_retrieval')} of eight genre-list outputs. "
                         f"The corresponding count for Groove2Groove was {hits('g2g', 'profile_retrieval')}. "
                         f"On the more demanding generated-accompaniment chroma test, layered AMT scored "
                         f"{mean('layered', 'harmony_generated'):.3f} against Groove2Groove's "
                         f"{mean('g2g', 'harmony_generated'):.3f}. Chroma tests pitch-class content, not rhythm."),
        "ablation_readout": (f"The learned embedding and null style produced "
                             f"{hits('ours', 'profile_retrieval', subset)} and "
                             f"{hits('ours_no_style', 'profile_retrieval', subset)} correct profile identifications, "
                             f"respectively, from four attempts. Mean profile cosine was "
                             f"{mean('ours', 'profile_similarity', subset):.3f} with the embedding and "
                             f"{mean('ours_no_style', 'profile_similarity', subset):.3f} without it. "
                             f"For the reference-list sampler, reranking changed encoder hits from "
                             f"{hits('ref_s0', 'encoder_retrieval', subset)} to "
                             f"{hits('ref_rerank', 'encoder_retrieval', subset)}, but its accompaniment chroma "
                             f"changed from {mean('ref_s0', 'harmony_generated', subset):.3f} to "
                             f"{mean('ref_rerank', 'harmony_generated', subset):.3f}."),
    }


def _experiment_fields():
    def archived(name, expected):
        data = load(f"results/{name}.json")
        if _archive_hash(data) != expected:
            raise ValueError(f"{name}: results differ from the experiment described in the report")
        return data

    rhythm = archived("rhythm", "101e2649a6a2bfdae808b0c3a23729b9defebdd8b2c749f2c9dbf172269be8f3")["summary"]
    sweep = archived("sensitivity", "55a40d05d1d1269b3163c2391a4502177f511d1f9f74d7dbbc7f32c796207842")["summary"]
    runs = archived("temperature", "528ae01d9386615e5ee54e01c17a07bc6deb7e3e1d966433bcb88ef8b1fa7240")["runs"]
    temperatures = {"Initial": [run["initial"] for run in runs]}
    for run in runs:
        for trial in run["trained"]:
            temperatures.setdefault(f"{trial['tau']:.2f}", []).append(trial["retrieval"])
    return {
        "timing_table": table(["System", "Onset", "Other", "ID", "Drums", "Other", "ID"], (
            [LABEL[s], *(value for kind in ("onset", "drum") for value in (
                f"{rhythm[s][kind + '_cosine']:.3f}", f"{rhythm[s][kind + '_cosine_wrong']:.3f}",
                f"{rhythm[s][kind + '_retrieval']:.1%}"))] for s in MAIN)),
        "spacing_table": table(["System", "Density error", "Offbeat error", "IOI", "Other IOI"], (
            [LABEL[s], f"{rhythm[s]['density_error']:.2f}", f"{rhythm[s]['offbeat_error']:.3f}",
             f"{rhythm[s]['ioi_cosine']:.3f}", f"{rhythm[s]['ioi_cosine_wrong']:.3f}"] for s in MAIN)),
        "temperature_table": table(["Temperature", "Seed 0", "Seed 1", "Mean"], (
            [label, *(f"{value:.1%}" for value in (*values, fmean(values)))] for label, values in temperatures.items())),
        "cutoff_table": table(["Top-p", "Empty", "Pitched", "Slots/bar", "Onset", "Chroma", "Time (s)"], (
            [f"{r['top_p']:.2f}", f"{r['silent']}/{r['n']}", f"{r['pitched']}/{r['n']}",
             f"{r['density']:.2f}", f"{r['onset_cosine']:.3f}", f"{r['harmony_generated']:.3f}",
             f"{r['median_seconds']:.2f}"] for r in sweep)),
    }


def report_text():
    transfer = load("results/transfer.json")
    fields = transfer_fields(transfer)
    fields.update(_experiment_fields())
    encoder = load("results/encoder.json")
    history = load("results/conditioning.json")
    demo = load("audio/demo.json")
    trained, random, handmade = encoder["trained encoder"], encoder["random-init encoder"], encoder[
        "handcrafted (instrumentation, density, register)"]
    audit = load("results/revalidation.json")
    first, last = audit["step_0"], audit["step_400"]
    previous = load("results/pre_review/encoder.json")
    fields.update(
        shifted_pct=f"{trained['retrieval_transposed']:.1%}",
        encoder_table=table(["Features", "Genre probe", "Genre kNN", "Same song", "Shifted"], (
            [label, *(f"{metrics[k]:.3f}" for k in ("linear_probe", "knn", "same_song_retrieval", "retrieval_transposed"))]
            for label, metrics in (("Trained", trained), ("Random weights", random), ("Handcrafted", handmade)))),
        encoder_readout=(f"The original test allowed overlap in {audit['previous_overlap']} of "
                         f"{audit['test_songs']} songs. With disjoint passages, shifted retrieval changed from "
                         f"{previous['trained encoder']['retrieval_transposed']:.1%} to "
                         f"{trained['retrieval_transposed']:.1%}. The new selection also moves passages in other "
                         "songs, so this difference is not an estimate of leakage alone. "
                         f"Shifting the queries and candidates reduced trained-encoder retrieval from "
                         f"{trained['same_song_retrieval']:.1%} to {trained['retrieval_transposed']:.1%}. "
                         f"For the random network, retrieval fell from {random['same_song_retrieval']:.1%} "
                         f"to {random['retrieval_transposed']:.1%}."),
        conditioning_readout=(f"On the corrected validation sample, next-token loss fell from "
                              f"{first['valid_loss']:.3f} to {last['valid_loss']:.3f} nats per token "
                              f"({1-last['valid_loss']/first['valid_loss']:.1%} lower). At step 400 the wrong-song "
                              f"difference was {last['style_gap']:+.4f}, compared with {history[-1]['style_gap']:+.4f} "
                              f"under the original sampling rules. Over the opening, the differences were "
                              f"{last['opening_gap_wrong_style']:+.4f} for the wrong song and "
                              f"{last['opening_gap_no_style']:+.4f} for no style, in nats per token."),
        demo_readout=(f"The allowed set switches at {demo['switch_seconds']:.2f} seconds of a "
                      f"{demo['length_seconds']:.2f}-second clip."),
    )
    source = "\n\n".join((DOCS / part).read_text(encoding="utf-8").strip()
                         for part in ("report_part1.md", "report_part2.md"))
    return re.sub(r"\{\{(\w+)\}\}", lambda match: fields[match[1]], source) + "\n"


def main():
    for tool in ("pandoc", "xelatex"):
        if not shutil.which(tool):
            raise SystemExit(f"Install {tool} before building the PDF and DOCX reports.")
    text = report_text()
    for image in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text):
        if not (DOCS / image).is_file():
            raise FileNotFoundError(DOCS / image)
    with tempfile.TemporaryDirectory(dir=DOCS) as tmp:
        exports = []
        for suffix, options in (("docx", []), ("pdf", ["--pdf-engine=xelatex"])):
            output = Path(tmp) / f"MusicStyleTransfer_Final.{suffix}"
            subprocess.run(["pandoc", "--from=markdown", "--standalone", *options, "-o", str(output)],
                           input=text, text=True, encoding="utf-8", cwd=DOCS, check=True)
            exports.append(output)
        for output in exports:
            target = output.replace(DOCS / output.name)
            print(target)


if __name__ == "__main__":
    main()
