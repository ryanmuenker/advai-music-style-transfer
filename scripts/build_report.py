"""Export both final reports from the archived metrics and figures (no model required)."""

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


def transfer_fields(data):
    if data.get("failures"):
        raise ValueError("Incomplete benchmark; resolve recorded failures before export")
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
            samplers = {"external"} if system == "g2g" else {"bounded", "bounded-v2", "bounded-v3"}
            if system in ("ours", "ours_no_style"):
                samplers = {"bounded-v2", "bounded-v3"}
            if generation.get("sampler") not in samplers or not generation.get("midi_sha256"):
                raise ValueError(f"{pair}: unknown or incompatible generation record for {system}")
            if system == "ref_rerank":
                selection = generation.get("selection", {})
                if (selection.get("encoder_sha256") != data["scoring_encoder_sha256"]
                        or selection.get("chosen") != generation.get("seed")
                        or selection.get("exclude") != data["inputs"][pair]["lead"]):
                    raise ValueError(f"{pair}: reranking and scoring settings differ")
            if pair in rows[system]:
                raise ValueError(f"Duplicate {system} result for {pair}")
            rows[system][pair] = row
    for system, indexed in rows.items():
        expected = set(pairs if system in MAIN else subset)
        if indexed.keys() != expected:
            raise ValueError(f"{system}: final pair IDs do not match benchmark; "
                             f"missing={sorted(expected - indexed.keys())}, extra={sorted(indexed.keys() - expected)}")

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
                         f"{mean('g2g', 'harmony_generated'):.3f}. Neither a correct reference match nor a high "
                         "chroma score establishes which arrangement listeners would prefer."),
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


def report_text():
    transfer = load("results/transfer.json")
    fields = transfer_fields(transfer)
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
