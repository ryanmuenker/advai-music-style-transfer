import argparse
import json
import math

import numpy as np
import pretty_midi


def _notes(pm, exclude_programs=()):
    return [n for i in pm.instruments if not i.is_drum and i.program not in exclude_programs for n in i.notes]


def _chroma(notes, fs):
    frames = math.ceil(max((n.end for n in notes), default=0) * fs)
    chroma = np.zeros((12, max(1, frames)))
    for note in notes:
        if note.end > note.start:
            chroma[note.pitch % 12, int(note.start * fs):math.ceil(note.end * fs)] += 1
    return chroma


def _smooth(chroma, window, stride):
    kernel = np.ones(window) / window
    full = np.stack([np.convolve(row, kernel, mode="full") for row in chroma])
    return full[:, (window - 1) % stride::stride]


def chroma_similarity(notes_a, notes_b, fs=12, window=24, stride=12):
    a, b = _chroma(notes_a, fs), _chroma(notes_b, fs)
    width = max(1, a.shape[1], b.shape[1])
    a, b = (np.pad(c, [(0, 0), (0, width - c.shape[1])]) for c in (a, b))
    a, b = _smooth(a, window, stride), _smooth(b, window, stride)
    norms = [np.linalg.norm(c, axis=0) for c in (a, b)]
    active = (norms[0] > 1e-9) | (norms[1] > 1e-9)
    if not active.any():
        return 0.0
    a = np.divide(a, norms[0], out=np.zeros_like(a), where=norms[0] > 1e-9)
    b = np.divide(b, norms[1], out=np.zeros_like(b), where=norms[1] > 1e-9)
    return float((a * b).sum() / active.sum())


def content_scores(source_pm, output_pm, source_accomp, control_programs=()):
    return {
        "content": chroma_similarity(_notes(source_pm), _notes(output_pm)),
        "harmony_generated": chroma_similarity(_notes(source_accomp), _notes(output_pm, control_programs)),
    }


def main():
    ap = argparse.ArgumentParser(description="Chroma similarity between a source clip and a transferred output")
    ap.add_argument("source")
    ap.add_argument("output")
    ap.add_argument("--content", required=True, help="prepared source accompaniment MIDI (content.mid)")
    ap.add_argument("--exclude-programs", type=int, nargs="*", default=[],
                    help="output programs copied from the source (melody/bass controls)")
    args = ap.parse_args()
    scores = content_scores(pretty_midi.PrettyMIDI(args.source), pretty_midi.PrettyMIDI(args.output),
                            pretty_midi.PrettyMIDI(args.content), args.exclude_programs)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
