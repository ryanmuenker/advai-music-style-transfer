import argparse
import json
import math
import time
from pathlib import Path

import pretty_midi
import requests
from google.protobuf.message import DecodeError

from mst.g2g import write_midi
from mst.vendor.music_pb2 import NoteSequence

API = "https://indexweb.enst.fr:5000/api/v1/style_transfer/{model}/"


def to_sequence(pm):
    ns = NoteSequence(ticks_per_quarter=pm.resolution)
    times, tempi = pm.get_tempo_changes()
    for t, qpm in zip(times, tempi):
        ns.tempos.add(time=float(t), qpm=float(qpm))
    ns.time_signatures.add(time=0, numerator=4, denominator=4)
    for index, inst in enumerate(pm.instruments):
        for n in inst.notes:
            ns.notes.add(pitch=n.pitch, velocity=n.velocity, start_time=n.start, end_time=n.end,
                         program=inst.program, is_drum=inst.is_drum, instrument=index)
            ns.total_time = max(ns.total_time, n.end)
    return ns


def to_midi(ns, bars=8):
    if not ns.notes:
        raise ValueError("empty accompaniment")
    if not ns.tempos or any(not math.isfinite(t.qpm) or t.qpm <= 0 or not math.isfinite(t.time) or t.time < 0
                            for t in ns.tempos):
        raise ValueError("missing or invalid tempo")
    qpm = ns.tempos[0].qpm
    if not 1 <= 60_000_000 / qpm < 2 ** 24:
        raise ValueError("tempo outside the MIDI range")
    pm = pretty_midi.PrettyMIDI(initial_tempo=qpm)
    limit = (bars * 4 + 1 / pm.resolution) * 60 / qpm
    if not 0 <= ns.total_time <= limit or any(t.time > limit for t in ns.tempos):
        raise ValueError("response exceeds requested excerpt")
    tracks = {}
    for n in ns.notes:
        if not (0 <= n.pitch <= 127 and 0 <= n.program <= 127 and 1 <= n.velocity <= 127 and n.instrument >= 0
                and 0 <= n.start_time < n.end_time < math.inf):
            raise ValueError("invalid MIDI note")
        if n.end_time > limit:
            raise ValueError("note exceeds requested excerpt")
        if pm.time_to_tick(n.end_time) <= pm.time_to_tick(n.start_time):
            raise ValueError("note shorter than MIDI resolution")
        key = (n.instrument, n.program, n.is_drum)
        if key not in tracks:
            tracks[key] = pretty_midi.Instrument(program=n.program, is_drum=n.is_drum)
            pm.instruments.append(tracks[key])
        tracks[key].notes.append(pretty_midi.Note(n.velocity, n.pitch, n.start_time, n.end_time))
    return pm


def transfer(content_pm, style_pm, model="v01_drums", temperature=0.6, retries=3, *, bars=8):
    files = {"content_input": to_sequence(content_pm).SerializeToString(),
             "style_input": to_sequence(style_pm).SerializeToString()}
    for attempt in range(retries):
        try:
            r = requests.post(API.format(model=model), files=files,
                              data={"sample": "true", "softmax_temperature": str(temperature)}, timeout=180)
        except requests.RequestException as exc:
            raise RuntimeError(f"Groove2Groove request failed: {exc}") from exc
        if r.status_code == 429:
            if attempt + 1 < retries:
                time.sleep(20 * (attempt + 1))
            continue
        if r.status_code != 200:
            raise RuntimeError(f"Groove2Groove API {r.status_code}: {r.text[:200]}")
        try:
            return to_midi(NoteSequence.FromString(r.content), bars)
        except (DecodeError, ValueError) as exc:
            raise RuntimeError(f"Invalid Groove2Groove response: {exc}") from exc
    raise RuntimeError("Groove2Groove API rate limit")


def main():
    ap = argparse.ArgumentParser(description="Run Groove2Groove through the authors' public demo server")
    ap.add_argument("pair_dir", help="directory from `mst.g2g prepare` (content.mid, style.mid)")
    ap.add_argument("--model", default="v01_drums")
    args = ap.parse_args()
    d = Path(args.pair_dir)
    meta = json.loads((d / "pair.json").read_text())
    out = transfer(pretty_midi.PrettyMIDI(d / "content.mid"), pretty_midi.PrettyMIDI(d / "style.mid"),
                   args.model, bars=meta["bars"])
    write_midi(out, d / "g2g_raw.mid")
    print(d / "g2g_raw.mid", [(i.program, i.is_drum, len(i.notes)) for i in out.instruments])


if __name__ == "__main__":
    main()
