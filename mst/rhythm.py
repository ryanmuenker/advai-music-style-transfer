import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

import numpy as np
import pretty_midi

from mst.benchmark import digest, write_json
from mst.rolls import BAR, STEPS_PER_BEAT


class Profile(NamedTuple):
    density: float
    offbeat: float | None
    onset: np.ndarray
    drum: np.ndarray
    ioi: np.ndarray


def profile(pm, bars, exclude_programs=(), *, tempo_override=None):
    if bars < 1:
        raise ValueError('Expected at least one bar')
    steps_per_second = tempo_override * STEPS_PER_BEAT / 60 if tempo_override is not None else None
    hits = np.zeros(bars * BAR, dtype=bool)
    drums = np.zeros_like(hits)
    for inst in pm.instruments:
        if not inst.is_drum and inst.program in exclude_programs:
            continue
        for note in inst.notes:
            if steps_per_second is None:
                step = round(pm.time_to_tick(note.start) * STEPS_PER_BEAT / pm.resolution)
            else:
                step = round(note.start * steps_per_second)
            if 0 <= step < len(hits):
                hits[step] = True
                if inst.is_drum:
                    drums[step] = True
    starts = np.flatnonzero(hits)
    offbeat = np.count_nonzero(starts % STEPS_PER_BEAT) / len(starts) if len(starts) else None
    return Profile(len(starts) / bars, offbeat, hits.reshape(bars, BAR).sum(axis=0),
                   drums.reshape(bars, BAR).sum(axis=0), np.bincount(np.diff(starts), minlength=len(hits)))


def _cosine(output, target):
    norm_sq = int(target @ target)
    if not norm_sq:
        return None
    norm = math.sqrt(norm_sq * int(output @ output))
    return float(output @ target) / norm if norm else 0.0


def compare(output, target):
    if output.ioi.size != target.ioi.size:
        raise ValueError('Profiles must span the same number of bars')
    return dict(density=output.density, offbeat=output.offbeat,
                density_error=abs(output.density - target.density),
                offbeat_error=None if output.offbeat is None or target.offbeat is None
                else abs(output.offbeat - target.offbeat),
                onset_cosine=_cosine(output.onset, target.onset), drum_cosine=_cosine(output.drum, target.drum),
                ioi_cosine=_cosine(output.ioi, target.ioi))


def match(output, references, target):
    scores = {name: compare(output, ref) for name, ref in references.items()}
    result = scores.pop(target)
    for metric in ('density_error', 'offbeat_error', 'onset_cosine', 'drum_cosine', 'ioi_cosine'):
        name, kind = metric.split('_')
        value = result[metric]
        wrong = [s[metric] for s in scores.values() if s[metric] is not None]
        retrieval = None
        if value is not None and wrong:
            best = (min if kind == 'error' else max)(value, *wrong)
            retrieval = 0.0
            if math.isclose(value, best, abs_tol=1e-12):
                retrieval = 1 / (1 + sum(math.isclose(v, best, abs_tol=1e-12) for v in wrong))
        result[f'{metric}_wrong'] = fmean(wrong) if retrieval is not None else None
        result[f'{name}_retrieval'] = retrieval
    result['drum_attacks'] = int(output.drum.sum())
    result['drum_cosine_both'] = result['drum_cosine'] if result['drum_attacks'] else None
    return result


def _summarise(rows):
    summary = dict(n=len(rows), support={})
    for metric in rows[0]:
        values = [r[metric] for r in rows if r[metric] is not None]
        summary['support'][metric] = len(values)
        summary[metric] = fmean(values) if values else None
    return summary


def _verified_midi(path, expected):
    if digest(path) != expected:
        raise ValueError(f'{path}: MIDI does not match transfer record')
    return pretty_midi.PrettyMIDI(str(path))


def _histograms(p):
    return dict(onset=p.onset.tolist(), drum=p.drum.tolist(), ioi=p.ioi.tolist())


def evaluate(root, transfer):
    inputs = transfer['inputs']
    bars, = {meta['bars'] for meta in inputs.values()}
    refs, references = {}, {}
    for pair, meta in inputs.items():
        name, sha = meta['reference'], meta['clips']['style']
        path = root / pair / 'style.mid'
        if name in refs:
            if references[name]['midi_sha256'] != sha or digest(path) != sha:
                raise ValueError(f'{path}: inconsistent reference clip')
        else:
            pm = _verified_midi(path, sha)
            p = refs[name] = profile(pm, bars)
            references[name] = dict(midi_sha256=sha, tempo=float(pm.get_tempo_changes()[1][0]),
                                    density=p.density, offbeat=p.offbeat, drum_attacks=int(p.drum.sum()),
                                    histograms=_histograms(p))
    if set(refs) != set(transfer['references']):
        raise ValueError('Reference pool does not match transfer record')

    records = transfer['rows']
    if len({(r['pair'], r['system']) for r in records}) != len(records):
        raise ValueError('Duplicate transfer row')
    if Counter(r['system'] for r in records) != {s: m['n'] for s, m in transfer['summary'].items()}:
        raise ValueError('System counts do not match transfer record')
    rows = []
    groups = defaultdict(list)
    for record in records:
        pair, system = record['pair'], record['system']
        meta = inputs[pair]
        sha = record['generation']['midi_sha256']
        pm = _verified_midi(root / pair / f'{system}.mid', sha)
        excluded = [meta['lead']] if system == 'g2g' else meta['control_programs']
        tempos = pm.get_tempo_changes()[1]
        source_tempo = meta['tempo']
        mismatch = len(tempos) != 1 or abs(round(60e6 / float(tempos[0])) - round(60e6 / source_tempo)) > 1
        override = source_tempo if mismatch else None
        output = profile(pm, bars, excluded, tempo_override=override)
        metrics = match(output, refs, meta['reference'])
        groups[system].append(metrics)
        rows.append(dict(pair=pair, system=system, genre=meta['genre'], reference=meta['reference'],
                         midi_sha256=sha, file_tempo=float(tempos[0]), tempo_override=override,
                         histograms=_histograms(output), **metrics))
    summary = {system: _summarise(group) for system, group in groups.items()}
    return dict(bars=bars, references=references, summary=summary, rows=rows)


def _from_counts(record, bars):
    hist = record['histograms']
    onset = np.asarray(hist['onset'])
    total = int(onset.sum())
    offbeat = (total - int(onset[::STEPS_PER_BEAT].sum())) / total if total else None
    return Profile(total / bars, offbeat, onset, np.asarray(hist['drum']), np.asarray(hist['ioi']))


def _verify(archive, transfer_path):
    if archive['transfer_sha256'] != digest(transfer_path):
        raise ValueError('Rhythm scores belong to a different transfer record')
    transfer = json.loads(transfer_path.read_text())
    bars = archive['bars']
    refs = {name: _from_counts(r, bars) for name, r in archive['references'].items()}
    if refs.keys() != set(transfer['references']):
        raise ValueError('Reference pool differs from the transfer record')
    expected = {(r['pair'], r['system']): r['generation']['midi_sha256'] for r in transfer['rows']}
    groups = defaultdict(list)
    for row in archive['rows']:
        pair, system = row['pair'], row['system']
        meta = transfer['inputs'][pair]
        ref = meta['reference']
        if (row['midi_sha256'] != expected.pop((pair, system), None) or row['reference'] != ref
                or meta['bars'] != bars or archive['references'][ref]['midi_sha256'] != meta['clips']['style']):
            raise ValueError(f'{pair}/{system}: mismatched cohort or MIDI hashes')
        metrics = match(_from_counts(row, bars), refs, ref)
        if any(row[k] != value for k, value in metrics.items()):
            raise ValueError(f'{pair}/{system}: histogram and recorded scores disagree')
        groups[system].append(metrics)
    if expected or archive['summary'] != {k: _summarise(v) for k, v in groups.items()}:
        raise ValueError('Incomplete cohort or mismatched summary')


def main():
    ap = argparse.ArgumentParser(description='Score rhythm on the exact MIDI cohorts in a transfer record')
    ap.add_argument('--root', type=Path, default=Path('outputs/review'))
    ap.add_argument('--transfer', type=Path, default=Path('docs/results/transfer.json'))
    ap.add_argument('--out', type=Path, default=Path('docs/results/rhythm.json'))
    ap.add_argument('--verify', type=Path, help='recompute archived scores from histograms without source MIDI')
    args = ap.parse_args()
    if args.verify:
        archive = json.loads(args.verify.read_text())
        _verify(archive, args.transfer)
        print(f"Verified {len(archive['rows'])} rhythm rows and {len(archive['summary'])} system summaries")
        return
    result = evaluate(args.root, json.loads(args.transfer.read_text()))
    result['transfer_sha256'] = digest(args.transfer)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(json.dumps(result['summary'], indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
