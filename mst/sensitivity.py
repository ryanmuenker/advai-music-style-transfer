import argparse
import time
from pathlib import Path
from statistics import fmean, median

import pretty_midi
import torch
from filelock import FileLock

from mst.benchmark import plan_pairs, provenance, publish, reusable, write_json
from mst.evaluate_transfer import genre_of, pick_references, prepare
from mst.instruments import DRUMS, GENRES, program_counts, reference_palette
from mst.metrics import content_scores
from mst.rhythm import compare, profile
from mst.transfer import BASE_MODEL, arrange, load_model

TOP_P = (0.80, 0.90, 0.95)
SEEDS = (0, 1, 2)
SONGS = ('005', '006')
GENRES_TESTED = ('rock', 'jazz')
BARS = 2


def _pairs(root):
    songs = [f'data/raw/pop909/POP909/{s}/{s}.mid' for s in SONGS]
    refs = pick_references('data/rolls/xmidi_subset.npz', 'data/raw/xmidi_subset', GENRES_TESTED, 1,
                           split='valid', bars=BARS)
    genres = {ref: genre_of(ref) for ref in refs}
    if list(genres.values()) != list(GENRES_TESTED):
        raise ValueError('Missing development references in the XMIDI validation split')
    plan = plan_pairs(songs, refs, root, BARS, genres, False)
    for folder, inputs in plan.items():
        meta = inputs if 'length' in inputs else prepare(folder, inputs)
        bass = GENRES[meta['genre']]['bass']
        style = pretty_midi.PrettyMIDI(folder / 'style.mid')
        allowed = reference_palette(style, meta['lead'], bass if bass in meta['control_programs'] else None)
        if not allowed:
            raise ValueError(f'{folder}: no eligible accompaniment instruments')
        yield folder, meta, allowed


def _trials(folder, allowed):
    for index, seed in enumerate(SEEDS):
        for p in TOP_P[index:] + TOP_P[:index]:
            path = folder / f'p{round(p * 100)}_s{seed}.mid'
            settings = dict(model=BASE_MODEL, sampler='bounded-v4', palette=allowed, seed=seed, top_p=p)
            yield path, settings


def generate(pairs):
    model = None
    for folder, meta, allowed in pairs:
        for path, settings in _trials(folder, allowed):
            if reusable(path, settings):
                continue
            if model is None:
                model = load_model()
            torch.manual_seed(settings['seed'])
            start = time.perf_counter()
            result = arrange(model, folder / 'controls.mid', meta['length'], meta['control_programs'],
                             allowed, settings['top_p'])
            seconds = time.perf_counter() - start
            publish(path, dict(settings, seconds=seconds, device=str(model.device)), lambda p: result.save(str(p)))
            print(f'{folder.name} {path.name}: {seconds:.2f}s', flush=True)


def measure(pairs):
    rows = []
    for folder, meta, allowed in pairs:
        source = pretty_midi.PrettyMIDI(folder / 'source.mid')
        content = pretty_midi.PrettyMIDI(folder / 'content.mid')
        target = profile(pretty_midi.PrettyMIDI(folder / 'style.mid'), BARS)
        controls = meta['control_programs']
        for path, settings in _trials(folder, allowed):
            record = provenance(path)
            if any(record.get(k) != v for k, v in settings.items()):
                raise ValueError(f'{path}: missing or mismatched trial')
            pm = pretty_midi.PrettyMIDI(path)
            counts = program_counts(pm)
            rhythm = compare(profile(pm, BARS, controls), target)
            rows.append(dict(pair=folder.name, **record, **rhythm, **content_scores(source, pm, content, controls),
                             coverage=sum(counts[p] > 0 for p in allowed) / len(allowed),
                             pitched_notes=sum(counts[p] for p in allowed if p != DRUMS),
                             generated_notes=sum(counts[p] for p in allowed)))
    summary = []
    for p in TOP_P:
        group = [r for r in rows if r['top_p'] == p]
        summary.append(dict(top_p=p, n=len(group), median_seconds=median(r['seconds'] for r in group),
                            silent=sum(not r['generated_notes'] for r in group),
                            pitched=sum(r['pitched_notes'] > 0 for r in group),
                            **{key: fmean(r[key] for r in group) for key in
                               ('coverage', 'harmony_generated', 'density', 'onset_cosine', 'generated_notes')}))
    return dict(split='valid', bars=BARS, seeds=SEEDS, inputs={d.name: m for d, m, _ in pairs}, summary=summary, rows=rows)


def main():
    ap = argparse.ArgumentParser(description='Paired top-p sensitivity on separate two-bar development excerpts')
    ap.add_argument('--out', type=Path, default=Path('outputs/sensitivity'))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(args.out / '.sensitivity.lock', timeout=0):
        pairs = list(_pairs(args.out))
        generate(pairs)
        results = measure(pairs)
        write_json(args.out / 'sensitivity.json', results)
        for row in results['summary']:
            print(row)


if __name__ == '__main__':
    main()
