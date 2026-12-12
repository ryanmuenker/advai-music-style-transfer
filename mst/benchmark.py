import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_text(path, text):
    stream = NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(text)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, data):
    write_text(path, json.dumps(data, indent=2, allow_nan=False) + '\n')


def plan_pairs(songs, references, out, bars, genres, score_only):
    paths = {}
    hashes = {p: digest(p) for p in set(songs + references)}
    for song in songs:
        for ref in references:
            folder = out / f'{Path(song).stem}__{Path(ref).stem}'
            if folder in paths:
                raise ValueError(f'Duplicate pair {folder.name}: use distinct song and reference filenames')
            inputs = {'song': song, 'reference': ref, 'genre': genres[ref], 'bars': bars,
                      'song_sha256': hashes[song], 'reference_sha256': hashes[ref]}
            metadata = folder / 'pair.json'
            if metadata.exists():
                saved = json.loads(metadata.read_text())
                for key, value in inputs.items():
                    if key.endswith('_sha256') and score_only and key not in saved:
                        continue
                    if saved.get(key) != value:
                        raise ValueError(f'{folder}: cached {key} mismatch or missing. Use a fresh --out.')
                if 'clips' in saved and saved['clips'] != clip_hashes(folder):
                    raise ValueError(f'{folder}: prepared clips changed. Use a fresh --out.')
                paths[folder] = saved
            elif score_only or folder.exists() and any(folder.iterdir()):
                raise ValueError(f'{folder}: missing pair.json. Prepare pairs in a fresh --out first.')
            else:
                paths[folder] = inputs
    return paths


def clip_hashes(folder):
    return {name: digest(folder / f'{name}.mid') for name in ('source', 'content', 'controls', 'style')}


def recover(path):
    pending = path.with_suffix('.pending.json')
    if not pending.exists():
        return
    data = json.loads(pending.read_text())
    stage = path.with_suffix('.pending.mid')
    if digest(stage if stage.exists() else path) != data['midi_sha256']:
        raise ValueError(f'{path}: interrupted publication does not match pending MIDI')
    if stage.exists():
        stage.replace(path)
    if 'selection' in data:
        write_json(path.parent / 'rerank.json', data['selection'])
    pending.replace(path.with_suffix('.generation.json'))


def publish(path, settings, write):
    recover(path)
    stage = path.with_suffix('.pending.mid')
    write(stage)
    write_json(path.with_suffix('.pending.json'), {**settings, 'midi_sha256': digest(stage)})
    recover(path)


def provenance(path):
    if path.with_suffix('.pending.json').exists():
        raise ValueError(f'{path}: interrupted publication; resume generation before scoring')
    sidecar = path.with_suffix('.generation.json')
    if not sidecar.exists():
        return {'sampler': 'unknown', 'seed': None, 'top_p': None}
    data = json.loads(sidecar.read_text())
    if data['midi_sha256'] != digest(path):
        raise ValueError(f'{path}: MIDI does not match its saved generation record')
    return data


def reusable(path, settings):
    recover(path)
    if not path.exists():
        return False
    saved = provenance(path)
    if any(saved.get(key) != value for key, value in settings.items()):
        raise ValueError(f'{path}: different or unknown generation settings. Use a fresh --out.')
    return True
