import hashlib
import json
from pathlib import Path


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, data):
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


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


def record(path, settings):
    write_json(path.with_suffix('.generation.json'), {**settings, 'midi_sha256': digest(path)})


def provenance(path):
    sidecar = path.with_suffix('.generation.json')
    if not sidecar.exists():
        return {'sampler': 'unknown', 'seed': None, 'top_p': None}
    data = json.loads(sidecar.read_text())
    if data['midi_sha256'] != digest(path):
        raise ValueError(f'{path}: MIDI does not match its saved generation record')
    return data


def reusable(path, settings):
    if not path.exists():
        return False
    saved = provenance(path)
    if any(saved.get(key) != value for key, value in settings.items()):
        raise ValueError(f'{path}: different or unknown generation settings. Use a fresh --out.')
    return True
