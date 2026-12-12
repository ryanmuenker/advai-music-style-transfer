import io
import json
import logging
import secrets
import struct
import time
from collections import deque
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event, Lock
from uuid import uuid4

import openpyxl
import pretty_midi
from flask import Flask, Response, abort, request, send_file
from werkzeug.exceptions import HTTPException

from mst.instruments import DRUMS, GENRES, palette, reference_palette
from mst.melody import bars_to_seconds, controls_clip, default_start, find_bass, find_melody, song_tempo, source_clip
from mst.render import SOUNDFONT, render
from mst.transfer import arrange, arrange_layered, control_parts, layer_order, load_model, reference_clip

ROOT = Path(__file__).resolve().parents[1]
SONGS = ROOT / 'data/raw/pop909/POP909'
STYLES = ROOT / 'data/raw/xmidi_subset'
REFERENCES = {
    'jazz': 'XMIDI_happy_jazz_002NO7P3.midi',
    'rock': 'XMIDI_exciting_rock_03UK2VCV.midi',
    'classical': 'XMIDI_funny_classical_T4EHWA4J.midi',
    'country': 'XMIDI_funny_country_L2PI1QMA.midi',
}
app = Flask(__name__, static_folder='studio', static_url_path='/assets')
app.config.update(MAX_CONTENT_LENGTH=2_200_000, TRUSTED_HOSTS=['127.0.0.1', 'localhost'])
worker = ThreadPoolExecutor(max_workers=1)
model = None
model_lock = Lock()
media = TemporaryDirectory()
clips = deque()
clip_lock = Lock()
busy = Lock()
active = {}


def _library():
    songs = {p.stem: p for p in SONGS.glob('[0-9][0-9][0-9]/*.mid') if p.stem == p.parent.name}
    titles = {}
    if (SONGS / 'index.xlsx').exists():
        book = openpyxl.load_workbook(SONGS / 'index.xlsx', read_only=True, data_only=True)
        try:
            for number, name, *_ in book.active.iter_rows(min_row=2, values_only=True):
                titles[str(number).zfill(3)] = name
        finally:
            book.close()
    return songs, {key: titles.get(key) or f'POP909 {key}' for key in songs}


songs, titles = _library()


@app.before_request
def _local_only():
    if request.method == 'POST' and request.headers.get('X-Studio') != '1':
        abort(403)


@app.errorhandler(HTTPException)
def _error(error):
    return {'error': error.description}, error.code


@app.get('/')
def _index():
    return app.send_static_file('index.html')


@app.get('/api/library')
def _catalog():
    return {'songs': titles, 'genres': list(GENRES),
            'references': [g for g, name in REFERENCES.items() if (STYLES / name).is_file()]}


def _start_model():
    global model
    with model_lock:
        if model is None:
            model = worker.submit(load_model)
        return model


@app.get('/api/model')
def _ready():
    error = _start_model().exception()
    if error:
        app.logger.error('Cannot load AMT', exc_info=error)
        abort(503, 'Model unavailable. Check the local model cache or reconnect and restart.')
    if not SOUNDFONT.is_file():
        abort(503, 'Install GeneralUser-GS.sf2 in data/soundfonts to render audio.')
    return {'ready': True}


@app.get('/examples/<name>')
def _example(name):
    if name not in {'source', 'reference', 'reference_b', 'layered', 'morph', 'g2g', 'pilot_layered'}:
        abort(404)
    return send_file(ROOT / 'docs/audio' / f'{name}.mp3')


@app.get('/media/<uuid:key>.<ext>')
def _media(key, ext):
    path = Path(media.name) / f'{key}.{ext}'
    with clip_lock:
        if ext not in {'mid', 'wav'} or not path.is_file():
            abort(404, 'Clip expired. Generate it again.')
        return send_file(path, conditional=True)


def _publish(write, name):
    key = uuid4()
    path = Path(media.name) / f'{key}.mid'
    wav = path.with_suffix('.wav')
    with ExitStack() as cleanup:
        for file in (path, wav):
            cleanup.callback(file.unlink, missing_ok=True)
        write(str(path))
        pm = pretty_midi.PrettyMIDI(str(path))
        render(path, wav)
        notes = [[round(n.start, 3), round(n.end, 3), n.pitch, n.velocity]
                 for part in pm.instruments for n in part.notes]
        with clip_lock:
            clips.append((path, wav))
            cleanup.pop_all()
            if len(clips) > 24:
                for old in clips.popleft():
                    old.unlink(missing_ok=True)
    return {'url': f'/media/{key}', 'name': name, 'notes': notes}


def _midi(source):
    if isinstance(source, Path):
        source = str(source)
    else:
        data = source.read(1_000_001)
        if len(data) > 1_000_000:
            abort(413, 'Choose a MIDI file under 1 MB.')
        if not data.startswith(b'MThd'):
            abort(400, 'Choose a MIDI file (.mid or .midi).')
        source = io.BytesIO(data)
    try:
        song = pretty_midi.PrettyMIDI(source)
    except (OSError, EOFError, ValueError, KeyError, IndexError, ZeroDivisionError, struct.error) as error:
        abort(400, f'Cannot read MIDI: {error}')
    if not any(i.notes for i in song.instruments):
        abort(400, 'This MIDI has no playable notes.')
    if song.get_end_time() > 1200 or any(not 20 <= tempo <= 400 for tempo in song.get_tempo_changes()[1]):
        abort(400, 'Use a shorter MIDI with a tempo between 20 and 400 BPM.')
    return song


def _source():
    bars = request.form.get('bars', type=int)
    if bars not in (2, 4, 8):
        abort(400, 'Choose 2, 4 or 8 bars.')
    upload = request.files.get('source')
    key = request.form.get('song')
    if upload is None and key not in songs:
        abort(400, 'Choose a song or upload a MIDI.')
    song = _midi(upload if upload is not None else songs[key])
    try:
        melody = find_melody(song)
    except ValueError:
        abort(400, 'Choose a MIDI with a clear, pitched melody.')
    length = bars_to_seconds(song, bars)
    start = default_start(song, melody)
    if not any(start <= n.start < start + length for n in melody.notes):
        start = min(n.start for n in melody.notes)
    length = min(length, song.get_end_time() - start)
    if length > 36:
        abort(400, 'This excerpt exceeds 36 seconds. Choose fewer bars.')
    return song, melody, start, length


@app.post('/api/preview')
def _preview():
    song, _, start, length = _source()
    clip = source_clip(song, start, length)
    if len(clip.instruments) > 48 or sum(len(i.notes) for i in clip.instruments) > 6000:
        abort(400, 'Too many notes. Choose a simpler MIDI or fewer bars.')
    return _publish(clip.write, 'original')


def _settings():
    song, melody, start, length = _source()
    genre = request.form.get('genre')
    if genre not in GENRES:
        abort(400, 'Choose a genre.')
    lead, bass = GENRES[genre]['lead'], GENRES[genre]['bass']
    parts = control_parts(melody, find_bass(song, melody), start, length, lead, bass)
    if not any(part.program == bass and part.notes for part in parts):
        bass = None
    if sum(len(i.notes) for i in parts) > 1200:
        abort(400, 'Choose a less dense melody or fewer bars.')
    controls = controls_clip(parts, song_tempo(song), song.resolution)
    reference = request.files.get('reference')
    if reference is None and request.form.get('mode') == 'reference':
        if genre not in REFERENCES or not (STYLES / REFERENCES[genre]).is_file():
            abort(400, 'Reference missing. Choose a preset or upload a MIDI.')
        reference = STYLES / REFERENCES[genre]
    if reference is None:
        return genre, controls, length, palette(genre, lead, bass), False
    clip = reference_clip(_midi(reference))
    order = layer_order(clip, reference_palette(clip, lead, bass))
    if not order:
        abort(400, 'No usable accompaniment. Try a reference with more instruments.')
    if len(order) > 12:
        abort(400, 'Choose a reference with at most 12 accompaniment instruments.')
    return genre, controls, length, order, True


def _produce(settings, updates, stopped):
    genre, controls, length, instruments, layered = settings
    deadline = time.monotonic() + 120
    previous = -1

    def progress(fraction, program=None):
        nonlocal previous
        if stopped.is_set():
            raise CancelledError
        if time.monotonic() > deadline:
            raise TimeoutError
        percent = int(98 * fraction)
        if percent != previous:
            stage = 'Arranging'
            if program is not None:
                stage = 'Drums' if program == DRUMS else pretty_midi.program_to_instrument_name(program)
            updates.put({'percent': percent, 'stage': stage})
            previous = percent

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'controls.mid'
        controls.write(str(path))
        programs = [p.program for p in controls.instruments]
        run = arrange_layered if layered else arrange
        result = run(model.result(), path, length, programs, instruments, progress=progress)
        updates.put({'percent': 99, 'stage': 'Rendering'})
        return _publish(result.save, genre)


@app.post('/api/stop/<token>')
def _stop(token):
    event = active.get(token)
    if event is not None:
        event.set()
    return '', 204


@app.post('/api/generate')
def _generate():
    task = _start_model()
    if not task.done() or task.exception():
        abort(503, 'Model not ready.')
    settings = _settings()
    if not busy.acquire(blocking=False):
        abort(409, 'Another transfer is running. Please wait.')
    updates = Queue()
    stopped = Event()
    token = secrets.token_urlsafe()
    active[token] = stopped
    future = worker.submit(_produce, settings, updates, stopped)

    def done(task):
        del active[token]
        busy.release()
        updates.put(None)

    future.add_done_callback(done)

    def stream():
        try:
            yield json.dumps({'token': token}) + '\n'
            for update in iter(updates.get, None):
                yield json.dumps(update) + '\n'
            if stopped.is_set():
                yield json.dumps({'stopped': True}) + '\n'
            elif isinstance(future.exception(), TimeoutError):
                yield json.dumps({'error': 'Time limit reached. Try fewer bars or a quick preset.'}) + '\n'
            elif future.exception():
                app.logger.error('Transfer failed', exc_info=future.exception())
                yield json.dumps({'error': 'Transfer failed. Try another MIDI or style.'}) + '\n'
            else:
                yield json.dumps({'clip': future.result()}) + '\n'
        finally:
            stopped.set()

    return Response(stream(), mimetype='application/x-ndjson')


if __name__ == '__main__':
    logging.getLogger('werkzeug').setLevel(logging.WARNING)
    _start_model()
    print('http://127.0.0.1:7860', flush=True)
    app.run(host='127.0.0.1', port=7860, threaded=True)
