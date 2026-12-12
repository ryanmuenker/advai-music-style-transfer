DRUMS = 128
BASS_FAMILY = range(32, 40)

GENRES = {
    "rock": {
        "lead": 29,
        "bass": 34,
        "palette": [DRUMS, 30, 27, 34, 33, 18],
    },
    "pop": {
        "lead": 81,
        "bass": 33,
        "palette": [DRUMS, 0, 4, 33, 38, 48, 27, 89],
    },
    "jazz": {
        "lead": 66,
        "bass": 32,
        "palette": [DRUMS, 32, 0, 26, 56, 57, 11],
    },
    "classical": {
        "lead": 40,
        "bass": 43,
        "palette": [41, 42, 43, 48, 68, 71, 73, 70, 60, 46],
    },
    "country": {
        "lead": 110,
        "bass": 33,
        "palette": [DRUMS, 25, 24, 33, 105, 0, 22, 26],
    },
    "traditional": {
        "lead": 73,
        "bass": 32,
        "palette": [DRUMS, 24, 46, 75, 107, 105, 32],
    },
}

XMIDI_GENRES = ["rock", "pop", "country", "jazz", "classical", "traditional"]


def palette(genre, lead, bass=None):
    blocked = {lead} | ({bass, *BASS_FAMILY} if bass is not None else set())
    return [p for p in GENRES[genre]["palette"] if p not in blocked]


def reference_palette(pm, lead, bass=None, min_notes=8):
    blocked = {lead} | ({bass, *BASS_FAMILY} if bass is not None else set())
    found = {DRUMS if i.is_drum else int(i.program) for i in pm.instruments if len(i.notes) >= min_notes}
    return sorted(found - blocked)
