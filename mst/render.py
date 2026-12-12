import wave
import sys
from pathlib import Path

import fluidsynth
import numpy as np
import pretty_midi

SOUNDFONT = Path(__file__).resolve().parent.parent / "data" / "soundfonts" / "GeneralUser-GS.sf2"


def render(midi_path, wav_path=None, soundfont=SOUNDFONT):
    midi_path = Path(midi_path)
    wav_path = Path(wav_path) if wav_path else midi_path.with_suffix(".wav")
    rate = 44100
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    synth = fluidsynth.Synth(samplerate=rate, channels=16, **{"synth.polyphony": 4096})
    try:
        sfid = synth.sfload(str(soundfont))
        if sfid < 0:
            raise OSError(f"Could not load soundfont: {soundfont}")
        audio = np.empty(0)
        for instrument in midi.instruments:
            if not instrument.notes:
                continue
            synth.system_reset()
            part = instrument.fluidsynth(synthesizer=synth, sfid=sfid)
            if part.size > audio.size:
                audio, part = part, audio
            audio[:part.size] += part
    finally:
        synth.delete()
    if audio.size:
        peak = max(audio.max(), -audio.min())
        if peak:
            audio *= 32767 / peak
    with wave.open(str(wav_path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(np.asarray(audio, dtype="<i2"))
    return wav_path


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(render(p))
