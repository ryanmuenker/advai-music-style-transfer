import shutil
import subprocess
import sys
from pathlib import Path

SOUNDFONT = Path(__file__).resolve().parent.parent / "data" / "soundfonts" / "GeneralUser-GS.sf2"


def render(midi_path, wav_path=None, soundfont=SOUNDFONT):
    if shutil.which("fluidsynth") is None:
        raise RuntimeError("fluidsynth not found (macOS: brew install fluidsynth, Colab: apt-get install fluidsynth)")
    midi_path = Path(midi_path)
    wav_path = Path(wav_path) if wav_path else midi_path.with_suffix(".wav")
    subprocess.run(["fluidsynth", "-ni", "-g", "0.7", "-r", "44100", "-F", str(wav_path), str(soundfont), str(midi_path)],
                   check=True, capture_output=True)
    return wav_path


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(render(p))
