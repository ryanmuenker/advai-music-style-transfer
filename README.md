# Music Style Transfer: re-arranging songs across genres

Advanced AI (IE University) group project. Keep a song's melody, regenerate the full arrangement
(instruments, groove, accompaniment) in a target genre.

## Method

1. **Content** = the melody of the source song (auto-detected track, or `--melody-track`) **plus its bass line**
   (explicit bass track, or the lowest note of the accompaniment), which anchors the original harmony.
2. **Style** = target genre, applied with two levers:
   - **Instrument palette** (zero-shot): melody and bass are re-voiced to the genre's lead and bass instruments
     and the model may only add the genre's other instruments (`mst/instruments.py`).
   - **Genre-specific model** (trained): the pretrained
     [Anticipatory Music Transformer](https://arxiv.org/abs/2306.08620) (Lakh MIDI) fine-tuned on one
     XMIDI genre, so groove, voicing and density follow that genre.
3. Generation: melody and bass are fed as *anticipated controls*; the model writes every other part around them.
4. Content metrics (`mst/metrics.py`, Groove2Groove's chroma similarity): `content` compares all pitched parts
   with the source clip; `harmony_generated` compares only the newly generated parts with the source accompaniment.

## Setup

```bash
uv venv .venv --python ~/anaconda3/bin/python3 --system-site-packages   # reuses anaconda's torch
uv pip install --python .venv/bin/python -r requirements.txt
brew install fluidsynth                                                  # MIDI → wav
mkdir -p data/soundfonts && curl -sL -o data/soundfonts/GeneralUser-GS.sf2 \
  https://github.com/mrbumpy409/GeneralUser-GS/raw/main/GeneralUser-GS.sf2
git clone --depth 1 https://github.com/music-x-lab/POP909-Dataset data/raw/pop909
```

## Usage

```bash
# style transfer with the pretrained model (laptop OK: 20 s clip took 19 s–11 min on an M2, denser arrangements are slower)
.venv/bin/python -m mst.transfer data/raw/pop909/POP909/001/001.mid --genre rock jazz classical --bars 8 --render

# options: --model <checkpoint>  --no-bass  --no-palette  --melody-track MELODY  --start 30  --length 20  --seed 1
```

Outputs land in `outputs/<song>/`: `source.mid` (original clip), `controls_<genre>.mid` (melody + bass given to the model),
`<genre>.mid`, `metrics.json`, and `.wav` with `--render`.

Groove2Groove baseline (official checkpoints, Python 3.6 / TF 1.12 in its own env): `notebooks/groove2groove_baseline_colab.ipynb`.
It uses `mst/g2g.py` to build `content.mid`/`style.mid` pairs, add the melody back, and score with the same metrics.

Fine-tuning needs a GPU: open `notebooks/finetune_amt_colab.ipynb` in Colab. It wraps

```bash
python -m mst.tokenize_genre <xmidi_dir> --genre rock --max-files 2000 --out data/tokens
python -m mst.finetune --train data/tokens/rock/train.txt --valid data/tokens/rock/valid.txt --out checkpoints/amt-small-rock
```

### Style encoder

A CNN maps an 8-bar multitrack piano roll (7 instrument groups × 128 pitches × 128 sixteenth-note steps) to a
256-d style vector. Trained contrastively: two windows of the same song, each randomly transposed, are positives,
so the vector has to capture instrumentation, groove and texture rather than key or melody.

```bash
python -m mst.encoder_data data/raw/xmidi_subset --out data/rolls/xmidi_subset.npz          # note cache (~1.5 min / 3.6k songs)
python -m mst.train_encoder --data data/rolls/xmidi_subset.npz --epochs 20 --out checkpoints/style_encoder_subset.pt
python -m mst.evaluate_encoder --checkpoint checkpoints/style_encoder_subset.pt --data data/rolls/xmidi_subset.npz
```

Evaluation (held-out songs): genre linear probe and kNN, same-song retrieval (also with windows transposed ±6
semitones, so key/melody can't be matched), t-SNE style map; compared with a random-init encoder and handcrafted
instrumentation/density/register features. Full scale: `notebooks/style_encoder_colab.ipynb`.
On an 8 GB Mac keep the defaults (`--batch 32`, GPU memory capped at 35%).

First result (3.1k training songs, 20 epochs on an M2, 239 test songs):

| features | genre linear probe | genre kNN | same-song retrieval | retrieval, transposed ±6 |
|---|---|---|---|---|
| trained encoder | 0.377 | **0.383** | **0.678** | **0.655** |
| random-init encoder | 0.377 | 0.343 | 0.617 | 0.374 |
| handcrafted | **0.404** | 0.362 | 0.584 | 0.569 |

### Style-conditioned generation

The encoder's vector is mapped to 4 prefix embeddings in front of the transformer's tokens; the transformer gets
LoRA adapters. Training target: a segment of an XMIDI song; conditioning: the style of a *different* segment of the
same song. `style_gap` (valid loss with a wrong song's style minus with the right one) shows whether the style is used.

```bash
python -m mst.conditioned_data --rolls data/rolls/xmidi_subset.npz --midi-dir data/raw/xmidi_subset \
  --encoder checkpoints/style_encoder_subset.pt --out data/conditioned/xmidi_subset.npz
python -m mst.train_conditioned --data data/conditioned/xmidi_subset.npz --out checkpoints/amt-style   # GPU
python -m mst.transfer song.mid --genre rock --model checkpoints/amt-style --reference ref.mid \
  --encoder checkpoints/style_encoder_subset.pt --no-palette
```

Colab: `notebooks/style_conditioning_colab.ipynb`.

## Layout

| Path | What |
|---|---|
| `mst/transfer.py` | style-transfer CLI (melody → genre arrangement) |
| `mst/instruments.py` | per-genre lead instrument + palette (General MIDI programs) |
| `mst/melody.py` | melody/bass detection, tempo-aware clipping |
| `mst/metrics.py` | chroma-similarity content metrics |
| `mst/g2g.py` | Groove2Groove input preparation + output merging |
| `mst/tokenize_genre.py` | XMIDI genre subset → AMT training sequences |
| `mst/finetune.py` | Hugging Face Trainer fine-tuning |
| `mst/render.py` | fluidsynth rendering |
| `mst/rolls.py` | beat-grid multitrack piano rolls |
| `mst/encoder_data.py` | XMIDI note cache, contrastive pair / evaluation datasets |
| `mst/encoder.py` | CNN style encoder + contrastive loss |
| `mst/train_encoder.py` | encoder training |
| `mst/evaluate_encoder.py` | probes, retrieval, baselines, style map |
| `scripts/explore_datasets.py` | dataset statistics used in the literature review |
| `notebooks/finetune_amt_colab.ipynb` | Colab fine-tuning + before/after listening |
| `notebooks/groove2groove_baseline_colab.ipynb` | Colab Groove2Groove baseline + comparison table |
| `notebooks/style_encoder_colab.ipynb` | Colab full-scale encoder training + evaluation |

## Data

- [XMIDI](https://github.com/xmusic-project/XMIDI_Dataset): 108,023 multi-track MIDI files, genres rock, pop,
  country, jazz, classical, traditional. Programs are normalised (all guitars = 25, bass = 32).
  Download: `gdown 1qDkSH31x7jN8X-2RyzB9wuxGji4QxYyA` (429 MB zip, 2.5 GB unpacked).
- [POP909](https://github.com/music-x-lab/POP909-Dataset): pop songs with a clean `MELODY` track; used as source songs.

## Next steps

- [ ] Listen to the pretrained outputs; tune palettes and lead instruments per genre.
- [ ] Fine-tune one genre on Colab (start with rock, ~500 steps) and compare against the pretrained model.
- [ ] Groove2Groove baseline: run the Colab notebook (environment setup is untested).
- [ ] Style encoder at full scale (Colab), then style-conditioned generation (prefix + LoRA).
- [ ] Evaluation: genre classifier on outputs (style), content metrics over many songs/seeds, listening survey.
- [ ] Ethics section: dataset licences, copyrighted source songs.
