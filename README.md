# Music style transfer: same song, different band

Ryan Muenker, Lea, Abdul Malek and Francisco · Advanced AI, IE University

Can a model rearrange a song for the band in a reference MIDI without losing the source melody? We tested two ways to steer the pretrained [Anticipatory Music Transformer](https://arxiv.org/abs/2306.08620): a learned style embedding and an explicit list of instruments extracted from the reference. The latter generates **one instrument at a time**. The melody and bass are controls, not evidence that the generator learned to preserve them.

## Submission

- **Report:** [PDF](docs/MusicStyleTransfer_Final.pdf) · [editable Word file](docs/MusicStyleTransfer_Final.docx)
- **Listen:** [source](docs/audio/source.mp3) → [rock reference](docs/audio/reference.mp3) → [layered output](docs/audio/layered.mp3) or [Groove2Groove output](docs/audio/g2g.mp3). Compare the last second with the [original pilot](docs/audio/pilot_layered.mp3): the earlier sampler repeated the same string note 288 times at one onset.
- [Presentation notes: mistakes and lessons](docs/presentation_lessons.md)
- **Mid-phrase switch:** [rock reference](docs/audio/reference.mp3) → [jazz reference](docs/audio/reference_b.mp3) · [switched arrangement](docs/audio/morph.mp3). The pretrained decoder changes which instruments may enter at about 10.67 s. The demo excludes shared programs with `--distinct-only` so the model cannot just play drums in both halves. This is a palette switch, not a learned crossfade.
- **Evidence:** [bounded comparison](docs/results/transfer.json), [rhythm and wrong-reference controls](docs/results/rhythm.json), [training temperatures](docs/results/temperature.json), [decoding cutoffs](docs/results/sensitivity.json), [original pilot](docs/results/pilot.json), [layer timings and note bursts](docs/results/layered_audit.json), [encoder metrics](docs/results/encoder.json), [conditioning history](docs/results/conditioning.json), [demo metadata](docs/audio/demo.json).
- **Trained weights:** [encoder and adaptation checkpoint](docs/checkpoints.zip) · [restore and reproduce](#reproduce-the-experiments).

The encoder recovered a disjoint window of the same XMIDI song after transposition in **63.4%** of queries (35.1% for a random encoder). Validation loss fell from 0.697 to 0.628 nats/token, but supplying another song's style cost only 0.0013 nats/token. The main comparison uses **eight matched pairs**: POP909 songs 001 and 002 with rock, jazz, classical and country references. Layered AMT identified **8/8** references by instrument profile but only **3/8** by onset timing and **1/8** by drum timing. The extra ablations use **four pairs** from song 001.

**Review results:** We rechecked the [epoch-8 encoder](docs/results/encoder.json) and [step-400 adapter](docs/results/revalidation.json) without retraining. We [audited control attacks](docs/results/control_audit.json), regenerated the adapted outputs and reranked without the lead. The second review corrected short-note scoring on the saved MIDI. Those arrangements predate the live demo's velocity, duration and note-end fixes. See [pre-review results](docs/results/pre_review) and [limitations](docs/presentation_lessons.md).

## Live studio

After the setup below, run `.venv/bin/python -m mst.studio` from the project root and open [the studio](http://127.0.0.1:7860). The model loads once. After the first download, set `HF_HUB_OFFLINE=1` to present offline.

Shuffle a POP909 song or upload a MIDI, choose 2, 4 or 8 bars and press **Generate**. Reference tracks use one pass per instrument; **Quick** presets use one pass total. Uploading a target MIDI replaces the accompaniment palette and keeps the selected genre's lead and bass voicing. The studio shows progress and accepts **Stop** between events, with a two-minute sampling limit. Play or download each side as WAV or MIDI before closing the server. **Examples** plays the archived recordings without generating anything.

Shuffle and bundled references use the local POP909 and XMIDI folders described below. Without those datasets you can still upload MIDI and use Quick presets. The studio binds to loopback only; uploaded music stays on your computer.

## Run a transfer

Use a virtual environment with PyTorch (MPS, CUDA or CPU). Install the Python requirements; the first AMT run downloads `stanford-crfm/music-small-800k`. For audio, install the FluidSynth library (`brew install fluidsynth` on macOS) and the [GeneralUser GS soundfont](https://github.com/mrbumpy409/GeneralUser-GS).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data/soundfonts
curl -fL https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/main/GeneralUser-GS.sf2 -o data/soundfonts/GeneralUser-GS.sf2
python -m mst.transfer song.mid --genre rock --reference reference.mid --bars 8 --render
python -m mst.transfer song.mid --genre rock --reference first.mid second.mid --morph --distinct-only --bars 8 --render
```

A single reference with the pretrained model triggers layered generation. Two references require `--morph`. To let the pretrained model choose instruments freely, use `--no-palette` without references. With a trained checkpoint, use `--model checkpoints/amt-style --encoder checkpoints/style_encoder_subset.pt --reference ref.mid --no-palette` to isolate the learned signal.

`--genre` selects the voicing of the fixed lead and bass. Outputs under `outputs/<song>/` use the source's initial tempo, as do studio downloads. A multi-track MIDI with a clear melody works best; set `--melody-track` explicitly when detection is ambiguous.

## Reproduce the experiments

### Restore the evaluated models without training

From the repository root, use Python 3.11+ for the archive utility. The restore destination **must not exist**. If `checkpoints/` already exists, choose another directory and adjust the paths below. The utility checks all five files against the hashes in the archived experiments before returning. The ZIP SHA-256 is `a054a1cd3db5b65f22d0a77f7f20d8d57bd5a0f0eda11d73021fd7a7bf107277`.

```bash
python scripts/package_checkpoints.py --verify
python scripts/package_checkpoints.py --extract checkpoints
```

`checkpoints/manifest.json` identifies the epoch-8 CNN, the step-400 LoRA adapter, style projector and null vector, and records the local Python and library versions at packaging time. Step 400 is identified by the revalidation hashes, not by a step field in `style.pt`. This is an inference bundle, not optimizer state. It excludes datasets, the soundfont and the separately downloaded [AMT backbone](https://huggingface.co/stanford-crfm/music-small-800k/tree/fa800530aa1126dd6b58b38f3bdb8fcec9c9d4f5). Keep it with the coursework; check upstream rights before redistribution.

With the environment above, try two local MIDI files. The first command exercises the learned pathway **without** an instrument mask. The second recomputes all 40 archived rhythm rows and seven summaries from pitch-free counts; it needs neither model weights nor source MIDI.

```bash
python -m mst.transfer song.mid --genre rock --reference reference.mid --no-palette --bars 2 --seed 0 --model checkpoints/amt-style --encoder checkpoints/style_encoder_subset.pt --out outputs/restored
python -m mst.rhythm --verify docs/results/rhythm.json
```

### Prepare the data

Raw datasets and benchmark MIDIs are not bundled. For [XMIDI](https://github.com/xmusic-project/XMIDI_Dataset) the filenames in [our exact 3,600-file subset](docs/results/xmidi-files.txt) select the training corpus; four files were discarded in piano-roll preprocessing. [POP909](https://github.com/music-x-lab/POP909-Dataset) supplies the source melodies, not the training targets.

```bash
mkdir -p data/raw/xmidi_subset
python -m gdown 1qDkSH31x7jN8X-2RyzB9wuxGji4QxYyA -O data/raw/xmidi.zip
sed 's|^|XMIDI_Dataset/|' docs/results/xmidi-files.txt | xargs -n 500 unzip -joq data/raw/xmidi.zip -d data/raw/xmidi_subset
git clone --depth 1 https://github.com/music-x-lab/POP909-Dataset data/raw/pop909
python -m mst.encoder_data data/raw/xmidi_subset --out data/rolls/xmidi_subset.npz
```

### Repeat the two controlled experiments

```bash
python -m mst.temperature
python -m mst.sensitivity
```

- `outputs/temperature.json`: 32 encoder updates per condition, temperatures 0.05/0.10/0.20, two initializations. Within each seed the three models start identically and receive the same augmented batches. Compare shifted retrieval on the same 426 validation queries, not losses at different temperatures. These short runs do not save over the trained weights.
- `outputs/sensitivity/sensitivity.json`: POP909 005/006 × one rock and one jazz validation reference × seeds 0/1/2 × top-p 0.80/0.90/0.95. Two bars, single-pass pretrained AMT, reference-derived program mask. Each run records its MIDI hash, settings and sampling time. Rerunning reuses completed trials. Use `--out outputs/fresh` to regenerate. Hardware and library versions can affect samples and timings.

### Evaluate the restored checkpoints

```bash
python -m mst.evaluate_encoder --checkpoint checkpoints/style_encoder_subset.pt --data data/rolls/xmidi_subset.npz --out outputs/encoder_review
s1=data/raw/pop909/POP909/001/001.mid
s2=data/raw/pop909/POP909/002/002.mid
python -m mst.evaluate_transfer --songs "$s1" --systems ref ours ours_no_style --conditioned checkpoints/amt-style
python -m mst.evaluate_transfer --songs "$s1" "$s2" --systems layered amt_palette
python -m mst.rhythm --root outputs/benchmark --transfer outputs/benchmark/results.json --out outputs/benchmark/rhythm.json
```

Evaluation is local by default. **Optional external baseline:** only with permission to share both excerpts, run `python -m mst.evaluate_transfer --songs "$s1" "$s2" --systems g2g`. This sends accompaniment and reference notes to the [authors' public service](https://groove2groove.telecom-paris.fr/demo.html). We reused saved responses for the review. A separate [official-checkpoint notebook](notebooks/groove2groove_baseline_colab.ipynb) uses the legacy runtime.

Benchmark excerpts are 1–8 bars, the encoder's scoring window. Use distinct filenames and one writer per `--out` (default `outputs/benchmark`). Choose a fresh directory when changing inputs or settings. For ordinary or unsupported reference labels use `--references reference.mid --reference-genre jazz`. A retry recovers interrupted publication and completed layers; failed pairs are listed as incomplete. `--score-only` scores available systems without selecting candidates, generating arrangements or uploading anything. Legacy files without generation records are marked unknown. `mst.metrics` takes `--content content.mid` to score against the isolated accompaniment.

We kept the original clips in `outputs/review` to match the archived service responses. Fresh excerpts include sustained notes crossing their start. Rebuild old conditioning caches with `mst.conditioned_data` to retain original note ends. The corrected validation comparison uses a fixed sample across the split (seed 0, 30 songs, batch 1, 512 tokens, `mst.train_conditioned.validate`), weighted by predicted tokens. The training history uses the original rules.

### Retrain separately (optional)

```bash
python -m mst.train_encoder --data data/rolls/xmidi_subset.npz --epochs 20 --eval-every 4 --out outputs/retrain/encoder.pt
python -m mst.conditioned_data --rolls data/rolls/xmidi_subset.npz --midi-dir data/raw/xmidi_subset --encoder outputs/retrain/encoder.pt --out outputs/retrain/conditioned.npz
python -m mst.train_conditioned --data outputs/retrain/conditioned.npz --out outputs/retrain/amt-style --seq-len 512 --steps 500 --stop-step 400 --batch 1 --grad-accum 4 --lr 1e-4 --eval-every 50 --eval-batches 30 --workers 0
```

`--stop-step 400` preserves the 500-step schedule. To evaluate the new run use `--conditioned outputs/retrain/amt-style/step-400 --encoder outputs/retrain/encoder.pt` with a fresh `--out`. Do not append `step-400` to the bundled legacy path. Current training corrects sampling and gradient weighting; it is not a bitwise replay. Colab alternatives are in [`notebooks/`](notebooks/).

## Rebuild the report

The archived metrics and figures are sufficient to rebuild the report **without training or GPU access**. The exporter checks the eight-bar input clips, generation settings and MIDI hashes against the archived experiment. Keep new runs separate from the published figures and timing audit. Install Pandoc and XeLaTeX. From the repository root:

```bash
python scripts/build_report.py
```

`python scripts/make_figures.py` uses archived metrics, the map in `outputs/encoder_review`, the listening pair in `outputs/review` and the two-reference demo in `outputs/morph`. Existing figures are included. Keep demo excerpts with the coursework; dataset accessibility does not grant blanket redistribution rights.
