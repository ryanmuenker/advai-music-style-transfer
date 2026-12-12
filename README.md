# Music style transfer: same song, different band

Ryan Muenker, Lea, Abdul Malek and Francisco · Advanced AI, IE University

Can a model rearrange a song for the band in a reference MIDI without losing the source melody? We tested two ways to steer the pretrained [Anticipatory Music Transformer](https://arxiv.org/abs/2306.08620): a learned style embedding and an explicit list of instruments extracted from the reference. The latter generates **one instrument at a time**. The melody and bass are controls, not evidence that the generator learned to preserve them.

## Submission

- **Report:** [PDF](docs/MusicStyleTransfer_Final.pdf) · [editable Word file](docs/MusicStyleTransfer_Final.docx)
- **Listen:** [source](docs/audio/source.mp3) → [rock reference](docs/audio/reference.mp3) → [layered output](docs/audio/layered.mp3) or [Groove2Groove output](docs/audio/g2g.mp3). Compare the last second with the [original pilot](docs/audio/pilot_layered.mp3): the earlier sampler repeated the same string note 288 times at one onset.
- [Presentation notes: mistakes and lessons](docs/presentation_lessons.md)
- **Mid-phrase switch:** [rock reference](docs/audio/reference.mp3) → [jazz reference](docs/audio/reference_b.mp3) · [switched arrangement](docs/audio/morph.mp3). The pretrained decoder changes which instruments may enter at about 10.67 s. The demo excludes shared programs with `--distinct-only` so the model cannot just play drums in both halves. This is a palette switch, not a learned crossfade.
- **Evidence:** [bounded comparison](docs/results/transfer.json), [original pilot](docs/results/pilot.json), [layer timings and note bursts](docs/results/layered_audit.json), [encoder metrics](docs/results/encoder.json), [conditioning history](docs/results/conditioning.json), [listening-pair metadata](docs/audio/demo.json).

The encoder recovered a disjoint window of the same XMIDI song after transposition in **63.4%** of queries (35.1% for a random encoder). That is not a test of whether listeners perceive groove. Validation loss fell from 0.697 to 0.628 nats/token, but supplying another song's style cost only 0.0013 nats/token. The main comparison uses **eight matched pairs**: POP909 songs 001 and 002 with rock, jazz, classical and country references. The extra ablations use **four pairs** from song 001. No listening study was run.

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

The raw datasets and model weights are not committed. For [XMIDI](https://github.com/xmusic-project/XMIDI_Dataset) the filenames in [our exact 3,600-file subset](docs/results/xmidi-files.txt) select the training corpus; four files were discarded in piano-roll preprocessing. [POP909](https://github.com/music-x-lab/POP909-Dataset) supplies the test melodies, not the training targets. Run from the repository root in the active environment:

```bash
mkdir -p data/raw/xmidi_subset
python -m gdown 1qDkSH31x7jN8X-2RyzB9wuxGji4QxYyA -O data/raw/xmidi.zip
sed 's|^|XMIDI_Dataset/|' docs/results/xmidi-files.txt | xargs -n 500 unzip -joq data/raw/xmidi.zip -d data/raw/xmidi_subset
git clone --depth 1 https://github.com/music-x-lab/POP909-Dataset data/raw/pop909
python -m mst.encoder_data data/raw/xmidi_subset --out data/rolls/xmidi_subset.npz
python -m mst.train_encoder --data data/rolls/xmidi_subset.npz --epochs 20 --eval-every 4 --out checkpoints/style_encoder_subset.pt
python -m mst.evaluate_encoder --checkpoint checkpoints/style_encoder_subset.pt --data data/rolls/xmidi_subset.npz --out outputs/encoder_review
python -m mst.conditioned_data --rolls data/rolls/xmidi_subset.npz --midi-dir data/raw/xmidi_subset --encoder checkpoints/style_encoder_subset.pt --out data/conditioned/xmidi_subset.npz
python -m mst.train_conditioned --data data/conditioned/xmidi_subset.npz --out checkpoints/amt-style --seq-len 512 --steps 500 --stop-step 400 --batch 1 --grad-accum 4 --lr 1e-4 --eval-every 50 --eval-batches 30 --workers 0
```

`--stop-step 400` preserves the 500-step learning-rate schedule and writes `step-400/` separately from the best-validation checkpoint. Keep the entire checkpoint directory when copying it: each saved version includes both the adapter and style projection. The original weights predate the sampling and gradient-weighting corrections. Use the archived evidence for reported numbers. Colab alternatives are in [`notebooks/`](notebooks/).

```bash
s1=data/raw/pop909/POP909/001/001.mid
s2=data/raw/pop909/POP909/002/002.mid
python -m mst.evaluate_transfer --songs "$s1" --systems ref ours ours_no_style --conditioned checkpoints/amt-style/step-400
python -m mst.evaluate_transfer --songs "$s1" "$s2" --systems layered amt_palette
```

Evaluation is local by default. **Optional external baseline:** only with permission to share both excerpts, run `python -m mst.evaluate_transfer --songs "$s1" "$s2" --systems g2g`. This sends accompaniment and reference notes to the [authors' public service](https://groove2groove.telecom-paris.fr/demo.html). We reused saved responses for the review. A separate [official-checkpoint notebook](notebooks/groove2groove_baseline_colab.ipynb) uses the legacy runtime.

Benchmark excerpts are 1–8 bars, the encoder's scoring window. Use distinct filenames and one writer per `--out` (default `outputs/benchmark`). Choose a fresh directory when changing inputs or settings. For ordinary or unsupported reference labels use `--references reference.mid --reference-genre jazz`. A retry recovers interrupted publication and completed layers; failed pairs are listed as incomplete. `--score-only` scores available systems without selecting candidates, generating arrangements or uploading anything. Legacy files without generation records are marked unknown. `mst.metrics` takes `--content content.mid` to score against the isolated accompaniment.

We kept the original clips in `outputs/review` to match the archived service responses. Fresh excerpts include sustained notes crossing their start. Rebuild old conditioning caches with `mst.conditioned_data` to retain original note ends. The corrected validation comparison uses a fixed sample across the split (seed 0, 30 songs, batch 1, 512 tokens, `mst.train_conditioned.validate`), weighted by predicted tokens. The training history uses the original rules.

## Rebuild the report

The archived metrics and figures are sufficient to rebuild the report **without training or GPU access**. The exporter checks the eight-bar input clips, generation settings and MIDI hashes against the archived experiment. Keep new runs separate from the published figures and timing audit. Install Pandoc and XeLaTeX. From the repository root:

```bash
python scripts/build_report.py
```

`python scripts/make_figures.py` uses archived metrics, the map in `outputs/encoder_review`, the listening pair in `outputs/review` and the two-reference demo in `outputs/morph`. Existing figures are included. Keep demo excerpts with the coursework; dataset accessibility does not grant blanket redistribution rights.
