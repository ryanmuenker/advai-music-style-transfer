---
title: "Exploring Style Transfer in Music Generation"
subtitle: "What changes when the melody stays fixed?"
author: "Ryan Muenker, Lea, Abdul Malek and Francisco"
date: "Advanced AI · IE University · December 2026"
geometry: margin=2.4cm
fontsize: 11pt
papersize: a4
colorlinks: true
---

## Abstract

Can a system rearrange a pop melody for the band heard in a reference recording, without seeing the same song performed by both bands in training? We work with symbolic scores rather than recordings. We compare two ways to steer a pretrained Anticipatory Music Transformer (AMT): a learned reference embedding, and an explicit list of instruments extracted from the reference. The systems keep the source melody and a derived bass line as controls. A contrastive encoder retrieved a second section of the same held-out song after pitch shifting in {{shifted_pct}} of queries. Yet supplying its embedding to the generator had little effect on reference identification. {{abstract_result}} We present this as evidence about **instrumentation control**, not a demonstration that the model learned genre, groove or listener preference.

# 1. Research question

An arranger can keep a tune recognisable while replacing its piano accompaniment with a rhythm section and guitars. Here the **source** supplies the notes we want to protect; a different piece, the **reference**, supplies evidence about the arrangement we want. Our question is whether data without parallel arrangements can teach a generator to make that change, and how the learned signal compares with direct control over instrumentation. We test three propositions separately: that an embedding identifies related musical sections, that a generator uses it to predict notes, and that generated accompaniments resemble the intended reference rather than other references. Success on one test need not imply success on the next.

Following Dai, Zhang & Xia (2018), this is a question about **composition and arrangement**, not waveform timbre or expressive performance. We treat an extracted melody and bass as content. The bass constrains possible harmonies, but neither a fixed bass nor a fixed melody determines a unique chord progression. We evaluate pitched accompaniment separately from the parts supplied to the model.

# 2. Related work and design choices

Brunner et al. (2018) use CycleGAN to translate symbolic music between genre domains without parallel examples. A genre label identifies a broad destination; it does not distinguish two bands within the same genre. Wang et al. (2020a) separate chords and texture in short polyphonic piano passages, allowing a texture swap while retaining harmonic information. Our question instead involves named instruments across tracks, and our representation does not enforce a chord–texture factorisation.

Groove2Groove (Cífka, Şimşekli & Richard, 2020) is a closer comparison: it also uses a reference clip to rearrange an accompaniment. Its authors rendered chord charts in multiple styles using accompaniment software, supplying paired examples that real song collections rarely offer. We use its released service as a supervised baseline. AMT (Thickstun et al., 2023) offers a different starting point: its pretraining on Lakh MIDI teaches it to fill in missing instruments around specified notes. This lets us protect a melody by specifying it, rather than asking a loss function to preserve it. We adapt AMT with low-rank updates (Hu et al., 2021) and test whether a same-song contrastive objective, adapted from the two-view formulation of Chen et al. (2020), supplies a useful reference signal.

# 3. Data and representation

**Training and references.** XMIDI (Tian et al., 2025) contains 108,023 multitrack MIDI files with genre and emotion labels. We sampled 600 files per genre (rock, pop, country, jazz, classical and traditional). Preprocessing retained 3,596 of 3,600 files, requiring a usable beat grid and at least 18 four-beat bars. A hash of the filename assigned 3,144 files to training, 213 to validation and 239 to test. Windows from a file inherit its split. This prevents a file's own windows from crossing splits, not similar arrangements or alternate versions with different filenames. Genre labels support sampling and probes; they are not targets in contrastive or adapter training.

**Source songs.** POP909 (Wang et al., 2020b) supplies piano arrangements with named melody, bridge and accompaniment tracks. We use it only as a source of evaluation material, not for our training. We did not audit overlap with AMT's pretraining corpus. The comparison uses songs 001 and 002 against the same four held-out XMIDI references. We preferred multitrack MIDI over pooling separate classical audio, pop MIDI and metal archives: format and track availability would otherwise be confounded with genre. Rock is not used as a synonym for heavy metal; we did not evaluate metal transfer.

**Two musical representations.** The encoder sees an eight-bar window sampled on the MIDI beat grid: seven instrument groups (drums, bass, keys, guitar, strings, winds and synth), 128 pitches and 128 sixteenth-note steps. An onset has value 1, a sustained pitch 0.5 and silence 0. This representation reduces sensitivity to overall tempo and discards velocity, small timing changes and distinctions within instrument groups. AMT instead reads event triples: onset time, duration and a combined instrument–pitch token. This preserves the pretrained model's vocabulary and gives the decoder access to individual programs rather than just seven groups.

**What is fixed.** We take the labelled melody when possible; the fallback scores pitched tracks by register, monophony and coverage. We keep an explicit bass track if present. Otherwise we construct a monophonic line from accompaniment onsets, preferring the lower pitch at simultaneous onsets and shifting the line down by octaves when its mean pitch is high. This is a bass proxy, not a transcription of chord roots. Source clips start on the downbeat at or before the first melody note. The eight-bar duration assumes four beats per bar at the initial tempo. We assign genre-specific lead and bass sounds to these notes; even the no-embedding condition therefore retains a coarse genre cue.

# 4. Methods

## 4.1 Learning a reference embedding

The style encoder has a strided convolution, four convolution/pooling blocks, global average pooling and a linear map to 256 dimensions. A separate two-layer projection head produces normalised vectors for training. In each batch, two transposed views from the same file form a positive pair; views from other files are negatives. We independently shift pitched groups in each view by up to six semitones, leaving drums unchanged. The contrastive cross-entropy uses temperature 0.1. We trained the approximately 1.35-million-parameter network for 20 epochs with AdamW, batches of 32 songs and a one-cycle learning rate peaking at 0.001.

We re-evaluated the saved epoch-8 checkpoint, not a retrained model. In the original training sampler, choosing the first passage near the middle of a short song could leave no room for a second passage and cause reuse of the first. We now choose the two positions together, at least eight bars apart. The corrected test uses disjoint passages. It cannot remove any effect of the original training choices on the weights.

The objective discourages relying only on absolute key. It does **not** prevent the encoder from recognising a repeated riff, rhythm, register, track layout or transcription convention. Indeed, retrieving a second section of the *same song* rewards many of those cues. The genre probe and pitch-shift stress test therefore serve different purposes from evaluating transfer onto another song.

## 4.2 Conditioning AMT without parallel arrangements

![Reference conditioning and source-note control. The learned path projects a reference embedding into AMT; the explicit instrument method does not require that embedding.](figures/architecture.png){width=95%}

We freeze the pretrained AMT backbone and learn rank-16 LoRA updates in its attention and feed-forward layers, a learned null-style vector and a small projector (3.15 million trainable parameters altogether). The projector maps the 256-dimensional reference vector to the model's hidden width. We add the same projected vector to each input token embedding. A zero-initialised final projection makes the starting shift zero and leaves the timing, duration and note-token positions intact. Unlike a learned prefix, the addition does not shift these event triples in the sequence.

For each target sequence we sample an XMIDI excerpt, often supplying a random subset of its instruments as controls. We take the style from a window of the same file. In 10% of training examples we use the null-style vector instead. The objective is next-token cross-entropy. This is a within-song prediction task, not supervision for transferring between two songs; repeated sections can still resemble one another.

The original sampler estimated the target interval from a proposed start, not the first retained onset. Silence before the first note could therefore shift the exclusion interval. For revalidation we used the actual retained notes and durations, selected a disjoint style window and required the wrong-song condition to draw from a different file. We kept the target tokens identical across the three conditions.

## 4.3 Explicit instrumentation and supervised baseline

The **genre-list baseline** lets pretrained AMT sample all accompaniment parts in one pass, masking programs outside a hand-written genre list. A **reference list** instead takes the programs of tracks with at least eight notes in a busy eight-bar reference window. When bass is fixed we exclude the control programs and bass family from this list. Permitting an instrument does not require the sampler to use it. A secondary variant generates three candidates with seeds 0, 1 and 2, then keeps the one most similar to the reference under the learned encoder.

The **layered system** uses the same pretrained AMT and reference list, but generates one eligible program per pass. Drums go first when present; other programs follow in descending order of reference activity. After each pass we turn the new notes into controls for the next. The order and program identities come from the reference, not its note-by-note rhythm or voicing. A restricted pass can still yield few notes. Layering costs one sampling pass per eligible instrument instead of one pass total. AMT comparisons use nucleus sampling with $p=0.95$ and seed 0 except in the reranking experiment.

For **Groove2Groove**, we send the source accompaniment without its melody and the reference excerpt to the authors' demo service. We scale the returned accompaniment to the source duration, remove any generated pitched part on the reserved lead program, and add back the same source melody. AMT instead generates from melody **and** bass controls. This is a comparison between end-to-end arrangements on the same musical pairs, not a controlled comparison of model architectures with identical inputs.

## 4.4 Why we changed the sampler

The original sampler could emit the same pitch repeatedly at one timestamp. Progress was measured in musical ticks, so the progress bar could show 99% while the decoder was still sampling. We stopped a resumed run after 16 hours and 33 minutes without a fourth completed layered pair. This is wall time, not measured GPU time. We kept the three completed arrangements as a pilot; they were not substituted into the final experiment.

The revised decoder masks duplicate instrument–pitch attacks at the same tick within each pass. It advances the earliest legal time after eight events at one tick and permits at most 24 events in a rolling second for a single instrument, or 96 for a joint pass. Rests count toward the budget. A 120-second deadline is checked between events in each pass; a timeout aborts the pass rather than scoring a truncated arrangement. Completed layers are checkpointed during evaluation. We also cache the transformer's previous states and restart from up to 170 recent triples when the context fills. These are engineering constraints, not learned musical rules. They can suppress legitimate dense passages, and the changed decoding procedure makes this a new experimental condition.

Before the benchmark, we tested the six instrument passes on one bar of song 001 with the country reference. Sampling took 5.1 seconds and resuming from the saved checkpoint reproduced the MIDI byte for byte. Four passes returned no notes: even a scheduled instrument may stay silent. A separate stress check repeatedly requested the earliest possible time for 5,000 events in each mode and confirmed the tick and rolling-second limits.
