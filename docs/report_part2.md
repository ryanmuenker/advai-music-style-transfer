# 5. Experiments and results

## 5.1 Does the encoder recognise another section of a song?

We trained a logistic regression and a 10-nearest-neighbour classifier on one window per training song and evaluated genre accuracy on two windows per held-out song. The uniform six-genre baseline is 16.7%. In a separate retrieval test, each of 478 test windows has one correct partner among the other 477: the other window from its own file. We repeated retrieval after independently shifting each window by up to six semitones. Our controls were the same network with random weights and 21 handcrafted features (fraction of time active, onsets per step and mean pitch for each instrument group).

{{encoder_table}}

Table 1. Genre accuracies and top-1 same-song retrieval rates on 239 XMIDI test songs. Higher is better; the shifted column measures retrieval under transposition, not classification of musical key.

{{encoder_readout}} The untrained encoder also retrieves many unshifted partners, so the raw same-song result alone overstates what learning contributes. The clearest improvement is robustness under pitch shifting. Conversely, handcrafted features give the highest linear genre accuracy; a labelled genre and the sound of one particular band are not interchangeable. The two-dimensional projection below illustrates local neighbourhoods but does not measure separability.

![Held-out XMIDI windows projected from the learned embedding by t-SNE. Each dot is a window; colours are dataset labels, not model predictions.](figures/style_map.png){width=65%}

## 5.2 Does the generator use the embedding?

We trained for 400 optimizer steps on an 8 GB laptop with 512-token sequences, batch size one, gradients accumulated over four sequences and a peak learning rate of 0.0001 (1,600 sequences; about 42 minutes). We compared the saved adapter and a zero-shift baseline on 30 excerpts sampled across the validation split (seed 0), not the first 30 files. We average over predicted tokens, excluding padding. The **style gap** is wrong-song minus right-song loss in nats per token. A positive gap favours the correct embedding. We also score the opening 64 events.

{{conditioning_readout}} Excluding silent style windows left these results unchanged. Fixed notes and preceding events may already reveal the band. The original run weighted accumulated batches equally; new training weights predicted tokens. We did not retrain to isolate the effect of this change.

![Training history under the original sampling rules. The corrected checkpoint comparison is given in the text; intermediate checkpoints were not re-evaluated.](figures/training_curve.png){width=93%}

## 5.3 Does the generated accompaniment resemble the intended reference?

We crossed two POP909 source songs with four references, one each labelled rock, jazz, classical and country. References were chosen for active instrumentation: within each genre we considered the first 12 sorted held-out filenames and favoured windows with more active tracks. This makes cross-instrument comparison informative but is not a random sample of bands. The same source and reference clips are reused across systems. All primary means use exactly these **eight matched pairs**; secondary ablations use the four references for song 001 alone.

We froze the eight original input excerpts to keep the comparison matched. We rescored the saved bounded genre-list and layered arrangements and the same Groove2Groove responses; we sent no new requests to the service. We regenerated all eight adapted outputs (four pairs with and without style) and reranked the original three candidates per pair after excluding the lead, as in the final similarity metric. The winning candidates did not change. No pilot arrangement contributes to these means.

**Content.** *Full chroma* compares pitch-class activity in the source and output, omitting drums. *Accompaniment chroma* removes the source melody and excludes AMT's lead and bass or Groove2Groove's restored lead from the output. We count each note in every 1/12-second frame it touches, including short attacks, smooth over two seconds, then average cosine similarity at one-second steps where either clip is active. Full chroma can reward copied controls; accompaniment chroma checks the new parts. Neither measures exact chord labels or voice leading.

**Reference match.** We remove the output lead program but retain bass for the style metrics. *Overlap* is the intersection divided by the union of active instrument groups (at least four onsets). *Profile similarity* is the cosine between output and reference vectors of the 21 handcrafted features, standardised using XMIDI validation statistics. *Encoder similarity* is the cosine between learned vectors. Either cosine can be negative. For each feature space, *retrieval* asks whether the intended reference has the highest cosine among the four; uniform guessing would score 25%. A correct answer identifies a clip from a small, deliberately diverse pool, not its genre in an open catalogue.

{{main_table}}

Table 2. Means on the eight identical source/reference pairs. Columns run from source fidelity to target instrumentation. A higher overlap means that similar groups are present, not that they play a similar groove.

{{main_style_table}}

Table 3. Top-1 identifications are counts out of eight, and cosine scores are means on the same pairs. “Profile” denotes the 21 handcrafted features.

{{main_readout}}

![Automatic scores for the three systems evaluated on all eight matched pairs.](figures/comparison.png){width=95%}

## 5.4 What changes in the ablations?

{{ablation_table}}

Table 4. All rows here use **the same four pairs for song 001**, including the layered row recomputed on that subset. Hits are counts out of four. The reference-list methods use the pretrained model; the embedding and null-style methods use the same adapted checkpoint.

{{ablation_readout}} Selection and evaluation with the same encoder are not independent evidence of improved musical style. Nor do similar average scores mean the generated note sequences are identical. These comparisons concern one source song; we do not pool them with Tables 2–3.

**Did the scorer hide generated notes?** The original unrestricted sampler could play on the lead or bass program. Since scoring removes both programs, it could discard new notes too. We checked all eight adapted outputs: each had exactly the 122 control notes on those programs, matching instrument, pitch and onset to 10 ms, including multiplicity. We found no extra attacks. Regenerating with both programs reserved left the reported scores unchanged.

In three of four cases both adapted conditions produced no new pitched notes beyond the two controls. The classical clip had one generated pitched note with the reference and nine without. Full chroma above 0.90 largely reflects copied notes. The genre list added no pitched notes in four of eight cases, whereas every layered output contained new pitched parts. Accompaniment chroma thus reflects whether the model wrote pitched parts at all as well as which pitches it chose.

## 5.5 What the failed pilot tells us

Only the rock, jazz and classical pairs for song 001 had complete layered outputs before the interruption. The table below restricts every method to those three identical inputs and labels the decoder used. It is a completion-selected subset, not a second independent evaluation.

{{pilot_table}}

Table 5. Same three inputs before and after the sampler change. Groove2Groove is unchanged. The controls affect sampling, context and runtime together, so we cannot attribute score changes to any one repair.

The eight bounded layered arrangements took 48–109 seconds each, with a median of 67 seconds, excluding model loading and scoring. We decoded the saved MIDIs and checked every generated part, excluding the fixed lead and bass. The original classical example contained 381 simultaneous attacks in one part; 379 shared a pitch. In all eight new arrangements the highest simultaneous count in any one generated part was eight, and no part repeated a pitch at the same onset. These are checks on the decoder's constraints, not evidence that the note density was musically appropriate.

## 5.6 Worked example: keep the tune, change the band

The seven clips in `docs/audio/` illustrate the measurements. For POP909 song 001, `source.mp3` supplies the melody and `reference.mp3` supplies the rock arrangement. Compare `layered.mp3` and `g2g.mp3` at the same phrase. In the piano rolls, colour identifies an instrument group, while note spacing and duration describe what that group plays.

**Listen to the ending.** At 20.96 seconds in `pilot_layered.mp3`, 288 of the original string track's 510 decoded notes begin simultaneously on the same pitch (General MIDI program 48, decoded with `pretty_midi`). In the repaired version, the string track has 260 notes and at most two attacks at any one time. Neither render was edited to remove notes. Once a group passes the four-onset activity threshold, its timing has no effect on the overlap score. Correct instrumentation can therefore coexist with an implausibly dense ending.

![POP909 song 001, its rock reference, and the two reference-guided arrangements. Each panel shows its own clip; the reference is not expected to share source notes.](figures/piano_rolls.png){width=85%}

For the within-clip demonstration, compare `reference_b.mp3` (jazz) with the second half of `morph.mp3`. With both full palettes, seeds 0–4 all generated only drums around the fixed parts: the drum kit was allowed throughout. We therefore tried a separate contrast condition that removes shared programs from both palettes. {{demo_readout}} In this example the new attacks change from a string ensemble (program 48) to piano (program 0), while the melody and bass controls continue. Sustaining notes can cross the boundary. This demonstration uses a discrete rule, not learned interpolation; it is excluded from all benchmark averages.

![The mid-phrase palette switch. Purple marks strings, orange marks piano, and the blue and green parts are source controls.](figures/morph.png){width=95%}

## 5.7 Can timing alone identify the reference?

The instrument profile rewards what the layered system explicitly requests. We therefore rescored **all 40 benchmark outputs** without using program identities as features, learned embeddings or pitches. We excluded AMT's fixed lead and bass and Groove2Groove's restored melody. We kept each full reference. The systems still differ in track count and in the role of bass: Groove2Groove generates its own, so it contributes to that system's timing scores.

We mapped attacks to the nearest sixteenth note on each clip's beat grid and retained the first eight four-beat bars. A chord or several tracks starting in the same slot count once. For each of 16 positions in a bar we counted how many bars had an attack there. We compared the resulting vectors by cosine, first across all generated parts, then on drums alone. A missing drum part scores zero against a drum reference. All four references contained drums. We compared each output to its intended reference **and to the other three**, splitting top-rank credit equally on ties. Random ranking gives 25%.

{{timing_table}}

Table 6. Eight matched pairs per row. “Other” is the mean cosine to the three unintended references for the preceding feature. “ID” is the fraction ranking the target first. Two genre-list outputs lacked drums; we kept both in the denominator.

The layered system identified **three of eight** references from all onsets and **one of eight** from drums, against eight of eight from the instrument profile. Its drum patterns were slightly closer to the wrong references on average. Groove2Groove had the highest drum similarity, but identified just three of eight by that feature. On the four song-001 ablations the adapted model identified **none** by all-onset timing, with or without the embedding.

{{spacing_table}}

Table 7. Mean absolute differences from the target in occupied slots per bar and in the fraction of occupied slots off quarter-note beats. Lower errors are better. IOI is cosine similarity of histograms of gaps between consecutive occupied slots, measured in sixteenths across the whole excerpt. Higher cosine is better.

Why can cosine approach one without identifying the right song? Layered outputs occupy 15.59 of 16 slots per bar on average. With so little space left, quite different arrangements have nearly flat onset profiles and many one-slot gaps. Even the wrong references score highly. These timing measures do not reward copying program names, but they still depend on density and which parts are present. They discard dynamics, fine timing and much of the order of events. Offbeat share is not a measure of syncopation.

## 5.8 Which hyperparameters changed the results?

**Training temperature.** A smaller contrastive temperature gives more weight to similar negatives. We trained six short runs from scratch using the same CNN as in Section 4.1. Within each seed, three identical initial models saw exactly the same 32 batches of 32 distinct songs (1,024 sampled without replacement), paired windows and pitch shifts. We used AdamW with the same one-cycle schedule peaking at 0.001 over 32 updates. Only temperature changed. We compared retrieval rather than raw training losses, whose scale changes with temperature.

{{temperature_table}}

Table 8. Transposed same-song retrieval on 426 fixed validation queries from 213 songs. “Initial” scores each seed's untrained network. Each column uses the same queries and candidate pool.

Temperature 0.10 had the highest two-seed mean after 32 updates, but 0.05 led for seed 0. The weakest setting, 0.20, ranked last for both seeds. **Every short run scored below its own initial network.** This rules out claiming an early improvement here. It does not tell us which temperature would win after 20 epochs. The original epoch-8 model was not replaced, and its test result is not a point on this validation curve.

**Decoding cutoff.** Top-p restricts sampling to the most probable tokens covering a chosen probability mass. We crossed two other POP909 songs (005 and 006) with active rock and jazz references from the XMIDI validation split. We used the same activity selection rule as before on two-bar clips. For each of four pairs and three seeds (0–2), we reset the random seed and varied only the cutoff. The current bounded decoder ran pretrained AMT in one pass with the same controls and reference-derived program mask within each pair. The cutoff order rotated across seeds. We kept every output, including those with no new notes.

{{cutoff_table}}

Table 9. Twelve matched runs at each cutoff. Empty means only the fixed controls remain; pitched means at least one new non-drum note. Slots, onset cosine and generated-accompaniment chroma are means. Time is median generation time on Apple M2, excluding model loading and scoring.

Only **two of 36** runs added pitched notes, both on song 005 with the rock reference and seed 2. At 0.95 the model occupied more slots and achieved higher mean onset similarity, but every nonempty accompaniment consisted entirely of drums. This does not justify choosing 0.95 as a better harmonic setting. Changing the cutoff alone did not reliably elicit the requested parts. The 12 trials per setting share just four pairs; they are not 12 independent songs. Neither experiment was used to retune the eight-bar benchmark.

# 6. Discussion and limitations

**Three distinct findings.** The encoder recognises related excerpts despite changes in key, while its linear genre accuracy does not exceed a three-statistic-per-group baseline. The learned generator improves token prediction, yet correct versus null style produces little separation on the transfer test. Explicit instrument selection addresses a narrower question and can be evaluated directly against the reference's band. It places no direct constraint on syncopation, bass motion, accent patterns or whether the parts sound convincing together. Groove2Groove's wider content input and paired training are important context for its results.

**What the design cannot establish.** Each benchmark reference represents a different genre; retrieval cannot distinguish following that specific performance from choosing a genre-typical palette. The same four references and two source songs recur, so eight pairs do not supply eight independent samples of bands or songs. Reported differences are descriptive, not estimates of population effects. In the main comparison AMT contributes one stochastic sample per condition. In the reranking ablation, selecting the best of three candidates changes the sampling budget. Results from the external service depend on its deployed model and defaults.

**What “fixed” means.** In all eight adapted clips, control velocities varied from 40 to 118 on input but were uniformly 72 on output. None of those controls exceeded AMT’s 9.99-second duration limit. Seven of eight bounded layered arrangements had generated notes extending beyond the excerpt, by up to 1.64 seconds. The current demo restores clipped controls directly and limits note ends. We rescored the saved music, including the pilot, counting short attacks. We did not replace the benchmark recordings or weights with development runs. We recovered archived settings from run records; new runs store settings with file hashes.

**Next experiment.** Hold the programs fixed and ask the model to follow two different grooves played by the same band. Use several references *within* each genre, vary source meter and tempo, and check for near-duplicate songs. Compare per-instrument accent positions and report variability across songs, references and seeds. More adapter training alone would not resolve these confounds.

# 7. Ethics and responsible use

A MIDI file can encode recognisable melodies and creative arrangements even without a recording. The output deliberately reuses the source melody; changing the instruments does not make that melody new. Different terms may apply to compositions, arrangements, dataset compilations, model weights, soundfonts and renders. For example, the Lakh collection is distributed under CC BY 4.0, but its maintainer notes that individual transcription credits are inconsistent (Raffel, 2016). Availability for download, a course setting or attribution alone does not establish permission for every downstream use. For public releases, document the sources and permissions for the particular inputs, soundfont and use; prefer consented, licensed or public-domain examples when provenance is uncertain.

Reference-conditioned outputs can evoke a recognisable artist or ensemble. Credit the source and reference separately, label which parts were generated, and do not imply endorsement. The explicit-list method reads programs and activity rather than copying the reference's note sequence, but this design does not rule out resemblance to existing works or memorisation by the pretrained generator. We have not performed a memorisation audit. A release review should check unusually close matches and provide a way to flag material or request removal. The Groove2Groove comparison sent excerpts to an external service; private or uncleared material should not be submitted without permission.

Finally, the seven General MIDI groupings, four-beat grid and genre labels privilege particular musical conventions. In this representation a drum kit and timing deviations can be central to a listener's sense of style but be reduced to a group identifier or disappear under quantisation. We do not present our measurements as universal definitions of musical style or quality.

# 8. Conclusion

The encoder recognised related passages across key shifts, but conditioning the generator on that embedding barely changed its prediction loss. In the benchmark, explicit scheduling improved instrumentation overlap over the genre list. In a separate development experiment, changing the sampling cutoff rarely produced pitched accompaniment. The clearest limit was timing: the layered arrangements identified all eight targets by instrument profile but only three by onset pattern. These results support changing **who plays** the accompaniment, not reliable control over **how they play**.

# 9. Reproducing the report

The repository separates model training and generation from document export. `mst.encoder_data`, `mst.train_encoder` and `mst.evaluate_encoder` implement the representation experiment; `mst.conditioned_data` and `mst.train_conditioned` build and train the additive adapter. `mst.evaluate_transfer` selects, generates and scores pairs, and `mst.transfer` supports single arrangements. The README gives data and environment setup. The eight-pair benchmark uses POP909 IDs 001 and 002, eight bars, the four references recorded in the results, and the system definitions in Section 4. Leave the two sources separate when interpreting the four-pair ablations.

The checkpoint archive `docs/checkpoints.zip` contains our encoder and adaptation weights, not the pretrained backbone or datasets. The README gives integrity checks and commands for restoring the weights, measuring rhythm and repeating the development experiment. For document export alone, run `python3 scripts/build_report.py` with Pandoc and XeLaTeX installed. Both documents use the archived evidence in `docs/results/`, demo metadata and figures. Export needs no model download, inference or external service.

# References

- Brunner, G., Wang, Y., Wattenhofer, R. & Zhao, S. (2018). [Symbolic Music Genre Transfer with CycleGAN](https://arxiv.org/abs/1809.07575). ICTAI.
- Chen, T., Kornblith, S., Norouzi, M. & Hinton, G. (2020). [A Simple Framework for Contrastive Learning of Visual Representations](https://proceedings.mlr.press/v119/chen20j.html). ICML.
- Cífka, O., Şimşekli, U. & Richard, G. (2020). [Groove2Groove: One-Shot Music Style Transfer with Supervision from Synthetic Data](https://doi.org/10.1109/TASLP.2020.3019642). IEEE/ACM Transactions on Audio, Speech, and Language Processing, 28, 2638–2650. [Demo and data](https://groove2groove.telecom-paris.fr/).
- Dai, S., Zhang, Z. & Xia, G. G. (2018). [Music Style Transfer: A Position Paper](https://arxiv.org/abs/1803.06841). International Workshop on Musical Metacreation.
- Hu, E. J., et al. (2021). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). arXiv:2106.09685.
- Min, L., Jiang, J., Xia, G. & Zhao, J. (2023). [Polyffusion: A Diffusion Model for Polyphonic Score Generation with Internal and External Controls](https://arxiv.org/abs/2307.10304). arXiv:2307.10304.
- Raffel, C. (2016). [Learning-Based Methods for Comparing Sequences, with Applications to Audio-to-MIDI Alignment and Matching](https://colinraffel.com/publications/thesis.pdf). Doctoral dissertation, Columbia University. [Lakh MIDI Dataset and attribution](https://colinraffel.com/projects/lmd/).
- Thickstun, J., Hall, D., Donahue, C. & Liang, P. (2023). [Anticipatory Music Transformer](https://arxiv.org/abs/2306.08620). arXiv:2306.08620. [Model checkpoint](https://huggingface.co/stanford-crfm/music-small-800k).
- Tian, S., Zhang, C., Yuan, W., Tan, W. & Zhu, W. (2025). [XMusic: Towards a Generalized and Controllable Symbolic Music Generation Framework](https://arxiv.org/abs/2501.08809). IEEE Transactions on Multimedia. [XMIDI dataset](https://github.com/xmusic-project/XMIDI_Dataset).
- Wang, Z., Wang, D., Zhang, Y. & Xia, G. (2020a). [Learning Interpretable Representation for Controllable Polyphonic Music Generation](https://arxiv.org/abs/2008.07122). ISMIR.
- Wang, Z., et al. (2020b). [POP909: A Pop-song Dataset for Music Arrangement Generation](https://arxiv.org/abs/2008.07142). ISMIR. [Dataset](https://github.com/music-x-lab/POP909-Dataset).
