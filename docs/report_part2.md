# 5. Experiments and results

## 5.1 Does the encoder recognise another section of a song?

We trained a logistic regression and a 10-nearest-neighbour classifier on one window per training song and evaluated genre accuracy on two windows per held-out song. The uniform six-genre baseline is 16.7%. In a separate retrieval test, each of 478 test windows has one correct partner among the other 477: the other window from its own file. We repeated retrieval after independently shifting each window by up to six semitones. Our controls were the same network with random weights and 21 handcrafted features (fraction of time active, onsets per step and mean pitch for each instrument group).

{{encoder_table}}

Table 1. Genre accuracies and top-1 same-song retrieval rates on 239 XMIDI test songs. Higher is better; the shifted column measures retrieval under transposition, not classification of musical key.

{{encoder_readout}} The untrained encoder also retrieves many unshifted partners, so the raw same-song result alone overstates what learning contributes. The clearest improvement is robustness under pitch shifting. Conversely, handcrafted features give the highest linear genre accuracy; a labelled genre and the sound of one particular band are not interchangeable. The two-dimensional projection below illustrates local neighbourhoods but does not measure separability.

![Held-out XMIDI windows projected from the learned embedding by t-SNE. Each dot is a window; colours are dataset labels, not model predictions.](figures/style_map.png){width=65%}

## 5.2 Does the generator use the embedding?

We trained the adapter and projector for 400 optimizer steps on an 8 GB laptop, with 512-token sequences, batch size one, gradients accumulated over four sequences and a peak learning rate of 0.0001 (1,600 sequences; about 42 minutes). We re-evaluated the saved step-400 adapter and an untrained, zero-shift baseline on 30 fixed validation excerpts. The **style gap** is wrong-song loss minus right-song loss in nats per token. A positive gap means the correct embedding helped prediction. We also score the opening 64 events, before much musical context has accumulated.

{{conditioning_readout}} The large improvement in prediction and the small effect of matching the reference answer different questions. Fixed notes and preceding events may already reveal the band. The short training run and the embedding's own limitations are alternative explanations; this experiment does not separate them.

![Training history under the original sampling rules. The corrected checkpoint comparison is given in the text; intermediate checkpoints were not re-evaluated.](figures/training_curve.png){width=93%}

## 5.3 Does the generated accompaniment resemble the intended reference?

We crossed two POP909 source songs with four references, one each labelled rock, jazz, classical and country. References were chosen for active instrumentation: within each genre we considered the first 12 sorted held-out filenames and favoured windows with more active tracks. This makes cross-instrument comparison informative but is not a random sample of bands. The same source and reference clips are reused across systems. All primary means use exactly these **eight matched pairs**; secondary ablations use the four references for song 001 alone.

We froze the eight original input excerpts to keep the comparison matched. We rescored the saved bounded genre-list and layered arrangements and the same Groove2Groove responses; we sent no new requests to the service. We regenerated all eight adapted outputs (four pairs with and without style) and reranked the original three candidates per pair after excluding the lead, as in the final similarity metric. The winning candidates did not change. No pilot arrangement contributes to these means.

**Content.** *Full chroma* compares pitch-class activity in the complete source and output, omitting drums. *Accompaniment chroma* compares the source without its melody to the generated pitched parts only: AMT's lead and bass control programs are removed; Groove2Groove's restored melody program is removed. We sample chroma at 12 Hz, smooth over two seconds, then average the cosine over one-second steps where at least one clip is active. The scale is 0–1. Full chroma can reward copied controls; accompaniment chroma is therefore a more informative check on the new parts. Neither measures exact chord labels or voice leading.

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

## 5.6 Listening example: keep the tune, change the band

Use the seven rendered clips in `docs/audio/` with the report. Listen first to `source.mp3` for the melody of POP909 song 001, then `reference.mp3` for the XMIDI rock band. Compare the repaired `layered.mp3` and `g2g.mp3` at the same phrase: can you still follow that melody? Which instrument groups enter, and do they play with the same density or accents as the reference? The piano rolls make the distinction visible: colour identifies an instrument group, while note spacing and duration describe what that group plays. This is one fixed example, not a listening study.

**Listen to the ending.** At 20.96 seconds in `pilot_layered.mp3`, 288 of the original string track's 510 decoded notes begin simultaneously on the same pitch (General MIDI program 48, decoded with `pretty_midi`). In the repaired version, the string track has 260 notes and at most two attacks at any one time. Neither render was edited to remove notes. Once a group passes the four-onset activity threshold, its timing has no effect on the overlap score. Correct instrumentation can therefore coexist with an implausibly dense ending.

![POP909 song 001, its rock reference, and the two reference-guided arrangements. Each panel shows its own clip; the reference is not expected to share source notes.](figures/piano_rolls.png){width=85%}

For the within-clip demonstration, compare `reference_b.mp3` (jazz) with the second half of `morph.mp3`. With both full palettes, seeds 0–4 all generated only drums around the fixed parts: the drum kit was allowed throughout. We therefore tried a separate contrast condition that removes shared programs from both palettes. {{demo_readout}} In this example the new attacks change from a string ensemble (program 48) to piano (program 0), while the melody and bass controls continue. Sustaining notes can cross the boundary. This demonstration uses a discrete rule, not learned interpolation; it is excluded from all benchmark averages.

![The mid-phrase palette switch. Purple marks strings, orange marks piano, and the blue and green parts are source controls.](figures/morph.png){width=95%}

# 6. Discussion and limitations

**Three distinct findings.** The encoder recognises related excerpts despite changes in key, while its linear genre accuracy does not exceed a three-statistic-per-group baseline. The learned generator improves token prediction, yet correct versus null style produces little separation on the transfer test. Explicit instrument selection addresses a narrower question and can be evaluated directly against the reference's band. It places no direct constraint on syncopation, bass motion, accent patterns or whether the parts sound convincing together. Groove2Groove's wider content input and paired training are important context for its results.

**What the design cannot establish.** Each reference represents a different genre; retrieval cannot distinguish following that specific performance from choosing a genre-typical palette. The same four references and two source songs recur, so eight pairs do not supply eight independent samples of bands or songs. Reported differences are descriptive, not estimates of population effects. AMT generally contributes one stochastic sample per condition; comparing the best of three encoder-ranked candidates to one unconstrained sample also changes the sampling budget. Results from the external service depend on its deployed model and defaults. Neither MIDI scores nor the included audio substitute for a blinded listening study.

**What changed after review.** We corrected the evaluation without retraining either model. We also found two ways a future run could mislead us: different files with the same name could reuse one arrangement, and rescoring could relabel an old output with new settings. We now reject ambiguous pairs, record the inputs and generation settings per output, and separate candidate selection from rescoring. For the archived comparison we reconstructed the settings of retained outputs from the original run records. We did not assume that every potential failure occurred in this experiment. In particular, corrected retrieval and validation changed, but the transfer means were stable at the reported precision.

**Next experiment.** Hold the set of programs fixed and ask the model to follow two different grooves played by that same band. A discriminating test would use several references *within* each genre, source songs with different meters and tempi, multiple generation seeds, and a nearest-neighbour audit for near-duplicate songs. Measure register, per-instrument onset patterns and accent positions in addition to membership; report variability across songs and references. In a blinded listening comparison, randomise system order and ask separate questions about melody recognisability, reference resemblance and musical coherence. More adapter training alone would not resolve the evaluation confounds.

# 7. Ethics and responsible use

A MIDI file can encode recognisable melodies and creative arrangements even without a recording. The output deliberately reuses the source melody; changing the instruments does not make that melody new. Different terms may apply to compositions, arrangements, dataset compilations, model weights, soundfonts and renders. For example, the Lakh collection is distributed under CC BY 4.0, but its maintainer notes that individual transcription credits are inconsistent (Raffel, 2016). Availability for download, a course setting or attribution alone does not establish permission for every downstream use. For public releases, document the sources and permissions for the particular inputs, soundfont and use; prefer consented, licensed or public-domain examples when provenance is uncertain.

Reference-conditioned outputs can evoke a recognisable artist or ensemble. Credit the source and reference separately, label which parts were generated, and do not imply endorsement. The explicit-list method reads programs and activity rather than copying the reference's note sequence, but this design does not rule out resemblance to existing works or memorisation by the pretrained generator. We have not performed a memorisation audit. A release review should check unusually close matches and provide a way to flag material or request removal. The Groove2Groove comparison sent excerpts to an external service; private or uncleared material should not be submitted without permission.

Finally, the seven General MIDI groupings, four-beat grid and genre labels privilege particular musical conventions. In this representation a drum kit and timing deviations can be central to a listener's sense of style but be reduced to a group identifier or disappear under quantisation. We do not present our measurements as universal definitions of musical style or quality.

# 8. Conclusion

The project produced two useful but different tools: a learned embedding that retrieves musically related sections, and an arranger that can assign reference instruments separate generated parts while protecting a source melody. The adapter experiment bridges the two technically, not convincingly in the measured outputs. The practical choice here is to use explicit instrument control when the goal is changing the band. The research question left open is harder: can the generator follow what that band **plays**, even when instrumentation offers no clue?

# 9. Reproducing the report

The repository separates model training and generation from document export. `mst.encoder_data`, `mst.train_encoder` and `mst.evaluate_encoder` implement the representation experiment; `mst.conditioned_data` and `mst.train_conditioned` build and train the additive adapter. `mst.evaluate_transfer` selects, generates and scores pairs, and `mst.transfer` supports single arrangements. The README gives data and environment setup. The eight-pair benchmark uses POP909 IDs 001 and 002, eight bars, the four references recorded in the results, and the system definitions in Section 4. Leave the two sources separate when interpreting the four-pair ablations.

To rebuild **both** documents, run `python3 scripts/build_report.py` at the repository root with Pandoc and XeLaTeX installed. The builder reads the evidence in `docs/results/`, including the original training history, corrected validation, encoder scores and pair-level results, plus the listening metadata and figures. It rejects incomplete comparisons and unverified sampler labels. No model download, inference or external demo call is required for export.

# References

- Brunner, G., Wang, Y., Wattenhofer, R. & Zhao, S. (2018). [Symbolic Music Genre Transfer with CycleGAN](https://arxiv.org/abs/1809.07575). ICTAI.
- Chen, T., Kornblith, S., Norouzi, M. & Hinton, G. (2020). [A Simple Framework for Contrastive Learning of Visual Representations](https://proceedings.mlr.press/v119/chen20j.html). ICML.
- Cífka, O., Şimşekli, U. & Richard, G. (2020). [Groove2Groove: One-Shot Music Style Transfer with Supervision from Synthetic Data](https://doi.org/10.1109/TASLP.2020.3019642). IEEE/ACM Transactions on Audio, Speech, and Language Processing, 28, 2638–2650. [Demo and data](https://groove2groove.telecom-paris.fr/).
- Dai, S., Zhang, Z. & Xia, G. G. (2018). [Music Style Transfer: A Position Paper](https://arxiv.org/abs/1803.06841). International Workshop on Musical Metacreation.
- Hu, E. J., et al. (2021). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). arXiv:2106.09685.
- Raffel, C. (2016). [Learning-Based Methods for Comparing Sequences, with Applications to Audio-to-MIDI Alignment and Matching](https://colinraffel.com/publications/thesis.pdf). Doctoral dissertation, Columbia University. [Lakh MIDI Dataset and attribution](https://colinraffel.com/projects/lmd/).
- Thickstun, J., Hall, D., Donahue, C. & Liang, P. (2023). [Anticipatory Music Transformer](https://arxiv.org/abs/2306.08620). arXiv:2306.08620. [Model checkpoint](https://huggingface.co/stanford-crfm/music-small-800k).
- Tian, S., Zhang, C., Yuan, W., Tan, W. & Zhu, W. (2025). [XMusic: Towards a Generalized and Controllable Symbolic Music Generation Framework](https://arxiv.org/abs/2501.08809). IEEE Transactions on Multimedia. [XMIDI dataset](https://github.com/xmusic-project/XMIDI_Dataset).
- Wang, Z., Wang, D., Zhang, Y. & Xia, G. (2020a). [Learning Interpretable Representation for Controllable Polyphonic Music Generation](https://arxiv.org/abs/2008.07122). ISMIR.
- Wang, Z., et al. (2020b). [POP909: A Pop-song Dataset for Music Arrangement Generation](https://arxiv.org/abs/2008.07142). ISMIR. [Dataset](https://github.com/music-x-lab/POP909-Dataset).
