# Presentation notes: what went wrong and what we learned

- **The progress bar measured musical time, not remaining compute.** The resumed evaluation ran for 16 h 33 min without saving another complete arrangement. A sampler can generate many events without advancing the musical clock. The initial 35-minute estimate extrapolated from three completed pairs and missed that failure mode. We stopped the job and canceled the queued morph. Next run: bound wall time, total events and events per tick; checkpoint each completed instrument; report timeouts rather than quietly replacing failed samples.
- **A correct band can play an implausible part.** Play the last second of `audio/pilot_layered.mp3`: 288 of the 510 decoded string notes start on one pitch at 20.96 s. Then play `audio/layered.mp3` for the same pair with the revised sampler: 260 string notes, at most two simultaneous onsets. Overlap rewards the presence of strings and misses the timing defect. The burst is observed; it does not explain every hour of runtime.
- **Fix the sampling rule, not the recording.** We masked repeated pitch attacks and bounded event density. We checked 5,000 earliest-time events in each mode, then a real country-reference bar (5.1 seconds, six passes, four silent). Restoring the checkpoint produced identical MIDI. The decoder now uses a cache and resets the context differently, so we ran a new comparison rather than filling missing cells with a new algorithm.
- **Verify the outputs, not just the progress bar.** All eight bounded layered runs completed in 48–109 seconds each (median 67 s). Across the saved arrangements, no generated part had more than eight simultaneous onsets or repeated the same pitch at a single onset. Show `results/layered_audit.json` if asked. This checks an engineering constraint, not listener preference.
- **Retrieval and control are different.** On disjoint passages, transposed retrieval was 63.4% versus 35.1% for the random encoder. That is same-song retrieval, not proof of disentangled style. The adapter reduced validation loss from 0.741 to 0.646 nats/token, yet substituting a different song cost just 0.0014 nats/token. Keep the learned result separate from the explicit instrument-mask result.
- **Token position was part of the pretrained model’s contract.** Prepending four style vectors shifted the time/duration/note triplets. The initial diagnostic loss rose from about 0.93 to 10.4. A zero-initialized additive projection preserved the token positions and the starting predictions. Check pretrained equivalence before training an adapter.
- **A switch in permissions need not change what plays.** With both reference palettes, seeds 0–4 added only drums. Removing instruments shared by the two references made the change testable: listen for string ensemble to piano at 10.67 s in `audio/morph.mp3`. This is a separate rule-based demo, not continuous learned style transfer.
- **High content scores can hide missing parts.** The adapted model scored above 0.90 on full chroma both with and without the reference, yet three of four clips in each condition had no newly generated pitched notes. On the eight-pair test, layering matched instrument groups at 0.958 vs 0.388 for the genre list. Groove2Groove led on generated harmony, 0.874 vs 0.784 for layering. The handcrafted profile retrieved 8/8 layered references; the learned encoder retrieved only 2/8. Say which metric you mean.
- **Permission is not participation.** Allowing all reference programs in one pass did not ensure that the model used them. Requesting one instrument per pass improved coverage on the completed examples, but cost more and did not impose the reference groove.
- **Compare like with like.** A shell quoting error initially evaluated only one source, and the scoring script summarized whichever MIDI files existed. The three completed pilot pairs are POP909 001 crossed with rock, jazz and classical. On those exact pairs, instrument-group overlap was 0.389 (genre list), 0.944 (layered), 1.000 (Groove2Groove); generated-only harmony was 0.714, 0.857, 0.887, respectively. Do not mix this completion-selected pilot with the eight-pair comparison.
- **Stopping the main process did not stop the queue.** An earlier watcher launched baseline work after a pause request. Cancel queued follow-on work first, stop the active job, then check for surviving processes. An ungenerated morph should never be presented as a demo result.

## What changed after the [25-point review](https://github.com/ryanmuenker/advai-music-style-transfer/pull/1#pullrequestreview-6312434650)

**The correction to present:** We tested whether the scorer was hiding a better model. It was possible in the code, but the saved music did not support that explanation. The encoder's retrieval result weakened slightly, and the measured benefit of the correct style was smaller than we first reported.

| Question | Before | After review |
|---|---:|---:|
| Overlapping test pairs out of 239 | 3 | 0 |
| Transposed retrieval, trained | 65.5% | 63.4% |
| Transposed retrieval, random | 37.4% | 35.1% |
| Wrong-song penalty, nats/token | 0.0036 | 0.0014 |
| Opening wrong-song penalty, nats/token | 0.0049 | −0.0002 |
| Generated harmony, adapted with style | 0.009 | 0.009 |
| Generated harmony, adapted without style | 0.037 | 0.037 |

The window selection moved other passages too; do not attribute the entire retrieval change to three overlaps. We used the saved epoch-8 encoder and step-400 adapter. The new checks cannot undo the original training choices.

### Questions to expect

- **Were the missing parts a scoring bug?** All eight original adapted clips had exactly 122 lead/bass attacks, matching the controls by program, pitch and 10 ms onset. Reserving those programs and rerunning all eight left the same pitched-note counts. Only the classical pair added any. [Control audit](results/control_audit.json)
- **Did reranking change the result?** We removed the fixed lead before ranking as well as scoring. The same candidate won in all four cases. Rescoring no longer selects or rewrites music. [Previous scores](results/pre_review/transfer.json) · [rechecked scores](results/transfer.json)
- **How did we address leakage?** We choose disjoint passages together, use actual retained note times including duration, require a different song for the negative comparison and avoid training on silent gaps. The original weights were not retrained. [Checkpoint comparison](results/revalidation.json)
- **Can we reproduce it?** Keep the 500-step learning-rate schedule and save step 400 separately. Sample the capped genre probe across classes rather than taking the first 2,000 files. Keep relative paths for nested MIDI libraries. Pair identifiers must be unique; verify input hashes, clip length and per-output settings rather than trusting filenames.
- **What happens with unusual MIDI?** Track indices distinguish unnamed melodies. Bass transposition stays in range. Clip boundaries and piano rolls retain sustained notes. Short excerpts are padded and silent ones get empty rolls. Ordinary reference names need an explicit genre in the benchmark. An empty reference palette is a missing result, not a successful arrangement.
- **What happens if it stalls again?** Expire old events by musical time as well as count. A failed layer retains its checkpoint; timeouts and remote failures are reported without blocking other pairs. Publish completed MIDIs atomically.
- **Does the demo upload songs?** No. The evaluation CLI also defaults to local systems now. Only explicit Groove2Groove evaluation sends excerpts externally. We reused the archived responses during review and restricted checkpoint loading to tensors and supported metadata.
