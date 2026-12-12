import time
from collections import deque

import torch
from anticipation import ops, sample
from anticipation.config import DELTA, MAX_INSTR, MAX_PITCH, MAX_TIME, TIME_RESOLUTION
from anticipation.vocab import ANTICIPATE, ATIME_OFFSET, AUTOREGRESS, DUR_OFFSET, NOTE_OFFSET, REST

from mst.conditioned import CONTEXT


class EventClock:
    def __init__(self, single):
        self.recent = deque(maxlen=24 if single else 96)
        self.at_tick = set()
        self.count = 0

    def earliest(self):
        if not self.recent:
            return 0
        tick = self.recent[-1] + int(self.count >= 8)
        if len(self.recent) == self.recent.maxlen:
            tick = max(tick, self.recent[0] + TIME_RESOLUTION)
        return tick

    def record(self, tick, note):
        if not self.recent or tick != self.recent[-1]:
            self.at_tick.clear()
            self.count = 0
        self.recent.append(tick)
        self.count += 1
        if note != REST:
            self.at_tick.add(note)


def _draw(logits, top_p):
    probs = sample.nucleus(logits.float().cpu(), top_p).softmax(0)
    return int(torch.multinomial(probs, 1))


def _program_mask(allowed):
    mask = torch.zeros(MAX_INSTR, dtype=torch.bool)
    if allowed is not None:
        mask.fill_(True)
        mask[allowed] = False
    return mask


@torch.inference_mode()
def generate(model, controls, length, allowed, top_p, schedule=None, then=None, switch_ticks=None, progress=None):
    end = int(length * TIME_RESOLUTION)
    deadline = time.monotonic() + 120
    clock = EventClock(allowed is not None and len(allowed) == 1)
    first = _program_mask(allowed)
    second = _program_mask(then) if then is not None else None
    instruments = set(ops.get_instruments(controls))
    if allowed is None:
        first[list(instruments)] = True
    start = ANTICIPATE if controls else AUTOREGRESS
    cursor = tick = offset = consumed = 0
    history, events = [], []
    cache = None

    def predict(tokens):
        nonlocal cache
        ids = torch.tensor([tokens], device=model.device)
        output = model(ids, cache=cache, use_cache=True, logits_to_keep=1)
        cache = output.cache
        return output.logits[0, -1]

    while clock.earliest() < end:
        if progress is not None:
            progress(tick / end)
        if time.monotonic() >= deadline:
            raise TimeoutError(f"120 s sampling budget exhausted at tick {tick}/{end} for {allowed}")
        horizon = tick + DELTA * TIME_RESOLUTION
        while cursor < len(controls) and controls[cursor] - ATIME_OFFSET <= horizon:
            history.extend(controls[cursor:cursor + 3])
            cursor += 3
        time_full = horizon - offset >= MAX_TIME
        if len(history) + 3 > CONTEXT or time_full:
            if len(history) > 510:
                history = history[-510:]
            if time_full:
                history = ops.clip(history, tick - MAX_TIME // 2, horizon, clip_duration=False, seconds=False)
            offset = min(tick, ops.min_time(history, seconds=False))
            cache = None
        if schedule is not None:
            model.style = schedule(tick)
            cache = None
        tokens = history[consumed:] if cache is not None else history.copy()
        time_slot = -consumed % 3 if cache is not None else 0
        tokens[time_slot::3] = [t - offset for t in tokens[time_slot::3]]
        if cache is None:
            tokens.insert(0, start)
        lower = clock.earliest() - offset
        logits = predict(tokens)
        onset = lower + _draw(logits[lower:DUR_OFFSET], top_p)
        remaining = end - (onset + offset)
        if remaining <= 0:
            break
        stop = min(NOTE_OFFSET, DUR_OFFSET + remaining + 1)
        programs = second if second is not None and onset + offset >= switch_ticks else first
        if len(instruments) >= 15:
            programs = programs | _program_mask(list(instruments))
        durations = predict([onset])[DUR_OFFSET:stop]
        duration = DUR_OFFSET if programs.all() else DUR_OFFSET + _draw(durations, top_p)
        if duration == DUR_OFFSET:
            note = REST
        else:
            notes = predict([duration])[NOTE_OFFSET:REST].float().cpu()
            notes.view(MAX_INSTR, MAX_PITCH)[programs] = -torch.inf
            if tick == onset + offset:
                for previous in clock.at_tick:
                    notes[previous - NOTE_OFFSET] = -torch.inf
            note = NOTE_OFFSET + _draw(notes, top_p)
        tick = onset + offset
        clock.record(tick, note)
        history.extend((tick, duration, note))
        consumed = len(history) - (2 if note == REST else 1)
        if note != REST:
            instruments.add((note - NOTE_OFFSET) // MAX_PITCH)
            events.extend((tick, duration, note))
    return events
