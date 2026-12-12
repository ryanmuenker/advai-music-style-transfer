import math
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from anticipation.config import TIME_RESOLUTION
from anticipation.vocab import DUR_OFFSET, NOTE_OFFSET, TIME_OFFSET
from transformers import GPT2Config, GPT2LMHeadModel

from mst.conditioned import StyleConditionedAMT, checkpoint_dir, is_conditioned
from mst.conditioned_data import CACHE_VERSION
from mst.train_conditioned import _backward, _schedule, _training_loader, _update, validate


class StyleScores(torch.nn.Module):
    vocab = NOTE_OFFSET + 128

    def __init__(self):
        super().__init__()
        self.null_style = torch.zeros(1)
        self.examples = []

    def logits(self, ids, style):
        self.examples.extend(zip((ids[:, 3] - NOTE_OFFSET).tolist(), style[:, 0].tolist()))
        scores = torch.zeros(*ids.shape, self.vocab)
        scores[:, :, TIME_OFFSET + 1] = style
        return scores


class TrainingTests(unittest.TestCase):
    def cache(self, counts, split="valid"):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "songs.npz"
        n = len(counts)
        songs = np.arange(n)
        offsets = np.arange(n + 1)
        events = np.array([(TIME_OFFSET, DUR_OFFSET + TIME_RESOLUTION, NOTE_OFFSET + i) for i in songs])
        beats = np.arange(64, dtype=np.float32)
        np.savez(path, cache_version=CACHE_VERSION, split=[split] * n, events=np.repeat(events, counts, axis=0),
                 event_offsets=np.cumsum([0, *counts]), end_ticks=np.full(sum(counts), TIME_RESOLUTION),
                 beats=np.tile(beats, n), beat_offsets=offsets * len(beats), win_starts=np.full(n, 128),
                 win_offsets=offsets, embs=(songs + 10)[:, None])
        return path

    def test_capped_validation_uses_same_distributed_sample_for_every_condition(self):
        path = self.cache([1] * 110)
        model = StyleScores()
        for _ in range(2):
            validate(model, path, 4, 1, "cpu", nullcontext, 30)
        self.assertEqual(model.examples[:90], model.examples[90:])
        right, wrong, null = model.examples[:30], model.examples[30:60], model.examples[60:90]
        songs = [song for song, _ in right]
        self.assertEqual(len(set(songs)), 30)
        self.assertIn(0, {i // 10 for i in songs})
        self.assertIn(10, {i // 10 for i in songs})
        self.assertEqual(right, [(i, i + 10) for i in songs])
        self.assertEqual([song for song, _ in wrong], songs)
        self.assertTrue(all(i + 10 != style for i, style in wrong))
        self.assertEqual(null, [(i, 0) for i in songs])

    def test_token_weighting_for_unequal_padded_sequences(self):
        path = self.cache([1, 171])
        result = validate(StyleScores(), path, 512, 1, "cpu", nullcontext, 2)
        short, long = (math.log(StyleScores.vocab - 1 + math.exp(s)) for s in (10, 11))
        full = (3 * short + 511 * long) / 514
        head = (3 * short + 192 * long) / 195
        self.assertAlmostEqual(result["valid_loss"], full, delta=1e-4)
        self.assertAlmostEqual(result["opening_loss"], head, delta=1e-4)
        self.assertAlmostEqual(result["style_gap"], (3 * long + 511 * short) / 514 - full, delta=1e-4)
        self.assertAlmostEqual(result["opening_gap_wrong_style"], (3 * long + 192 * short) / 195 - head, delta=1e-4)
        self.assertAlmostEqual(result["opening_gap_no_style"], math.log(StyleScores.vocab) - head, delta=1e-4)

    def test_training_keeps_partial_batches_and_rejects_empty_split(self):
        for count in (1, 7, 9):
            loader = _training_loader(self.cache([1] * count, "train"), 4, 8, 0)
            self.assertEqual(sum(len(ids) for ids, _, _ in loader), count)
        with self.assertRaisesRegex(ValueError, "No songs in the train split"):
            _training_loader(self.cache([1]), 4, 8, 0)

    def tiny_model(self, root):
        base = root / "base"
        config = GPT2Config(vocab_size=16, bos_token_id=0, eos_token_id=15, n_positions=8, n_embd=8,
                            n_head=1, n_layer=1, layer_norm_epsilon=1.0)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            GPT2LMHeadModel(config).save_pretrained(base)
            return StyleConditionedAMT(str(base), style_dim=2, lora_r=2).eval()

    def test_padded_microbatches_match_joint_token_mean_before_clipping(self):
        with TemporaryDirectory() as tmp:
            model = self.tiny_model(Path(tmp))
            param = model.style_proj[-1].bias
            opt = torch.optim.SGD([param], lr=1.0)
            sched = _schedule(opt, 1.0, 1)
            scaler = torch.amp.GradScaler("cpu")
            ids = torch.tensor([[0, 1, 0, 0, 0], [0, 2, 2, 2, 2]])
            labels = torch.tensor([[0, 1, -100, -100, -100], [0, 2, 2, 2, 2]])
            style = torch.zeros(2, 2)
            mean = model.loss(ids, labels, style)
            expected, = torch.autograd.grad(mean, param)
            loss_sum = tokens = 0
            for batch in zip(ids.split(1), labels.split(1), style.split(1)):
                loss, count = _backward(model, batch, 0.0, nullcontext, scaler)
                loss_sum += loss.item()
                tokens += count
            self.assertAlmostEqual(loss_sum / tokens, mean.item(), places=5)
            self.assertTrue(_update(scaler, opt, [param], sched, tokens))
            torch.testing.assert_close(param.detach(), -expected)

    def test_interrupted_checkpoint_keeps_best_and_final_snapshots_independent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = self.tiny_model(root)
            best = root / "best"
            final = best / "step-400"

            def publish(path, step):
                with torch.no_grad():
                    next(p for p in model.lm.parameters() if p.requires_grad).fill_(step)
                    model.style_proj[-1].bias.fill_(step)
                    model.null_style.fill_(step)
                model.save(path, step=step)

            def check(path, step):
                self.assertTrue(is_conditioned(path))
                loaded = StyleConditionedAMT.load(path)
                adapter = next(p for p in loaded.lm.parameters() if p.requires_grad)
                for weight in (adapter, loaded.style_proj[-1].bias, loaded.null_style):
                    self.assertTrue(torch.all(weight == step))
                state = torch.load(checkpoint_dir(path) / "style.pt", weights_only=True)
                self.assertEqual(state["step"], step)

            def interrupt(*args):
                raise OSError("interrupted after adapter write")

            publish(best, 100)
            previous = checkpoint_dir(best)
            publish(final, 400)
            with model.style_proj.register_state_dict_pre_hook(interrupt):
                for path in (best, final):
                    with self.assertRaisesRegex(OSError, "interrupted"):
                        publish(path, 500)
            check(best, 100)
            check(final, 400)
            publish(best, 600)
            check(best, 600)
            check(previous, 100)
            check(final, 400)

    def test_overflow_retries_same_step_even_on_short_schedules(self):
        for steps in (1, 2, 3, 4):
            with self.subTest(steps=steps):
                weight = torch.nn.Parameter(torch.tensor(1.0))
                opt = torch.optim.SGD([weight], lr=0.1)
                sched = _schedule(opt, 0.1, steps)
                scaler = torch.amp.GradScaler("cpu", growth_interval=1)
                initial_lr = opt.param_groups[0]["lr"]
                scaler.scale(weight * float("inf")).backward()
                self.assertFalse(_update(scaler, opt, [weight], sched, 1))
                self.assertEqual(weight.item(), 1.0)
                self.assertEqual(opt.param_groups[0]["lr"], initial_lr)
                for i in range(steps):
                    before = weight.item()
                    scaler.scale(weight.square()).backward()
                    self.assertTrue(_update(scaler, opt, [weight], sched, 4))
                    self.assertLess(weight.item(), before)
                    if i == 0:
                        self.assertAlmostEqual(weight.item(), 1 - initial_lr / 2)
                self.assertEqual(sched.last_epoch, steps)
