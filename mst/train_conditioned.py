import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mst.benchmark import write_json
from mst.conditioned import CONTEXT, StyleConditionedAMT
from mst.conditioned_data import ConditionedDataset

OPENING = 1 + 3 * 64


def token_loss(logits, labels):
    targets = labels[:, 1:]
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), targets.reshape(-1),
                           ignore_index=-100, reduction="none").view_as(targets)


def release(device):
    if device == "mps":
        torch.mps.empty_cache()


@torch.no_grad()
def validate(model, data, seq_len, batch, device, amp, max_batches):
    if max_batches < 1:
        raise ValueError("Validation needs at least one batch")
    ds = ConditionedDataset(data, "valid", seq_len, shuffle_style=True, seed=0)
    indices = np.random.default_rng(0).permutation(len(ds))[:batch * max_batches]
    loader = DataLoader(ds, batch_size=batch, sampler=indices)
    model.eval()
    sums = {}
    conditions = (("right", False, False), ("wrong", True, False), ("none", False, True))
    for name, shuffle, null in conditions:
        ds.shuffle_style = shuffle
        full = opening = 0.0
        count = opening_count = 0
        for ids, labels, style in loader:
            valid = labels[:, 1:] != -100
            count += valid.sum().item()
            opening_count += valid[:, :OPENING - 1].sum().item()
            style = model.null_style.expand_as(style) if null else style.to(device)
            with amp():
                logits = model.logits(ids.to(device), style)
            losses = token_loss(logits, labels.to(device))
            full += losses.sum().item()
            opening += losses[:, :OPENING - 1].sum().item()
            del logits, losses
            release(device)
        sums[name] = (full / count, opening / opening_count)
    model.train()
    return {
        "valid_loss": sums["right"][0],
        "style_gap": sums["wrong"][0] - sums["right"][0],
        "opening_loss": sums["right"][1],
        "opening_gap_wrong_style": sums["wrong"][1] - sums["right"][1],
        "opening_gap_no_style": sums["none"][1] - sums["right"][1],
    }


def _training_loader(data, seq_len, batch, workers):
    ds = ConditionedDataset(data, "train", seq_len)
    return DataLoader(ds, batch_size=batch, shuffle=True, num_workers=workers, persistent_workers=workers > 0)


def _schedule(opt, lr, steps):
    if steps <= 3:
        return torch.optim.lr_scheduler.ConstantLR(opt, factor=1.0, total_iters=steps)
    return torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=max(0.05, 3 / steps))


def _backward(model, batch, style_dropout, amp, scaler):
    ids, labels, style = batch
    tokens = (labels[:, 1:] != -100).sum().item()
    device = model.device
    with amp():
        loss = model.loss(ids.to(device), labels.to(device), style.to(device), style_dropout, reduction="sum")
    scaler.scale(loss).backward()
    return loss.detach(), tokens


def _update(scaler, opt, params, sched, tokens):
    scaler.unscale_(opt)
    for param in params:
        if param.grad is not None:
            param.grad.div_(tokens)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    scale = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    if scaler.get_scale() < scale:
        return False
    sched.step()
    return True


def main():
    ap = argparse.ArgumentParser(description="Train additive style conditioning + LoRA on the Anticipatory Music Transformer")
    ap.add_argument("--data", required=True, help="from mst.conditioned_data")
    ap.add_argument("--base", default="stanford-crfm/music-small-800k")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=CONTEXT, help="tokens per training sequence")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--stop-step", type=int, help="stop at this optimizer step while scheduling for --steps")
    ap.add_argument("--max-minutes", type=float, help="stop early after this much training time")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--style-dropout", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--mps-memory-fraction", type=float, default=0.6,
                    help="cap on Apple-GPU memory so an oversized batch errors out instead of freezing the machine")
    args = ap.parse_args()
    stop_step = args.steps if args.stop_step is None else args.stop_step
    if not 1 <= stop_step <= args.steps:
        ap.error("--stop-step must be between 1 and --steps")

    if min(args.batch, args.grad_accum, args.eval_every, args.eval_batches) < 1:
        ap.error("--batch, --grad-accum, --eval-every and --eval-batches must be positive")
    seq_len = min(args.seq_len, CONTEXT)
    loader = _training_loader(args.data, seq_len, args.batch, args.workers)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(args.mps_memory_fraction)
    amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if device == "cuda" else nullcontext
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    model = StyleConditionedAMT(args.base, lora_r=args.lora_r).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.2f}M, device {device}", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = _schedule(opt, args.lr, args.steps)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    history = [{"step": 0, **validate(model, args.data, seq_len, args.batch, device, amp, args.eval_batches)}]
    print(json.dumps(history[-1]), flush=True)
    best = float("inf")

    step = micro = running_tokens = pending_tokens = 0
    running = pending = 0.0
    t0 = time.time()
    done = False
    model.train()
    while not done:
        for batch in loader:
            loss, tokens = _backward(model, batch, args.style_dropout, amp, scaler)
            pending += loss
            pending_tokens += tokens
            release(device)
            micro += 1
            if micro % args.grad_accum:
                continue
            if _update(scaler, opt, params, sched, pending_tokens):
                step += 1
                running_tokens += pending_tokens
                running += pending.item()
            pending = 0.0
            pending_tokens = 0
            out_of_time = args.max_minutes is not None and time.time() - t0 > 60 * args.max_minutes
            done = step >= stop_step or out_of_time
            if running_tokens and (step % args.eval_every == 0 or done):
                row = {"step": step, "train_loss": running / running_tokens, "seconds": round(time.time() - t0),
                       **validate(model, args.data, seq_len, args.batch, device, amp, args.eval_batches)}
                if device == "mps":
                    row["gpu_mem_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
                running, running_tokens = 0.0, 0
                history.append(row)
                print(json.dumps(row), flush=True)
                write_json(out / "history.json", history)
                if row["valid_loss"] < best:
                    best = row["valid_loss"]
                    model.save(out, step=step)
            if done:
                break
    final = out / f"step-{step}"
    model.save(final, step=step)
    print(f"final step {step} -> {final}")
    if step:
        print(f"best valid loss {best:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
