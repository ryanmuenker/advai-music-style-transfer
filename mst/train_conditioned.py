import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mst.conditioned import CONTEXT, StyleConditionedAMT
from mst.conditioned_data import ConditionedDataset

OPENING = 1 + 3 * 64


def token_loss(logits, labels):
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1),
                           ignore_index=-100).item()


def release(device):
    if device == "mps":
        torch.mps.empty_cache()


@torch.no_grad()
def validate(model, data, seq_len, batch, device, amp, max_batches):
    model.eval()
    sums = {}
    conditions = (("right", False, False), ("wrong", True, False), ("none", False, True))
    for name, shuffle, null in conditions:
        ds = ConditionedDataset(data, "valid", seq_len, shuffle_style=shuffle, seed=0)
        full, opening, n = 0.0, 0.0, 0
        for b, (ids, labels, style) in enumerate(DataLoader(ds, batch_size=batch)):
            if b >= max_batches:
                break
            labels = labels.to(device)
            style = model.null_style.expand_as(style) if null else style.to(device)
            with amp():
                logits = model.logits(ids.to(device), style)
            head = labels.clone()
            head[:, OPENING:] = -100
            full += token_loss(logits, labels)
            opening += token_loss(logits, head)
            n += 1
            del logits
            release(device)
        sums[name] = (full / n, opening / n)
    model.train()
    return {
        "valid_loss": sums["right"][0],
        "style_gap": sums["wrong"][0] - sums["right"][0],
        "opening_loss": sums["right"][1],
        "opening_gap_wrong_style": sums["wrong"][1] - sums["right"][1],
        "opening_gap_no_style": sums["none"][1] - sums["right"][1],
    }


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

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(args.mps_memory_fraction)
    amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if device == "cuda" else nullcontext
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    model = StyleConditionedAMT(args.base, lora_r=args.lora_r).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.2f}M, device {device}", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=max(0.05, 3 / args.steps))

    seq_len = min(args.seq_len, CONTEXT)
    ds = ConditionedDataset(args.data, "train", seq_len)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True, num_workers=args.workers,
                        persistent_workers=args.workers > 0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    history = [{"step": 0, **validate(model, args.data, seq_len, args.batch, device, amp, args.eval_batches)}]
    print(json.dumps(history[-1]), flush=True)
    best = float("inf")

    step, micro, running, since_eval, t0 = 0, 0, 0.0, 0, time.time()
    done = False
    model.train()
    while not done:
        for ids, labels, style in loader:
            with amp():
                loss = model.loss(ids.to(device), labels.to(device), style.to(device), args.style_dropout)
            scaler.scale(loss / args.grad_accum).backward()
            running += loss.item() / args.grad_accum
            del loss
            release(device)
            micro += 1
            if micro % args.grad_accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            since_eval += 1
            out_of_time = args.max_minutes is not None and time.time() - t0 > 60 * args.max_minutes
            done = step >= stop_step or out_of_time
            if step % args.eval_every == 0 or done:
                row = {"step": step, "train_loss": running / since_eval, "seconds": round(time.time() - t0),
                       **validate(model, args.data, seq_len, args.batch, device, amp, args.eval_batches)}
                if device == "mps":
                    row["gpu_mem_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
                running, since_eval = 0.0, 0
                history.append(row)
                print(json.dumps(row), flush=True)
                (out / "history.json").write_text(json.dumps(history, indent=2))
                if row["valid_loss"] < best:
                    best = row["valid_loss"]
                    model.save(out, step=step)
            if done:
                break
    final = out / f"step-{step}"
    model.save(final, step=step)
    print(f"final step {step} -> {final}")
    print(f"best valid loss {best:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
