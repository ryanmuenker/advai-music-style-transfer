import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mst.conditioned import CONTEXT, StyleConditionedAMT
from mst.conditioned_data import ConditionedDataset


@torch.no_grad()
def validate(model, data, seq_len, batch, device, amp, max_batches):
    model.eval()
    result = {}
    for label, shuffle in (("valid_loss", False), ("valid_loss_wrong_style", True)):
        ds = ConditionedDataset(data, "valid", seq_len, shuffle_style=shuffle, seed=0)
        losses = []
        for b, (ids, labels, style) in enumerate(DataLoader(ds, batch_size=batch)):
            if b >= max_batches:
                break
            with amp():
                losses.append(model.loss(ids.to(device), labels.to(device), style.to(device)).item())
        result[label] = sum(losses) / len(losses)
    result["style_gap"] = result["valid_loss_wrong_style"] - result["valid_loss"]
    model.train()
    return result


def main():
    ap = argparse.ArgumentParser(description="Train prefix + LoRA style conditioning on the Anticipatory Music Transformer")
    ap.add_argument("--data", required=True, help="from mst.conditioned_data")
    ap.add_argument("--base", default="stanford-crfm/music-small-800k")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix-len", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--style-dropout", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if device == "cuda" else nullcontext
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    model = StyleConditionedAMT(args.base, prefix_len=args.prefix_len, lora_r=args.lora_r).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.2f}M, device {device}")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=max(0.05, 3 / args.steps))

    seq_len = CONTEXT - args.prefix_len
    ds = ConditionedDataset(args.data, "train", seq_len)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True, num_workers=args.workers,
                        persistent_workers=args.workers > 0)
    history = [{"step": 0, **validate(model, args.data, seq_len, args.batch, device, amp, args.eval_batches)}]
    print(json.dumps(history[-1]))
    best = history[-1]["valid_loss"]

    step, micro, running, t0 = 0, 0, 0.0, time.time()
    model.train()
    while step < args.steps:
        for ids, labels, style in loader:
            with amp():
                loss = model.loss(ids.to(device), labels.to(device), style.to(device), args.style_dropout)
            scaler.scale(loss / args.grad_accum).backward()
            running += loss.item() / args.grad_accum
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
            if step % args.eval_every == 0 or step == args.steps:
                row = {"step": step, "train_loss": running / args.eval_every, "seconds": round(time.time() - t0),
                       **validate(model, args.data, seq_len, args.batch, device, amp, args.eval_batches)}
                running = 0.0
                history.append(row)
                print(json.dumps(row))
                if row["valid_loss"] < best:
                    best = row["valid_loss"]
                    model.save(args.out)
            if step >= args.steps:
                break
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "history.json").write_text(json.dumps(history, indent=2))
    print(f"best valid loss {best:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
