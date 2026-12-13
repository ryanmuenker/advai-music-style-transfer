import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler

from mst.encoder import StyleEncoder, contrastive_loss, save
from mst.encoder_data import PairDataset
from mst.evaluate_encoder import evaluate


class _ContrastiveBatches(BatchSampler):
    def __init__(self, ds, batch, positives):
        if batch < 2 or len(ds) < 2:
            raise ValueError("Contrastive training requires --batch >= 2 and at least two training songs")
        self.genres = ds.store.genre if positives == "genre" else None
        if self.genres is not None and np.unique(self.genres).size < 2:
            raise ValueError("--positives genre requires at least two training genres")
        super().__init__(RandomSampler(ds), batch, drop_last=len(ds) % batch == 1)

    def __iter__(self):
        negatives = {}
        for indices in super().__iter__():
            if self.genres is not None:
                label = self.genres[indices[0]]
                if all(self.genres[i] == label for i in indices[1:]):
                    if label not in negatives:
                        negatives[label] = np.flatnonzero(self.genres != label)
                    choices = negatives[label]
                    indices[-1] = int(choices[torch.randint(len(choices), ()).item()])
            yield indices


def _schedule(opt, lr, steps):
    if steps <= 3:
        return torch.optim.lr_scheduler.ConstantLR(opt, factor=1.0, total_iters=steps)
    return torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=max(0.1, 3 / steps))


def train_step(model, opt, sched, x, labels, tau):
    loss = contrastive_loss(model.project(model(x)), labels, tau)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    sched.step()
    return loss.item()


def main():
    ap = argparse.ArgumentParser(description="Train the contrastive style encoder on XMIDI piano rolls")
    ap.add_argument("--data", default="data/rolls/xmidi.npz")
    ap.add_argument("--out", default="checkpoints/style_encoder.pt")
    ap.add_argument("--positives", choices=["song", "genre"], default="song",
                    help="song = self-supervised (two windows of one song); genre = supervised contrastive")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32, help="pairs per batch (use 128+ on a Colab GPU)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--max-transpose", type=int, default=6)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--mps-memory-fraction", type=float, default=0.35,
                    help="cap on Apple-GPU memory so an oversized batch errors out instead of freezing the machine")
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--eval-train-songs", type=int, default=2000)
    args = ap.parse_args()

    if args.epochs < 1 or args.eval_every < 1:
        ap.error("--epochs and --eval-every must be positive")
    if args.eval_train_songs < 0 or args.eval_train_songs == 1:
        ap.error("--eval-train-songs must be at least two, or zero for all training songs")
    ds = PairDataset(args.data, "train", args.max_transpose)
    try:
        batches = _ContrastiveBatches(ds, args.batch, args.positives)
    except ValueError as exc:
        ap.error(str(exc))
    with np.load(args.data) as cache:
        if "valid" not in cache["split"]:
            ap.error("Checkpoint selection requires songs in the valid split")
    metric = "linear_probe" if np.unique(ds.store.genre).size >= 2 else "same_song_retrieval"
    if metric == "same_song_retrieval":
        print("Only one training genre; skipping genre probes and selecting checkpoints by same-song retrieval")
    loader = DataLoader(ds, batch_sampler=batches, num_workers=args.workers, persistent_workers=args.workers > 0)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(args.mps_memory_fraction)
    model = StyleEncoder(width=args.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = _schedule(opt, args.lr, args.epochs * len(loader))
    print(f"{len(ds)} training songs, {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params, device {device}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for x1, x2, song, genre in loader:
            x = torch.cat([x1, x2]).to(device)
            ids = song if args.positives == "song" else genre
            labels = torch.cat([ids, ids]).to(device)
            total += train_step(model, opt, sched, x, labels, args.tau)
        row = {"epoch": epoch, "loss": total / len(loader), "seconds": round(time.time() - t0)}
        if device == "mps":
            row["gpu_mem_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            row.update(evaluate(model, args.data, device, max_train_songs=args.eval_train_songs))
            if row[metric] > best:
                best = row[metric]
                save(model, args.out, epoch=epoch, args=vars(args), metrics=row)
        history.append(row)
        print(json.dumps(row))
    Path(args.out).with_suffix(".history.json").write_text(json.dumps(history, indent=2))
    print(f"best valid {metric.replace('_', ' ')} {best:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
