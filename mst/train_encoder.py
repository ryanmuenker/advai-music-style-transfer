import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mst.encoder import StyleEncoder, contrastive_loss, save
from mst.encoder_data import PairDataset
from mst.evaluate_encoder import evaluate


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

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(args.mps_memory_fraction)
    ds = PairDataset(args.data, "train", args.max_transpose)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True, num_workers=args.workers,
                        persistent_workers=args.workers > 0)
    model = StyleEncoder(width=args.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(loader), pct_start=0.1)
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
            loss = contrastive_loss(model.project(model(x)), labels, args.tau)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        row = {"epoch": epoch, "loss": total / len(loader), "seconds": round(time.time() - t0)}
        if device == "mps":
            row["gpu_mem_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            row.update(evaluate(model, args.data, device, max_train_songs=args.eval_train_songs))
            if row["linear_probe"] > best:
                best = row["linear_probe"]
                save(model, args.out, epoch=epoch, args=vars(args), metrics=row)
        history.append(row)
        print(json.dumps(row))
    Path(args.out).with_suffix(".history.json").write_text(json.dumps(history, indent=2))
    print(f"best valid linear probe {best:.3f} -> {args.out}")


if __name__ == "__main__":
    main()
