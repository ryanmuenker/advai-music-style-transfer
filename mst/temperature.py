import argparse
import hashlib
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

from mst.benchmark import write_json
from mst.encoder import StyleEncoder
from mst.encoder_data import PairDataset, WindowDataset
from mst.evaluate_encoder import retrieval
from mst.train_encoder import _schedule, train_step

TEMPERATURES = (0.05, 0.1, 0.2)
STEPS, BATCH, LR = 32, 32, 1e-3


@torch.inference_mode()
def _score(model, valid, device):
    model.eval()
    features, songs = [], []
    for x, song, _ in DataLoader(valid, batch_size=BATCH):
        features.append(model(x.to(device)).cpu())
        songs.append(song)
    return retrieval(torch.cat(features).numpy(), torch.cat(songs).numpy())


def _matched_runs(train, valid, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    order = rng.choice(len(train), (STEPS, BATCH), replace=False)
    initial = StyleEncoder()
    runs = {}
    for tau in TEMPERATURES:
        model = deepcopy(initial).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        runs[tau] = (model, opt, _schedule(opt, LR, STEPS))
    for indices in order:
        a, b, song, _ = default_collate([train.sample(int(i), rng) for i in indices])
        x = torch.cat((a, b)).to(device)
        labels = song.repeat(2).to(device)
        for tau, state in runs.items():
            train_step(*state, x, labels, tau)
    names = '\n'.join(train.store.name[order.ravel()])
    result = dict(seed=seed, order_sha256=hashlib.sha256(names.encode()).hexdigest(),
                  initial=_score(initial.to(device), valid, device),
                  trained=[dict(tau=tau, retrieval=_score(state[0], valid, device)) for tau, state in runs.items()])
    print(result, flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description='Matched short-run contrastive temperature experiment')
    ap.add_argument('--data', default='data/rolls/xmidi_subset.npz')
    ap.add_argument('--out', type=Path, default=Path('outputs/temperature.json'))
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if device == 'mps':
        torch.mps.set_per_process_memory_fraction(0.35)
    train = PairDataset(args.data)
    valid = WindowDataset(args.data, 'valid', per_song=2, transpose=6)
    results = dict(device=device, steps=STEPS, batch=BATCH, peak_lr=LR, train_pool=len(train),
                   valid_songs=len(valid.store), valid_queries=len(valid), transpose=6,
                   runs=[_matched_runs(train, valid, seed, device) for seed in (0, 1)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, results)


if __name__ == '__main__':
    main()
