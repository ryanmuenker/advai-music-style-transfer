import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from mst.encoder import StyleEncoder, load
from mst.encoder_data import WindowDataset
from mst.instruments import XMIDI_GENRES


@torch.no_grad()
def embed(model, ds, device, batch=64):
    model.eval()
    out, songs, genres = [], [], []
    for x, song, genre in DataLoader(ds, batch_size=batch, num_workers=2):
        out.append(model(x.to(device)).float().cpu())
        songs.append(song)
        genres.append(genre)
    return torch.cat(out).numpy(), torch.cat(songs).numpy(), torch.cat(genres).numpy()


def handcrafted(ds):
    feats, songs, genres = [], [], []
    for x, song, genre in ds:
        active = (x > 0).float()
        onsets = (x == 1).float()
        pitch = torch.arange(128, dtype=torch.float32)[None, :, None]
        mean_pitch = (active * pitch).sum((1, 2)) / active.sum((1, 2)).clamp(min=1)
        feats.append(torch.cat([active.amax(1).mean(1), onsets.sum((1, 2)) / x.shape[-1], mean_pitch / 127]))
        songs.append(song)
        genres.append(genre)
    return torch.stack(feats).numpy(), np.array(songs), np.array(genres)


def retrieval(x, songs):
    x = StandardScaler().fit_transform(x)
    unit = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-9)
    sim = unit @ unit.T
    np.fill_diagonal(sim, -np.inf)
    return float((songs[sim.argmax(1)] == songs).mean())


def scores(train, test, test_transposed=None):
    (xtr, _, ytr), (xte, ste, yte) = train, test
    with threadpool_limits(1):
        probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(xtr, ytr)
        knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=min(10, len(ytr)), metric="cosine"))
        knn.fit(xtr, ytr)
        result = {"linear_probe": float(probe.score(xte, yte)), "knn": float(knn.score(xte, yte)),
                  "same_song_retrieval": retrieval(xte, ste)}
        if test_transposed is not None:
            result["retrieval_transposed"] = retrieval(test_transposed[0], test_transposed[1])
    return result, probe.predict(xte)


def style_map(x, genres, path):
    if len(x) < 2:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    with threadpool_limits(1):
        tsne = TSNE(init="pca", perplexity=min(30, len(x) - 1), random_state=0)
        xy = tsne.fit_transform(StandardScaler().fit_transform(x))
    fig, ax = plt.subplots(figsize=(7, 6))
    for g, name in enumerate(XMIDI_GENRES):
        m = genres == g
        ax.scatter(xy[m, 0], xy[m, 1], s=6, alpha=0.7, label=name)
    ax.legend(markerscale=3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Style embeddings (t-SNE), held-out XMIDI songs")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _stratified_indices(genres, count):
    if count < 2:
        raise ValueError("The genre probe requires at least two training songs")
    rng = np.random.default_rng(0)
    labels, sizes = np.unique(genres, return_counts=True)
    if count < len(labels):
        labels = rng.choice(labels, count, replace=False)
        quotas = np.ones(count, dtype=int)
    else:
        remaining = count - len(labels)
        cumulative = np.cumsum(sizes - 1) * remaining // (len(genres) - len(labels))
        quotas = 1 + np.diff(cumulative, prepend=0)
    return np.concatenate([rng.choice(np.flatnonzero(genres == label), quota, replace=False)
                           for label, quota in zip(labels, quotas)])


def evaluate(model, data, device, train_split="train", test_split="valid", max_train_songs=None):
    train_ds = WindowDataset(data, train_split, per_song=1)
    if max_train_songs and max_train_songs < len(train_ds):
        indices = _stratified_indices(train_ds.store.genre, max_train_songs)
        train_ds.items = [train_ds.items[i] for i in indices]
    test_ds = WindowDataset(data, test_split, per_song=2)
    result, _ = scores(embed(model, train_ds, device), embed(model, test_ds, device))
    return result


def main():
    ap = argparse.ArgumentParser(description="Evaluate a style encoder against baselines on held-out XMIDI songs")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", default="data/rolls/xmidi.npz")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="outputs/encoder_eval")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, ckpt = load(args.checkpoint, device)
    train_ds = WindowDataset(args.data, "train", per_song=1)
    test_ds = WindowDataset(args.data, args.split, per_song=2)
    test_tr = WindowDataset(args.data, args.split, per_song=2, transpose=6)

    torch.manual_seed(0)
    random_model = StyleEncoder(**ckpt["config"]).to(device)
    trained_test = embed(model, test_ds, device)
    results = {
        "trained encoder": scores(embed(model, train_ds, device), trained_test, embed(model, test_tr, device))[0],
        "random-init encoder": scores(embed(random_model, train_ds, device), embed(random_model, test_ds, device),
                                      embed(random_model, test_tr, device))[0],
        "handcrafted (instrumentation, density, register)": scores(handcrafted(train_ds), handcrafted(test_ds),
                                                                   handcrafted(test_tr))[0],
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    map_path = style_map(trained_test[0], trained_test[2], out / "style_map.png")
    print("| features | linear probe (genre) | kNN (genre) | same-song retrieval | retrieval, transposed ±6 |")
    print("|---|---|---|---|---|")
    for k, v in results.items():
        print(f"| {k} | {v['linear_probe']:.3f} | {v['knn']:.3f} | {v['same_song_retrieval']:.3f} | "
              f"{v['retrieval_transposed']:.3f} |")
    print(f"chance (genre) = {1 / len(XMIDI_GENRES):.3f}; {len(test_ds.store)} test songs; map: {map_path or 'skipped'}")


if __name__ == "__main__":
    main()
