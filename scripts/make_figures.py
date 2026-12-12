import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pretty_midi
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mst.evaluate_transfer import LABELS
from mst.rolls import CHANNELS

FIG = ROOT / "docs" / "figures"
COLORS = ["#555555", "#2E75B6", "#E07A5F", "#3E9C6B", "#7B6BA8", "#D9A441", "#C0392B"]
SYSTEM_COLORS = {"amt_free": "#9AA5B1", "amt_palette": "#2E75B6", "ours_no_style": "#D9A441", "ours": "#E07A5F",
                 "ref_s0": "#7B6BA8", "ref_rerank": "#B08BC9", "layered": "#C0392B", "g2g": "#3E9C6B"}


def architecture():
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=color, ec="#222B33", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color="#222B33", lw=1))

    box(0.1, 2.9, 1.7, 0.9, "Song A\n(MIDI)", "#E4F6FA")
    box(2.3, 2.9, 2.1, 0.9, "Content extraction\nmelody + bass line\n(rules)", "#FFFFFF")
    box(0.1, 0.5, 1.7, 0.9, "Reference B\n(MIDI)", "#E4F6FA")
    box(2.3, 0.5, 2.1, 0.9, "8-bar multitrack\npiano roll\n7 x 128 x 128", "#FFFFFF")
    box(4.9, 0.5, 2.0, 0.9, "Style encoder\nCNN, 1.35M params\n(trained by us)", "#FDE7DF")
    box(4.9, 1.75, 2.0, 0.7, "style vector (256)\n-> projector (768)", "#FDE7DF")
    box(7.4, 1.6, 2.2, 2.2, "Anticipatory Music\nTransformer\n(pretrained, frozen)\n+ LoRA adapters\n(trained by us)", "#E8E4F3")
    box(10.0, 2.25, 0.95, 0.9, "A in the\nstyle of B", "#E4F6FA")
    arrow((1.8, 3.35), (2.3, 3.35))
    arrow((4.4, 3.35), (7.4, 3.35))
    arrow((1.8, 0.95), (2.3, 0.95))
    arrow((4.4, 0.95), (4.9, 0.95))
    arrow((5.9, 1.4), (5.9, 1.75))
    arrow((6.9, 2.1), (7.4, 2.1))
    arrow((9.6, 2.7), (10.0, 2.7))
    ax.text(5.9, 3.55, "fixed notes (anticipated controls)", ha="center", fontsize=8, color="#6B7580")
    ax.text(8.5, 1.35, "style added to every token embedding", ha="center", fontsize=8, color="#6B7580")
    fig.tight_layout()
    fig.savefig(FIG / "architecture.png", dpi=170)
    plt.close(fig)


def training_curve():
    path = ROOT / "checkpoints" / "amt-style" / "history.json"
    if not path.exists():
        return
    h = json.loads(path.read_text())
    steps = [r["step"] for r in h]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(steps, [r["valid_loss"] for r in h], "o-", color="#2E75B6", label="all tokens")
    axes[0].plot(steps, [r["opening_loss"] for r in h], "o-", color="#E07A5F", label="first 64 events")
    axes[0].set_xlabel("optimizer step")
    axes[0].set_ylabel("validation loss (nats/token)")
    axes[0].set_title("Validation loss with the correct style")
    axes[0].legend()
    axes[1].axhline(0, color="#9AA5B1", lw=1)
    axes[1].plot(steps, [r["opening_gap_wrong_style"] for r in h], "o-", color="#C0392B", label="wrong song's style")
    axes[1].plot(steps, [r["opening_gap_no_style"] for r in h], "o-", color="#D9A441", label="no style")
    axes[1].plot(steps, [r["style_gap"] for r in h], "o--", color="#7B6BA8", label="wrong style, all tokens")
    axes[1].set_xlabel("optimizer step")
    axes[1].set_ylabel("extra loss vs. correct style")
    axes[1].set_title("Is the model using the style vector?")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG / "training_curve.png", dpi=170)
    plt.close(fig)


def comparison(results):
    summary = results["summary"]
    metrics = [("harmony_generated", "Harmony kept\n(chroma sim.)"), ("instrument_overlap", "Instrument\noverlap with ref."),
               ("profile_similarity", "Style-profile\nsimilarity"), ("profile_retrieval", "Reference\nidentified")]
    systems = ["amt_palette", "layered", "g2g"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    width = 0.8 / len(systems)
    for k, s in enumerate(systems):
        ax.bar(np.arange(len(metrics)) + k * width, [summary[s][m] for m, _ in metrics], width,
               label=LABELS[s], color=SYSTEM_COLORS[s])
    chance = 1 / len(results["references"])
    x0 = len(metrics) - 1 - 0.1
    ax.plot([x0, x0 + 0.9], [chance, chance], "k--", lw=1)
    ax.text(x0 + 0.92, chance, "chance", fontsize=8, va="center")
    ax.set_xticks(np.arange(len(metrics)) + width * (len(systems) - 1) / 2)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "comparison.png", dpi=170)
    plt.close(fig)


def roll_image(pm, seconds):
    fs = 16
    img = np.ones((128, int(seconds * fs) + 1, 3))
    from mst.rolls import channel_of
    for inst in pm.instruments:
        color = np.array(matplotlib.colors.to_rgb(COLORS[channel_of(inst)]))
        for n in inst.notes:
            a, b = int(n.start * fs), max(int(n.start * fs) + 1, int(n.end * fs))
            img[n.pitch, a:b] = color
    return img


def piano_rolls(pair_dir, names, out_name):
    panels = [(n, pair_dir / f"{n}.mid") for n in names if (pair_dir / f"{n}.mid").exists()]
    if not panels:
        return
    titles = {"source": "Source song (piano arrangement)", "style": "Style reference", **LABELS}
    demo = json.loads((ROOT / "docs/audio/demo.json").read_text())
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, max(2.8, 1.75 * len(panels))))
    for ax, (name, path) in zip(np.atleast_1d(axes), panels):
        pm = pretty_midi.PrettyMIDI(str(path))
        ax.imshow(roll_image(pm, pm.get_end_time()), origin="lower", aspect="auto", interpolation="nearest",
                  extent=(0, pm.get_end_time(), -0.5, 127.5))
        ax.set_ylim(24, 100)
        ax.set_yticks([])
        if name.endswith("_morph"):
            ax.axvline(demo["switch_seconds"], color="black", linestyle="--", linewidth=1)
            ax.set_xlabel("Seconds")
            ax.set_title("Reference A → reference B: instrument palette changes at the dashed line", loc="left")
        else:
            ax.set_xticks([])
            ax.set_title(titles.get(name, name), fontsize=9, loc="left")
    handles = [plt.Line2D([0], [0], color=c, lw=4) for c in COLORS]
    fig.legend(handles, CHANNELS, ncol=7, loc="lower center", fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.14 if len(panels) == 1 else 0.04, 1, 1))
    fig.savefig(FIG / out_name, dpi=170)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    architecture()
    training_curve()
    style_map = ROOT / "outputs" / "encoder_eval_subset" / "style_map.png"
    if style_map.exists():
        shutil.copy(style_map, FIG / "style_map.png")
    results_path = ROOT / "outputs" / "bounded" / "results.json"
    if results_path.exists():
        results = json.loads(results_path.read_text())
        comparison(results)
        demo = json.loads((ROOT / "docs/audio/demo.json").read_text())
        piano_rolls(ROOT / "outputs/bounded" / demo["pair"],
                    ["source", "style", "layered", "g2g"], "piano_rolls.png")
        morph_dir = ROOT / "outputs/morph" / demo["source"]
        morph_name = demo["genre"] + "_" + "+".join(demo["references"]) + "_morph"
        piano_rolls(morph_dir, [morph_name], "morph.png")
    print(sorted(p.name for p in FIG.iterdir()))


if __name__ == "__main__":
    main()
